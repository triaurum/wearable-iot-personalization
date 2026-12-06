from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
HERE = _REPO / 'src/iotj/paaws'
POS = ['LeftWrist', 'RightWrist', 'RightWaist', 'RightThigh', 'RightAnkle']
HZ_OUT = 30
MEMBER = 'PAAWS_FreeLiving/{pid}/accel/{pid}-Free-{pos}.csv'

def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for _ in range(20):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            time.sleep(0.1)
    raise PermissionError(f'Could not replace JSON output after retries: {p}')

def read_actigraph(zpath, member):
    with zipfile.ZipFile(zpath) as zf, zf.open(member) as raw:
        f = io.TextIOWrapper(raw, encoding='utf-8', errors='replace', newline='')
        head = [f.readline() for _ in range(10)]
        txt = ''.join(head)
        hz = re.search('at\\s+(\\d+)\\s*Hz', head[0])
        st = re.search('Start Time\\s+(\\S+)', txt)
        sd = re.search('Start Date\\s+(\\S+)', txt)
        serial = re.search('Serial Number:\\s*(\\S+)', txt)
        if not (hz and st and sd):
            raise ValueError(f'Unrecognized column header: {head[:4]}')
        df = pd.read_csv(f, header=0, dtype=np.float32, engine='c')
    if df.shape[1] < 3:
        raise ValueError(f'Unexpected column count: {list(df.columns)}')
    X = df.iloc[:, :3].to_numpy(np.float32)
    start = datetime.strptime(sd.group(1) + ' ' + st.group(1), '%m/%d/%Y %H:%M:%S')
    return (X, float(hz.group(1)), start, serial.group(1) if serial else '', list(df.columns[:3]))

def to_rate_axis(x, fs, hz):
    n = len(x)
    k = 1 if fs <= hz * 1.1 else math.ceil(fs / hz)
    rate = hz * k
    t = np.arange(n, dtype=np.float64) / fs
    tg = np.arange(int(np.floor(t[-1] * rate)) + 1, dtype=np.float64) / rate
    xu = np.interp(tg, t, x.astype(np.float64))
    del t, tg
    return (resample_poly(xu, 1, k) if k > 1 else xu).astype(np.float32)

def runs_stats(mask):
    if not mask.any():
        return (0, 0)
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    s, e = (np.where(d == 1)[0], np.where(d == -1)[0])
    return (int(len(s)), int((e - s).max()))

def one(args):
    zpath, out, pid, pos = args
    out = Path(out)
    meta_p = out / f'{pid}_{pos}.json'
    if meta_p.exists():
        return json.loads(meta_p.read_text(encoding='utf-8'))
    t0 = time.time()
    X, fs, start, serial, cols = read_actigraph(zpath, MEMBER.format(pid=pid, pos=pos))
    n80 = len(X)
    zero80 = (X == 0).all(1)
    same80 = np.r_[False, (X[1:] == X[:-1]).all(1)]
    nz_runs, nz_max = runs_stats(zero80)
    ns_runs10, _ = runs_stats(same80)
    d = np.diff(np.r_[0, same80.astype(np.int8), 0])
    s_, e_ = (np.where(d == 1)[0], np.where(d == -1)[0])
    long_flat = int((e_ - s_)[e_ - s_ >= int(10 * fs)].sum())
    good = ~zero80
    mag = float(np.median(np.linalg.norm(X[good][::int(fs)], axis=1))) if good.any() else float('nan')
    Y = np.stack([to_rate_axis(X[:, c], fs, HZ_OUT) for c in range(3)], 1)
    del X
    n30 = len(Y)
    cz = np.r_[0, np.cumsum(zero80, dtype=np.int64)]
    tj = np.arange(n30, dtype=np.float64) / HZ_OUT
    lo = np.clip(np.floor((tj - 0.5) * fs).astype(np.int64), 0, n80)
    hi = np.clip(np.ceil((tj + 0.5) * fs).astype(np.int64) + 1, 0, n80)
    bad = cz[hi] - cz[lo] > 0
    del cz, tj, lo, hi, zero80, same80
    tmp = out / f'{pid}_{pos}.tmp.npy'
    np.save(tmp, Y)
    os.replace(tmp, out / f'{pid}_{pos}.npy')
    tmpb = out / f'{pid}_{pos}.bad.tmp.npy'
    np.save(tmpb, np.packbits(bad))
    os.replace(tmpb, out / f'{pid}_{pos}.bad.npy')
    meta = dict(pid=pid, pos=pos, serial=serial, columns=cols, hz_in=fs, hz_out=HZ_OUT, start=start.isoformat(), n80=n80, n30=n30, hours=round(n80 / fs / 3600, 3), zero80_frac=round(float(1 - good.mean()), 5), zero_runs=nz_runs, zero_run_max_s=round(nz_max / fs, 1), bad30_frac=round(float(bad.mean()), 5), flat10s_frac=round(long_flat / n80, 5), median_mag_g=round(mag, 4), seconds=round(time.time() - t0, 1), finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    write_json(meta_p, meta)
    return meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('zip')
    ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--only', default='')
    ap.add_argument('--pos', default=','.join(POS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip) as zf:
        names = set((i.filename for i in zf.infolist()))
    pids = sorted({n.split('/')[1] for n in names if n.count('/') >= 2 and n.split('/')[1].startswith('DS_')}, key=lambda s: int(s[3:]))
    if a.only:
        pids = [p for p in pids if p in set(a.only.split(','))]
    poss = a.pos.split(',')
    jobs = [(a.zip, str(out), p, q) for p in pids for q in poss if MEMBER.format(pid=p, pos=q) in names]
    missing = [(p, q) for p in pids for q in poss if MEMBER.format(pid=p, pos=q) not in names]
    t0 = time.time()
    res, failed = ([], [])
    st = dict(stage='raw', total=len(jobs), done=0, failed=0, missing=missing)
    write_json(_REPO / 'results/paaws/raw_status.json', st)
    sizes = {}
    with zipfile.ZipFile(a.zip) as zf:
        for i in zf.infolist():
            sizes[i.filename] = i.file_size
    jobs.sort(key=lambda j: -sizes[MEMBER.format(pid=j[2], pos=j[3])])
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs))) as pool:
        futs = {pool.submit(one, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                res.append(f.result())
            except Exception as exc:
                failed.append(dict(pid=j[2], pos=j[3], error=repr(exc)))
            st.update(done=len(res), failed=len(failed), failures=failed, elapsed_s=round(time.time() - t0), updated=time.strftime('%Y-%m-%d %H:%M:%S'))
            write_json(_REPO / 'results/paaws/raw_status.json', st)
    res.sort(key=lambda r: (int(r['pid'][3:]), POS.index(r['pos'])))
    write_json(_REPO / 'results/paaws/raw_summary.json', dict(files=res, failed=failed, missing=missing, seconds=round(time.time() - t0)))
    if not failed:
        st['stage'] = 'raw_done'
        write_json(_REPO / 'results/paaws/raw_status.json', st)
        (_REPO / 'results/paaws/RAW_DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf-8')
    print(json.dumps(dict(files=len(res), failed=len(failed), seconds=round(time.time() - t0)), ensure_ascii=False), flush=True)
    return 1 if failed else 0
if __name__ == '__main__':
    sys.exit(main())
