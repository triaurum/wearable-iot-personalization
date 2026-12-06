from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
HERE = _REPO / 'src/iotj/paaws'
sys.path.insert(0, str(HERE))
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np
import paawsfl_common as PC
EPOCH = datetime(1970, 1, 1)
RULES = ['R0 Outside free-living', 'R1 Video-annotated sleep', 'R2 Unobservable video', 'R3 Obstructed camera or movement', 'R4 Ambiguous or excluded activity', 'R5 Transport or excluded activity', 'R6 Walking', 'R7 Household chores', 'R7b Household chores while lying', 'R8 Mixed activity', 'R8b Mixed activity while lying', 'R9 Sitting', 'R10 Awake lying mapped to sitting', 'R11 Standing', 'R12 Other']
KIND = {k: i + 1 for i, k in enumerate(PC.KINDS)}

def excluded(sync):
    out = {}
    for r in sync:
        fr = []
        for p, rows in r['pairs'].items():
            judged = [x for x in rows if x['state'] in ('aligned', 'not_aligned')]
            fr.append(np.mean([x['state'] == 'aligned' for x in judged]) if judged else 0.0)
        if sum((f >= 0.5 for f in fr)) == 0:
            out[r['pid']] = f'Fraction of 6-hour segments aligned between left wrist and other 4 placements: {[round(f, 2) for f in fr]}'
    return out

def aligned_mask(rows, n30):
    m = np.zeros(n30, bool)
    for x in rows:
        if x['state'] == 'aligned':
            i0 = int(x['block_h'] * 3600 * PC.HZ)
            m[i0:min(n30, i0 + 6 * 3600 * PC.HZ)] = True
    return m

def interval_mask(ivs, start, n):
    m = np.zeros(n, bool)
    for s, e in ivs:
        i0, i1 = (PC.to_idx(s, start, n), PC.to_idx(e, start, n))
        if i1 > i0:
            m[i0:i1] = True
    return m

def person(args):
    pid, sync_rows = args
    t0 = time.time()
    Y, bad, start = PC.load_raw(pid, 'LeftWrist')
    n = len(Y)
    lab = PC.load_labels(pid)
    rec = PC.load_recalls(pid)
    sleeps, slog = PC.sleep_intervals(pid, rec)
    nonwear, nlog = PC.nonwear_intervals(pid, rec)
    k = np.full(n, -1, np.int16)
    kind = np.zeros(n, np.int8)
    rule = np.full(n, -1, np.int8)
    clash = np.zeros(n, bool)
    for s, e, kk, kd, ru in zip(lab.START_TIME, lab.STOP_TIME, lab.k, lab.kind, lab.rule):
        i0 = int(max(0, np.ceil((s - start).total_seconds() * PC.HZ)))
        i1 = int(min(n, np.ceil((e - start).total_seconds() * PC.HZ)))
        if i1 <= i0:
            continue
        seg_k, seg_kind = (k[i0:i1], kind[i0:i1])
        clash[i0:i1] |= (seg_kind > 0) & ((seg_k != kk) | (seg_kind != KIND[kd]))
        free = seg_kind == 0
        seg_k[free] = kk
        seg_kind[free] = KIND[kd]
        rule[i0:i1][free] = RULES.index(ru)
    in_sleep = interval_mask(sleeps, start, n)
    y = np.full(n, -1, np.int16)
    src = np.full(n, -1, np.int8)
    aw = kind == KIND['awake']
    y[aw] = k[aw]
    src[aw] = 0
    ly = kind == KIND['lying']
    y[ly & ~in_sleep] = PC.SIT
    src[ly & ~in_sleep] = 0
    sv = kind == KIND['sleep_video']
    y[sv] = PC.SLEEP
    src[sv] = 2
    to_sleep = in_sleep & ((kind == 0) | ly | (kind == KIND['unavail']))
    y[to_sleep] = PC.SLEEP
    src[to_sleep] = 1
    rule[to_sleep & (kind == 0)] = -2
    y[clash] = -1
    src_ok = ~bad & ~interval_mask(nonwear['LeftWrist'], start, n)
    y[~src_ok] = -1
    v = y >= 0
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    brk = np.where(np.diff(y) != 0)[0] + 1
    starts_ = []
    edges = np.unique(np.r_[0, brk, n])
    for a, b in zip(edges[:-1], edges[1:]):
        if y[a] < 0 or b - a < PC.WIN:
            continue
        for j in range((b - a) // PC.WIN):
            starts_.append(a + j * PC.WIN)
    idx = np.array(starts_, np.int64)
    nw = len(idx)
    win = idx[:, None] + np.arange(PC.WIN)[None, :]
    out_dir = PC.UNI
    (out_dir / 'targets').mkdir(parents=True, exist_ok=True)
    X = np.asarray(Y[win.ravel()]).reshape(nw, PC.WIN, 3).astype(np.float32)
    t = (start - EPOCH).total_seconds() + idx / PC.HZ
    ok = np.zeros((nw, len(PC.TARGETS)), bool)
    tinfo = {}
    for j, p in enumerate(PC.TARGETS):
        Yp, badp, stp = PC.load_raw(pid, p)
        if stp != start:
            raise ValueError(f'{pid} {p} start time differs')
        npp = len(Yp)
        valid = np.zeros(n, bool)
        m = min(n, npp)
        valid[:m] = ~badp[:m]
        valid &= ~interval_mask(nonwear[p], start, n)
        valid &= aligned_mask(sync_rows['pairs'][p], n)
        cv = np.r_[0, np.cumsum(valid, dtype=np.int64)]
        ok[:, j] = cv[idx + PC.WIN] - cv[idx] == PC.WIN
        wp = np.minimum(win, npp - 1)
        Xp = np.asarray(Yp[wp.ravel()]).reshape(nw, PC.WIN, 3).astype(np.float32)
        Xp[~ok[:, j]] = 0.0
        tmp = out_dir / 'targets' / f'{pid}_{p}.tmp.npy'
        np.save(tmp, Xp)
        os.replace(tmp, out_dir / 'targets' / f'{pid}_{p}.npy')
        tinfo[p] = dict(valid_windows=int(ok[:, j].sum()), frac=round(float(ok[:, j].mean()), 4))
        del Yp, Xp
    yw = y[idx]
    rw = rule[idx]
    sw = src[idx]
    tmp = out_dir / f'{pid}.tmp.npz'
    np.savez(tmp, X=X, y=yw.astype(np.int16), t=t, ok=ok, rule=rw.astype(np.int8), src=sw.astype(np.int8))
    os.replace(tmp, out_dir / f'{pid}.npz')
    grav = {}
    allX = {'LeftWrist': X}
    for p in PC.TARGETS:
        allX[p] = np.load(out_dir / 'targets' / f'{pid}_{p}.npy', mmap_mode='r')
    for p in PC.POS:
        okp = np.ones(nw, bool) if p == 'LeftWrist' else ok[:, PC.TARGETS.index(p)]
        g = {}
        for cname, c in (('walking', PC.WALK), ('sleep', PC.SLEEP), ('sitting', PC.SIT)):
            sel = np.where(okp & (yw == c))[0]
            g[cname] = np.asarray(allX[p][sel]).mean(1).mean(0).round(4).tolist() if len(sel) else None
            g[cname + '_absmean'] = np.abs(np.asarray(allX[p][sel]).mean(1)).mean(0).round(4).tolist() if len(sel) else None
            g[cname + '_n'] = int(len(sel))
        grav[p] = g
    okr = ok[:, 0]
    mL = X[okr].mean(1).astype(np.float64)
    mR = np.asarray(allX['RightWrist'][okr]).mean(1).astype(np.float64)
    cos = {}
    for name, D in (('identity', [1, 1, 1]), ('mx', [-1, 1, 1]), ('my', [1, -1, 1]), ('mz', [1, 1, -1]), ('rx180', [1, -1, -1]), ('ry180', [-1, 1, -1]), ('rz180', [-1, -1, 1]), ('neg', [-1, -1, -1])):
        a = mL * np.array(D)
        cs = (a * mR).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(mR, axis=1) + 1e-12)
        cos[name] = round(float(cs.mean()), 4)
    cls_n = np.bincount(yw[yw >= 0], minlength=PC.K).tolist()
    info = dict(pid=pid, windows=nw, class_windows=cls_n, sleep_from_selfreport=int((sw == 1).sum()), sleep_from_video=int((sw == 2).sum()), rule_windows={RULES[r] if r >= 0 else 'Self-reported sleep interval without video annotation' if r == -2 else '—': int(c) for r, c in zip(*np.unique(rw, return_counts=True))}, targets=tinfo, sleep_nights=len(sleeps), sleep_log=slog, nonwear_log=nlog, nonwear_hours={p: round(sum(((e - s).total_seconds() for s, e in ivs)) / 3600, 2) for p, ivs in nonwear.items()}, clash_samples=int(clash.sum()), gravity=grav, lr_cosine=cos, first=str(datetime.utcfromtimestamp(t.min())) if nw else None, last=str(datetime.utcfromtimestamp(t.max())) if nw else None, seconds=round(time.time() - t0, 1))
    return info

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--only', default='')
    ap.add_argument('--write-subset-meta', action='store_true', help='write meta.json for an explicitly selected, isolated subset')
    a = ap.parse_args()
    if a.write_subset_meta and not a.only:
        ap.error('--write-subset-meta requires --only')
    sync = json.loads((_REPO / 'results/paaws/sync_check.json').read_text(encoding='utf-8'))
    byp = {r['pid']: r for r in sync}
    excl = excluded(sync)
    pids = [p for p in PC.people() if p not in excl]
    if a.only:
        pids = [p for p in pids if p in set(a.only.split(','))]
    PC.UNI.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(a.workers, len(pids))) as pool:
        res = list(pool.map(person, [(p, byp[p]) for p in pids]))
    users = {r['pid']: r['windows'] for r in res}
    meta = dict(dataset='PAAWSFL', labels=PC.CLASSES, hz=PC.HZ, win=PC.WIN, window_seconds=10.0, users=users, windows=sum(users.values()), positions=PC.POS, source='LeftWrist', targets=PC.TARGETS, excluded=excl, zip=str(PC.ZIP), raw30=str(PC.RAW30), made=time.strftime('%Y-%m-%d %H:%M:%S'))
    if a.write_subset_meta:
        meta.update(subset=True, selected_users=a.only.split(','), purpose='workflow validation only')
    if not a.only or a.write_subset_meta:
        (PC.UNI / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    report_out = _REPO / 'results/paaws' / ('win_summary.json' if not a.only else 'win_summary_trial.json')
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(dict(meta=meta, people=res), ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps(dict(people=len(res), windows=meta['windows'], excluded=list(excl)), ensure_ascii=False), flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
