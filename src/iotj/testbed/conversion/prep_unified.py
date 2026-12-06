from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import glob
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
HERE = _REPO / 'src/iotj/testbed/conversion'
PROJ = _REPO / '.'
RAW = _DATA / 'raw'
OUT = _DATA / 'raw/extrasensory/unified'
G = 9.80665
HZ, WIN = (25, 100)
LAB_STRIDE, FREE_STRIDE = (50, 100)
MAX_GAP = 1.0

def to25(t, x):
    if len(t) < 2 or t[-1] - t[0] < WIN / HZ or t[-1] - t[0] > 86400 * 3:
        return None
    fs = 1.0 / np.median(np.diff(t))
    k = 1 if fs <= 27.5 else math.ceil(fs / HZ)
    rate = HZ * k
    tg = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * rate)) + 1) / rate
    xu = np.stack([np.interp(tg, t, x[:, c]) for c in range(3)], 1)
    return (resample_poly(xu, 1, k, axis=0) if k > 1 else xu).astype(np.float32)

def segments(t, lab, max_gap=MAX_GAP):
    brk = np.r_[0, np.where((np.diff(t) > max_gap) | (lab[1:] != lab[:-1]))[0] + 1, len(t)]
    return list(zip(brk[:-1], brk[1:]))

class Acc:

    def __init__(self, extra=()):
        self.d = {k: [] for k in ('X', 'y', 't', 'seg') + tuple(extra)}
        self.nseg = 0

    def add(self, t, x, y, stride, **extra):
        ok = np.isfinite(x).all(1)
        if not ok.all():
            s = pd.DataFrame(x)
            fs = 1.0 / np.median(np.diff(t)) if len(t) > 1 else 1.0
            x = s.interpolate(limit=max(1, int(0.5 * fs)), limit_area='inside').to_numpy(np.float32)
        z = to25(t, x)
        if z is None or len(z) < WIN:
            return
        n = (len(z) - WIN) // stride + 1
        idx = np.arange(n)[:, None] * stride + np.arange(WIN)[None]
        W = z[idx]
        keep = np.isfinite(W).all((1, 2))
        if not keep.any():
            return
        W = W[keep]
        st = t[0] + np.arange(n)[keep] * stride / HZ
        m = len(W)
        self.d['X'].append(W)
        self.d['y'].append(np.full(m, y, np.int16))
        self.d['t'].append(st)
        self.d['seg'].append(np.full(m, self.nseg, np.int32))
        self.nseg += 1
        for k, v in extra.items():
            self.d[k].append(np.full(m, v, np.int16))

    def save(self, path):
        if not self.d['X']:
            return 0
        arr = {k: np.concatenate(v) for k, v in self.d.items() if v}
        np.savez(path, **arr)
        return len(arr['y'])

def run(fn, jobs, workers):
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            return list(pool.map(fn, jobs))
    return [fn(j) for j in jobs]

def write_meta(name, meta, results):
    meta['units'] = 'g'
    meta['hz'] = HZ
    meta['win'] = WIN
    meta['users'] = {u: n for u, n in results if n}
    (OUT / name / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"{name}: {len(meta['users'])} participants, {sum(meta['users'].values())} windows", flush=True)
PAMAP_DIR = _REPO / 'src/iotj/metrics/PAMAP2/Protocol'
PAMAP_ACTS = {1: 'lying', 2: 'sitting', 3: 'standing', 4: 'walking', 5: 'running', 6: 'cycling', 7: 'nordic_walking', 12: 'ascending_stairs', 13: 'descending_stairs', 16: 'vacuum_cleaning', 17: 'ironing', 24: 'rope_jumping'}
PAMAP_POS = {'hand': [4, 5, 6], 'chest': [21, 22, 23], 'ankle': [38, 39, 40]}

def pamap_user(path):
    df = pd.read_csv(path, sep='\\s+', header=None, engine='c', usecols=[0, 1] + sum(PAMAP_POS.values(), []))
    t = df[0].to_numpy(float)
    lab = df[1].to_numpy(int)
    acc = Acc(('pos',))
    ids = list(PAMAP_ACTS)
    for s, e in segments(t, lab):
        if lab[s] not in PAMAP_ACTS:
            continue
        for pi, cols in enumerate(PAMAP_POS.values()):
            acc.add(t[s:e], df[cols].iloc[s:e].to_numpy(np.float32) / G, ids.index(lab[s]), LAB_STRIDE, pos=pi)
    u = Path(path).stem.replace('subject', '')
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/PAMAP2' / f'{u}.npz'))

def prep_pamap2(workers):
    (_DATA / 'raw/extrasensory/unified/PAMAP2').mkdir(parents=True, exist_ok=True)
    res = run(pamap_user, sorted(glob.glob(str(_REPO / 'src/iotj/metrics/PAMAP2/Protocol/subject1*.dat'))), workers)
    write_meta('PAMAP2', dict(labels=list(PAMAP_ACTS.values()), pos=list(PAMAP_POS), stride=LAB_STRIDE, source=str(PAMAP_DIR)), res)
HHAR_DIR = PROJ / 'heterogeneity+activity+recognition (1)' / 'Activity recognition exp' / 'Activity recognition exp'
HHAR_ACTS = ['bike', 'sit', 'stand', 'walk', 'stairsup', 'stairsdown']

def prep_hhar(workers):
    (_DATA / 'raw/extrasensory/unified/HHAR').mkdir(parents=True, exist_ok=True)
    frames = []
    for kind in ['Phones', 'Watch']:
        df = pd.read_csv(HHAR_DIR / f'{kind}_accelerometer.csv', usecols=['Arrival_Time', 'Creation_Time', 'x', 'y', 'z', 'User', 'Device', 'gt'], dtype={'x': np.float32, 'y': np.float32, 'z': np.float32, 'User': 'category', 'Device': 'category', 'gt': 'category'})
        df['kind'] = 'phone' if kind == 'Phones' else 'watch'
        frames.append(df)
        print(f'  HHAR {kind} loaded {len(df)} rows', flush=True)
    devs = sorted(set().union(*[set(f.Device.cat.categories) for f in frames]))
    accs, rates = ({}, {})
    for df in frames:
        df = df[df['gt'].notna() & (df['gt'] != 'null')]
        for (u, d), x in df.groupby(['User', 'Device'], observed=True):
            x = x.sort_values('Creation_Time', kind='stable')
            t = x.Creation_Time.to_numpy(np.int64) / 1000000000.0
            o = np.r_[True, np.diff(t) > 0]
            t = t[o]
            x = x[o]
            if len(t) < 2:
                continue
            at = x.Arrival_Time.to_numpy(np.int64) / 1000.0
            br = np.r_[0, np.where(np.diff(t) > 60)[0] + 1, len(t)]
            off = np.empty(len(t))
            spread = []
            for b0, b1 in zip(br[:-1], br[1:]):
                dlt = at[b0:b1] - t[b0:b1]
                off[b0:b1] = np.quantile(dlt, 0.05)
                spread.append(float(np.quantile(dlt, 0.5) - np.quantile(dlt, 0.05)))
            t = t + off
            o = np.argsort(t, kind='stable')
            t = t[o]
            x = x.iloc[o]
            o = np.r_[True, np.diff(t) > 0]
            t = t[o]
            x = x[o]
            lab = x['gt'].astype(str).to_numpy()
            rates[f'{u}/{d}'] = dict(n=int(len(t)), hz=float(1 / np.median(np.diff(t))), clock_chunks=len(br) - 1, latency_spread_s=float(np.median(spread)))
            a = accs.setdefault(u, Acc(('dev',)))
            X = x[['x', 'y', 'z']].to_numpy(np.float32) / G
            for s, e in segments(t, lab):
                if lab[s] in HHAR_ACTS:
                    a.add(t[s:e], X[s:e], HHAR_ACTS.index(lab[s]), LAB_STRIDE, dev=devs.index(d))
    res = [(u, a.save(_DATA / 'raw/extrasensory/unified/HHAR' / f'{u}.npz')) for u, a in sorted(accs.items())]
    write_meta('HHAR', dict(labels=HHAR_ACTS, dev=devs, dev_kind=['watch' if d.startswith(('gear', 'lgwatch')) else 'phone' for d in devs], stride=LAB_STRIDE, device_rates=rates, source=str(HHAR_DIR)), res)
RD_DIR = PROJ / 'realdisp+activity+recognition+dataset'
RD_POS = ['RLA', 'RUA', 'BACK', 'LUA', 'LLA', 'RC', 'RT', 'LT', 'LC']
RD_COND = ['ideal', 'self', 'mutual4', 'mutual5', 'mutual6', 'mutual7']

def rd_user(u):
    acc = Acc(('pos', 'cond'))
    for f in sorted(glob.glob(str(RD_DIR / f'subject{u}_*.log'))):
        cond = Path(f).stem.split('_')[1]
        df = pd.read_csv(f, sep='\\s+', header=None, engine='c', dtype=np.float64)
        t = df[0].to_numpy() + df[1].to_numpy() / 1000000.0
        lab = df[119].to_numpy().astype(int)
        for s, e in segments(t, lab):
            if lab[s] == 0:
                continue
            for pi in range(9):
                c = 2 + 13 * pi
                acc.add(t[s:e], df[[c, c + 1, c + 2]].iloc[s:e].to_numpy(np.float32) / G, lab[s] - 1, LAB_STRIDE, pos=pi, cond=RD_COND.index(cond))
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/REALDISP' / f'{u}.npz'))

def prep_realdisp(workers):
    (_DATA / 'raw/extrasensory/unified/REALDISP').mkdir(parents=True, exist_ok=True)
    users = sorted({re.match('subject(\\d+)_', Path(f).name).group(1) for f in glob.glob(str(RD_DIR / 'subject*_*.log'))}, key=int)
    res = run(rd_user, users, workers)
    write_meta('REALDISP', dict(labels=[f'A{i}' for i in range(1, 34)], pos=RD_POS, cond=RD_COND, stride=LAB_STRIDE, note='label_id = raw_activity_id - 1; see dataset manual.pdf for activity names', source=str(RD_DIR)), res)
WISDM_DIR = _DATA / 'raw/extrasensory/WISDM/wisdm-dataset/raw'
WISDM_ACTS = list('ABCDEFGHIJKLMOPQRS')
WISDM_NAMES = ['walking', 'jogging', 'stairs', 'sitting', 'standing', 'typing', 'teeth', 'soup', 'chips', 'pasta', 'drinking', 'sandwich', 'kicking', 'catch', 'dribbling', 'writing', 'clapping', 'folding']

def wisdm_user(u):
    acc = Acc(('dev',))
    for di, dev in enumerate(['phone', 'watch']):
        p = WISDM_DIR / dev / 'accel' / f'data_{u}_accel_{dev}.txt'
        if not p.is_file():
            continue
        df = pd.read_csv(p, header=None, names=['u', 'a', 't', 'x', 'y', 'z'], dtype={'a': str}, on_bad_lines='skip')
        df['z'] = pd.to_numeric(df.z.astype(str).str.rstrip(';'), errors='coerce')
        df = df.dropna().sort_values(['a', 't'], kind='stable')
        for a, x in df.groupby('a'):
            if a not in WISDM_ACTS:
                continue
            t = x.t.to_numpy(np.int64) / 1000000000.0
            X = x[['x', 'y', 'z']].to_numpy(np.float32) / G
            o = np.r_[True, np.diff(t) > 0]
            t, X = (t[o], X[o])
            for s, e in segments(t, np.zeros(len(t), int)):
                acc.add(t[s:e], X[s:e], WISDM_ACTS.index(a), LAB_STRIDE, dev=di)
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/WISDM' / f'{u}.npz'))

def prep_wisdm(workers):
    (_DATA / 'raw/extrasensory/unified/WISDM').mkdir(parents=True, exist_ok=True)
    users = sorted({Path(p).name.split('_')[1] for p in glob.glob(str(_DATA / 'raw/extrasensory/WISDM/wisdm-dataset/raw/*/accel/*.txt'))})
    res = run(wisdm_user, users, workers)
    write_meta('WISDM', dict(labels=WISDM_NAMES, label_codes=WISDM_ACTS, dev=['phone', 'watch'], stride=LAB_STRIDE, note='timestamps are device clock (ns), used only for intra-segment ordering and windowing', source=str(WISDM_DIR)), res)
RW_DIR = _DATA / 'raw/extrasensory/realworld2016'
RW_ACTS = ['climbingdown', 'climbingup', 'jumping', 'lying', 'running', 'sitting', 'standing', 'walking']
RW_POS = ['chest', 'forearm', 'head', 'shin', 'thigh', 'upperarm', 'waist']
RW_RE = re.compile('^acc_([a-z]+)(?:_(\\d))?_([a-z]+)\\.csv$')

def rw_user(u):
    acc = Acc(('pos',))
    for f in sorted(os.listdir(RW_DIR / u)):
        m = RW_RE.match(f)
        if not m or m.group(1) not in RW_ACTS or m.group(3) not in RW_POS:
            continue
        df = pd.read_csv(RW_DIR / u / f).sort_values('attr_time', kind='stable')
        t = df.attr_time.to_numpy(np.int64) / 1000.0
        X = df[['attr_x', 'attr_y', 'attr_z']].to_numpy(np.float32) / G
        o = np.r_[True, np.diff(t) > 0]
        t, X = (t[o], X[o])
        for s, e in segments(t, np.zeros(len(t), int)):
            acc.add(t[s:e], X[s:e], RW_ACTS.index(m.group(1)), LAB_STRIDE, pos=RW_POS.index(m.group(3)))
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/RealWorld' / f'{u}.npz'))

def prep_realworld(workers):
    (_DATA / 'raw/extrasensory/unified/RealWorld').mkdir(parents=True, exist_ok=True)
    res = run(rw_user, sorted(os.listdir(RW_DIR), key=lambda s: int(s[1:])), workers)
    write_meta('RealWorld', dict(labels=RW_ACTS, pos=RW_POS, stride=LAB_STRIDE, source=str(RW_DIR)), res)
KU_DIR = _DATA / 'raw/extrasensory/KU-HAR/2.Trimmed_interpolated_data'
KU_NAMES = ['Stand', 'Sit', 'Talk-sit', 'Talk-stand', 'Stand-sit', 'Lay', 'Lay-stand', 'Pick', 'Jump', 'Push-up', 'Sit-up', 'Walk', 'Walk-backwards', 'Walk-circle', 'Run', 'Stair-up', 'Stair-down', 'Table-tennis']

def ku_user(args):
    u, files = args
    acc = Acc(('rec',))
    for ri, (cid, f) in enumerate(files):
        a = pd.read_csv(f, header=None).to_numpy(float)
        t = a[:, 0]
        X = (a[:, 1:4] / G).astype(np.float32)
        o = np.r_[True, np.diff(t) > 0]
        t, X = (t[o], X[o])
        for s, e in segments(t, np.zeros(len(t), int)):
            acc.add(t[s:e], X[s:e], cid, LAB_STRIDE, rec=ri)
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/KU-HAR' / f'{u}.npz'))

def prep_kuhar(workers):
    (_DATA / 'raw/extrasensory/unified/KU-HAR').mkdir(parents=True, exist_ok=True)
    by = {}
    for d in sorted(os.listdir(KU_DIR)):
        cid = int(d.split('.')[0])
        for f in sorted(glob.glob(str(KU_DIR / d / '*.csv'))):
            by.setdefault(Path(f).stem.split('_')[0], []).append((cid, f))
    res = run(ku_user, sorted(by.items()), workers)
    write_meta('KU-HAR', dict(labels=KU_NAMES, stride=LAB_STRIDE, gravity_removed=True, note='t is intra-recording time; recordings are unordered across sessions. rec = recording index', source=str(KU_DIR)), res)
C24_DIR = _DATA / 'raw/capture24'

def c24_user(path):
    anno = pd.read_csv(_DATA / 'raw/capture24/annotation-label-dictionary.csv', index_col='annotation')
    codes = {a: i for i, a in enumerate(anno.index)}
    df = pd.read_csv(path, dtype={'x': np.float32, 'y': np.float32, 'z': np.float32, 'annotation': str})
    df['annotation'] = df['annotation'].astype('category')
    t = pd.to_datetime(df.time, format='%Y-%m-%d %H:%M:%S.%f').to_numpy('datetime64[ns]').astype(np.int64) / 1000000000.0
    lab = df.annotation.cat.codes.to_numpy()
    cats = list(df.annotation.cat.categories)
    acc = Acc()
    X = df[['x', 'y', 'z']].to_numpy(np.float32)
    unknown = set()
    for s, e in segments(t, lab):
        if lab[s] < 0:
            continue
        a = cats[lab[s]]
        if a not in codes:
            unknown.add(a)
            continue
        acc.add(t[s:e], X[s:e], codes[a], FREE_STRIDE)
    u = Path(path).name.split('.')[0]
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/CAPTURE-24' / f'{u}.npz'), sorted(unknown))

def prep_capture24(workers):
    (_DATA / 'raw/extrasensory/unified/CAPTURE-24').mkdir(parents=True, exist_ok=True)
    anno = pd.read_csv(_DATA / 'raw/capture24/annotation-label-dictionary.csv', index_col='annotation')
    res = run(c24_user, sorted(glob.glob(str(_DATA / 'raw/capture24/P*.csv.gz'))), min(workers, 8))
    unknown = sorted(set(sum([r[2] for r in res], [])))
    write_meta('CAPTURE-24', dict(labels=list(anno.index), groupings={c: anno[c].tolist() for c in anno.columns}, stride=FREE_STRIDE, unknown_annotations=unknown, source=str(C24_DIR)), [(u, n) for u, n, _ in res])
ES_DIR = _DATA / 'raw'
ES_ACTS = ['label:LYING_DOWN', 'label:SITTING', 'label:OR_standing', 'label:FIX_walking', 'label:FIX_running', 'label:BICYCLING']
ES_CTX = ['label:PHONE_IN_POCKET', 'label:PHONE_IN_HAND', 'label:PHONE_IN_BAG', 'label:PHONE_ON_TABLE']

def read_dat(p):
    rows = [l.split() for l in open(p).read().splitlines()]
    a = np.array([r for r in rows if len(r) == 4], float) if rows else np.zeros((0, 4))
    return a.reshape(-1, 4)

def es_user(u):
    lab = pd.read_csv(_DATA / 'raw/extrasensory/ExtraSensory.per_uuid_features_labels' / f'{u}.features_labels.csv', usecols=['timestamp'] + ES_ACTS + ES_CTX)
    A = lab[ES_ACTS].fillna(0).to_numpy()
    C = lab[ES_CTX].fillna(0).to_numpy()
    acc = Acc(('dev', 'ctx'))
    stats = {}
    for di, kind in enumerate(['raw_acc', 'watch_acc']):
        d = ES_DIR / f'extrasensory/ExtraSensory.raw_measurements.{kind}' / kind / u
        if not d.is_dir():
            continue
        mats = {}
        for ts, a, c in zip(lab.timestamp.to_numpy(int), A, C):
            if a.sum() != 1:
                continue
            p = d / f'{ts}.m_{kind}.dat'
            if not p.is_file():
                continue
            m = read_dat(p)
            if len(m) >= 2:
                mats[ts] = (m, int(a.argmax()), int(c.argmax()) if c.sum() == 1 else -1)
        if not mats:
            continue
        mag = np.median([np.median(np.linalg.norm(m[:, 1:], axis=1)) for m, _, _ in list(mats.values())[::max(1, len(mats) // 50)]])
        scale = 1000.0 if kind == 'watch_acc' else G if mag > 3 else 1.0
        tdiv = 1000.0 if np.median([np.median(np.diff(m[:, 0])) for m, _, _ in list(mats.values())[:50]]) > 1 else 1.0
        stats[kind] = dict(raw_median_mag=float(mag), divided_by=scale, time_divided_by=tdiv)
        for ts, (m, y, c) in mats.items():
            o = np.argsort(m[:, 0], kind='stable')
            m = m[o]
            keep = np.r_[True, np.diff(m[:, 0]) > 0]
            m = m[keep]
            t = ts + (m[:, 0] - m[0, 0]) / tdiv
            X = (m[:, 1:] / scale).astype(np.float32)
            for s, e in segments(t, np.zeros(len(t), int)):
                acc.add(t[s:e], X[s:e], y, FREE_STRIDE, dev=di, ctx=c)
    return (u, acc.save(_DATA / 'raw/extrasensory/unified/ExtraSensory' / f'{u}.npz'), stats)

def prep_extrasensory(workers):
    (_DATA / 'raw/extrasensory/unified/ExtraSensory').mkdir(parents=True, exist_ok=True)
    users = sorted((Path(f).name.split('.')[0] for f in glob.glob(str(_DATA / 'raw/extrasensory/ExtraSensory.per_uuid_features_labels/*.features_labels.csv'))))
    res = run(es_user, users, workers)
    write_meta('ExtraSensory', dict(labels=[a.split(':')[1] for a in ES_ACTS], dev=['phone', 'watch'], ctx=[c.split(':')[1] for c in ES_CTX], ctx_note='-1 = unlabeled or non-unique', stride=FREE_STRIDE, unit_conversion={u: s for u, _, s in res}, source=str(ES_DIR)), [(u, n) for u, n, _ in res])
PREP = dict(PAMAP2=prep_pamap2, HHAR=prep_hhar, REALDISP=prep_realdisp, WISDM=prep_wisdm, RealWorld=prep_realworld, KUHAR=prep_kuhar, CAPTURE24=prep_capture24, ExtraSensory=prep_extrasensory)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='+')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    names = list(PREP) if a.datasets == ['all'] else a.datasets
    for n in names:
        PREP[n](a.workers)
