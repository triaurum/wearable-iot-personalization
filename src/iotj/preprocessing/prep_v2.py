from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import glob
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import common as C
G = 9.80665

def to_rate(t, x, hz):
    if len(t) < 2:
        return None
    fs = 1.0 / np.median(np.diff(t))
    k = 1 if fs <= hz * 1.1 else math.ceil(fs / hz)
    rate = hz * k
    tg = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * rate)) + 1) / rate
    if len(tg) < 2:
        return None
    xu = np.stack([np.interp(tg, t, x[:, c]) for c in range(3)], 1)
    return (resample_poly(xu, 1, k, axis=0) if k > 1 else xu).astype(np.float32)

def c24_user(path):
    cfg = C.DS['CAPTURE-24']
    u = Path(path).name.split('.')[0]
    out = C.UNI / 'CAPTURE-24' / f'{u}.npz'
    if out.exists():
        return (u, -1)
    anno = pd.read_csv(C.RAW / 'capture24' / 'annotation-label-dictionary.csv', index_col='annotation')
    groups = sorted(set(anno['label:WillettsSpecific2018']))
    gmap = {a: groups.index(g) for a, g in anno['label:WillettsSpecific2018'].items()}
    df = pd.read_csv(path, dtype={'x': np.float32, 'y': np.float32, 'z': np.float32, 'annotation': str})
    t = pd.to_datetime(df.time, format='%Y-%m-%d %H:%M:%S.%f').to_numpy('datetime64[ns]').astype(np.int64) / 1000000000.0
    ann = df.annotation.astype('category')
    codes = ann.cat.codes.to_numpy()
    cats = list(ann.cat.categories)
    lab = np.array([gmap.get(c, -1) for c in cats] + [-1])[codes]
    X = df[['x', 'y', 'z']].to_numpy(np.float32)
    del df
    brk = np.r_[0, np.where((np.diff(t) > 1.0) | (lab[1:] != lab[:-1]))[0] + 1, len(t)]
    Xs, ys, ts = ([], [], [])
    W = cfg['win']
    for s, e in zip(brk[:-1], brk[1:]):
        if lab[s] < 0 or e - s < 2:
            continue
        z = to_rate(t[s:e], X[s:e], cfg['hz'])
        if z is None or len(z) < W:
            continue
        n = len(z) // W
        Xs.append(z[:n * W].reshape(n, W, 3))
        ys.append(np.full(n, lab[s], np.int16))
        ts.append(t[s] + np.arange(n) * W / cfg['hz'])
    if not Xs:
        return (u, 0)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=np.concatenate(Xs), y=np.concatenate(ys), t=np.concatenate(ts))
    return (u, int(sum((len(y) for y in ys))))
ES_ACTS = ['label:LYING_DOWN', 'label:SITTING', 'label:OR_standing', 'label:FIX_walking', 'label:FIX_running', 'label:BICYCLING']
ES_CTX = ['label:PHONE_IN_POCKET', 'label:PHONE_IN_HAND', 'label:PHONE_IN_BAG', 'label:PHONE_ON_TABLE']

def read_dat(p, sample_hz=None):
    """Read timestamped phone data or the official XYZ-only watch format.

    ExtraSensory watch files omit timestamps and are sampled at 25 Hz, as
    documented by the dataset publisher. Timestamped four-column exports keep
    their recorded time values. A nominal clock is used only when explicitly
    requested by the watch caller.
    """
    with open(p) as handle:
        rows = [line.split() for line in handle if line.strip()]
    width = 3 if rows and all(len(row) == 3 for row in rows) else 4
    rows = [row for row in rows if len(row) == width]
    if not rows:
        return np.zeros((0, 4))
    a = np.asarray(rows, dtype=float)
    if width == 3:
        if sample_hz is None or sample_hz <= 0:
            raise ValueError('XYZ-only measurements require a positive sample_hz')
        a = np.column_stack((np.arange(len(a)) / sample_hz, a))
    return a[np.isfinite(a).all(axis=1)]

def es_user(u):
    cfg = C.DS['ExtraSensory']
    out = C.UNI / 'ExtraSensory' / f'{u}.npz'
    if out.exists():
        return (u, -1, {})
    label_path = C.RAW / 'extrasensory/ExtraSensory.per_uuid_features_labels' / f'{u}.features_labels.csv'
    if not label_path.is_file():
        label_path = label_path.with_suffix('.csv.gz')
    lab = pd.read_csv(label_path, usecols=['timestamp'] + ES_ACTS + ES_CTX)
    A = lab[ES_ACTS].fillna(0).to_numpy()
    CT = lab[ES_CTX].fillna(0).to_numpy()
    W, hz = (cfg['win'], cfg['hz'])
    Xs, ys, ts, devs, ctxs, stats = ([], [], [], [], [], {})
    for di, kind in enumerate(['raw_acc', 'watch_acc']):
        d = C.RAW / f'extrasensory/ExtraSensory.raw_measurements.{kind}' / kind / u
        if not d.is_dir():
            continue
        mats = {}
        for ts_, a, c in zip(lab.timestamp.to_numpy(int), A, CT):
            if a.sum() != 1:
                continue
            p = d / f'{ts_}.m_{kind}.dat'
            if p.is_file():
                m = read_dat(p, sample_hz=25 if kind == 'watch_acc' else None)
                if len(m) >= 2:
                    mats[ts_] = (m, int(a.argmax()), int(c.argmax()) if c.sum() == 1 else -1)
        if not mats:
            continue
        sample = list(mats.values())[::max(1, len(mats) // 50)]
        mag = np.median([np.median(np.linalg.norm(m[:, 1:], axis=1)) for m, _, _ in sample])
        scale = 1000.0 if kind == 'watch_acc' else G if mag > 3 else 1.0
        tdiv = 1000.0 if np.median([np.median(np.diff(m[:, 0])) for m, _, _ in list(mats.values())[:50]]) > 1 else 1.0
        kept = 0
        for ts_, (m, y, c) in mats.items():
            o = np.argsort(m[:, 0], kind='stable')
            m = m[o]
            m = m[np.r_[True, np.diff(m[:, 0]) > 0]]
            t = (m[:, 0] - m[0, 0]) / tdiv
            if len(t) < 2:
                continue
            brk = np.r_[0, np.where(np.diff(t) > 1.0)[0] + 1, len(t)]
            j = int(np.argmax(np.diff(brk)))
            s, e = (brk[j], brk[j + 1])
            if e - s < 2:
                continue
            t, m = (t[s:e], m[s:e])
            z = to_rate(t, (m[:, 1:] / scale).astype(np.float32), hz)
            if z is None or len(z) < W:
                continue
            Xs.append(z[:W])
            ys.append(y)
            ts.append(float(ts_))
            devs.append(di)
            ctxs.append(c)
            kept += 1
        stats[kind] = dict(raw_median_mag=float(mag), divided_by=scale, time_divided_by=tdiv, minutes=len(mats), windows=kept)
    if not Xs:
        return (u, 0, stats)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=np.stack(Xs).astype(np.float32), y=np.array(ys, np.int16), t=np.array(ts), dev=np.array(devs, np.int8), ctx=np.array(ctxs, np.int8))
    return (u, len(ys), stats)

def run(name, workers):
    (C.UNI / name).mkdir(parents=True, exist_ok=True)
    if name == 'CAPTURE-24':
        jobs = sorted(glob.glob(str(C.RAW / 'capture24' / 'P*.csv.gz')))
        fn = c24_user
        anno = pd.read_csv(C.RAW / 'capture24' / 'annotation-label-dictionary.csv', index_col='annotation')
        labels = sorted(set(anno['label:WillettsSpecific2018']))
    else:
        labels_dir = C.RAW / 'extrasensory/ExtraSensory.per_uuid_features_labels'
        jobs = sorted({path.name.split('.')[0] for pattern in ('*.features_labels.csv', '*.features_labels.csv.gz') for path in labels_dir.glob(pattern)})
        fn = es_user
        labels = [a.split(':')[1] for a in ES_ACTS]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        res = list(pool.map(fn, jobs))
    users = {}
    for r in res:
        u, n = (r[0], r[1])
        if n == -1:
            n = int(len(np.load(C.UNI / name / f'{u}.npz')['y']))
        if n > 0:
            users[u] = n
    cfg = C.DS[name]
    meta = dict(dataset=name, labels=labels, hz=cfg['hz'], win=cfg['win'], window_seconds=cfg['win'] / cfg['hz'], users=users, windows=sum(users.values()))
    if name == 'ExtraSensory':
        meta['dev'] = ['phone', 'watch']
        meta['ctx'] = [c.split(':')[1] for c in ES_CTX]
        meta['unit_stats'] = {r[0]: r[2] for r in res if len(r) > 2 and r[2]}
    C.atomic_json(C.UNI / name / 'meta.json', meta)
    print(f"{name}: {len(users)} participants, {meta['windows']} windows", flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', default=list(C.DS))
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    for n in a.datasets:
        run(n, a.workers if n == 'ExtraSensory' else min(a.workers, 6))
