from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import hashlib
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
HERE = _REPO / 'src/iotj/sensing'
LB = _REPO / 'src/iotj/candidates'
sys.path.insert(0, str(LB))
sys.path.insert(0, str(HERE))
import numpy as np
import a1_main as A1
import fin_core as C
import sens_common as SC
MAIN = list(C.CELLS_PLAIN)
A1_DIR = _REPO / 'results/candidates/results/a1'

def code_hash():
    h = hashlib.sha256()
    for f in ('sens_common.py', 'sens_feat.py', 'sens_main.py'):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()

def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))

def person(a):
    key, ds, base, seed, u, i, pop, cfg, T, fcdir = a
    Zu = C.Z(ds, base, seed, u)
    W0, b0, K = (Zu['W'], Zu['b'], Zu['W'].shape[0])
    F, y, t = (Zu['F_tr'], Zu['y_tr'].astype(int), Zu['t_tr'])
    Mo = A1.fit_cells(F, y, t, W0, b0, pop, None, C.lseed(i), ds, K, cfg)
    Q = np.load(Path(fcdir) / base / f'fed{seed}' / f'{u}.npz')
    ys, ts, tv, yv = (Zu['y_sc'].astype(int), Zu['t_sc'], Zu['t_vis'], Zu['y_vis'].astype(int))
    if not (np.array_equal(Q['y_sc'].astype(int), ys) and np.array_equal(Q['t_sc'], ts) and np.array_equal(Q['t_vis'], tv) and np.array_equal(Q['y_vis'].astype(int), yv)):
        raise ValueError(f'{base} {seed} {u}: new feature windows differ from existing cache')
    nT, nG = (len(SC.NAMES), len(SC.TGRID))
    m = np.zeros((nT, len(MAIN), 3, 3))
    cf = np.zeros((nT, len(MAIN), K, K), np.int32)
    accS_vis, chg_vis, chg_sc, margin_sc, dis_GS = (np.zeros(nT) for _ in range(5))
    nll_vis, accG_T = (np.zeros((nT, nG)), np.zeros((nT, nG)))
    rv, rs = (np.arange(len(yv)), np.arange(len(ys)))
    p0v = p0s = None
    for j, k in enumerate(SC.NAMES):
        Fs, Fv = (Q[f'F_sc_{k}'], Q[f'F_vis_{k}'])
        mm, cc = A1.score(Fs, ts, ys, Fv, tv, None, W0, b0, Mo, None, pop, None, T, ds, K, False, MAIN)
        m[j], cf[j] = (mm, cc[:, 0])
        zs, zv = (C.lin(Fs, W0, b0).astype(np.float64), C.lin(Fv, W0, b0).astype(np.float64))
        ps, pv = (zs.argmax(1), zv.argmax(1))
        if j == 0:
            p0s, p0v = (ps, pv)
        accS_vis[j] = 100 * float((pv == yv).mean())
        chg_vis[j] = float((pv != p0v).mean())
        chg_sc[j] = float((ps != p0s).mean())
        pr = np.exp(log_softmax(zs))
        top = np.sort(pr, 1)
        margin_sc[j] = float((top[:, -1] - top[:, -2]).mean())
        dis_GS[j] = float(((zs + Mo['adj']).argmax(1) != ps).mean())
        for g, Tt in enumerate(SC.TGRID):
            nll_vis[j, g] = -float(log_softmax(zv / Tt)[rv, yv].sum())
            accG_T[j, g] = 100 * float(((zs / Tt + Mo['adj']).argmax(1) == ys).mean())
    kd = [float(np.abs(Q[f'F_{r}_{k}'] - Zu[f'F_{r}_{k}']).max()) if Zu.has(f'F_{r}_{k}') else float('nan') for r in ('sc', 'vis') for k in ('identity', 'x60', 'y60', 'z60')]
    maj_vis = 100 * float(np.bincount(yv, minlength=K).max() / len(yv))
    return dict(key=key, u=u, m=m, cf=cf, accS_vis=accS_vis, chg_vis=chg_vis, chg_sc=chg_sc, margin_sc=margin_sc, dis_GS=dis_GS, nll_vis=nll_vis, accG_T=accG_T, kdiff=np.array(kd), maj_vis=maj_vis, pop=np.asarray(pop, float), nvis=len(yv), nsc=len(ys))
ARR = ('m', 'cf', 'accS_vis', 'chg_vis', 'chg_sc', 'margin_sc', 'dis_GS', 'nll_vis', 'accG_T', 'kdiff', 'maj_vis', 'pop', 'nvis', 'nsc')

def main():
    args = sys.argv[1:]
    nw = next((int(x) for x in args if x.isdigit()), None)
    limit = int(args[args.index('--limit') + 1]) if '--limit' in args else None
    out = Path(args[args.index('--out') + 1]) if '--out' in args else _REPO / 'results/sensing/results'
    fcdir = args[args.index('--fc') + 1] if '--fc' in args else SC.SENS_FC
    udir = out / 'units'
    udir.mkdir(parents=True, exist_ok=True)
    ch = code_hash()
    t0 = time.time()
    tasks, expect, order = ([], {}, {})
    for ds, base, s in SC.UNITS:
        if '--bases' in args and base not in args[args.index('--bases') + 1].split(','):
            continue
        key = f'{ds}__{base}__{s}'
        if (udir / f'{key}.npz').exists():
            continue
        cfg = C.read_json(A1_DIR / f'{key}.cfg.json')['cfg']
        users, K, J = A1.jobs(ds, base, s)
        J = J[:limit] if limit else J
        T, _ = A1.t_matrix(ds, base, s, users, K)
        expect[key], order[key] = (len(J), [j[0] for j in J])
        tasks += [(key, ds, base, s, u, i, pop, cfg, T, fcdir) for u, i, pop, _t, _o in J]
    print(f'Units {len(expect)}, participant-seed pairs {len(tasks)}', flush=True)
    got = {k: [] for k in expect}
    if tasks:
        with Pool(A1.workers(nw)) as pool:
            for r in pool.imap_unordered(person, tasks, chunksize=1):
                k = r['key']
                got[k].append(r)
                if len(got[k]) == expect[k]:
                    rows = sorted(got[k], key=lambda x: order[k].index(x['u']))
                    tmp = udir / f'{k}.{os.getpid()}.tmp.npz'
                    np.savez_compressed(tmp, users=np.array([x['u'] for x in rows]), names=np.array(SC.NAMES), limit=np.array(-1 if limit is None else limit), code_hash=np.array(ch), **{a_: np.stack([np.asarray(x[a_]) for x in rows]) for a_ in ARR})
                    os.replace(tmp, udir / f'{k}.npz')
                    print(f'{k} Completed ({len(rows)} participants), elapsed {round(time.time() - t0)} seconds', flush=True)
                    got[k] = []
    C.write_json(out / 'MAIN_DONE.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0), units=sorted(expect), limit=limit, code_hash=ch))
    return 0
if __name__ == '__main__':
    sys.exit(main())
