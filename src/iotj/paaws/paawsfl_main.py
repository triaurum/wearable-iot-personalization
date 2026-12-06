from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
HERE = _REPO / 'src/iotj/paaws'
EXP = _REPO / 'src/iotj'
LB = _REPO / 'src/iotj/candidates'
SENS = _REPO / 'src/iotj/sensing'
sys.path.insert(0, str(LB))
sys.path.insert(0, str(SENS))
sys.path.insert(0, str(HERE))
import numpy as np
import a1_main as A1
import fin_core as C
import sens_common as SC
import paawsfl_common as PC
DS = 'PAAWSFL'
MAIN = list(C.CELLS_PLAIN)
UNITS = [('fl', s) for s in (0, 1, 2)] + [('ffl', s) for s in (0, 1, 2)]
FCDIR = Path(_iotj_path('derived/paawsfl/fc'))
HC = ['H1', 'H2', 'H3', 'H4']
MIN_A, MIN_T = (200, 100)
GAP = 3600.0
STEP = 10.0
SM = json.loads((PC.SPL / 'split_meta.json').read_text(encoding='utf-8'))

def code_hash():
    h = hashlib.sha256()
    for f in (_REPO / 'src/iotj/paaws/paawsfl_common.py', _REPO / 'src/iotj/paaws/paawsfl_feat.py', _REPO / 'src/iotj/paaws/paawsfl_main.py', _REPO / 'src/iotj/sensing/sens_common.py', _REPO / 'src/iotj/sensing/sens_feat.py'):
        h.update(f.read_bytes())
    return h.hexdigest()

def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))

def load(fcdir, variant, seed, u):
    return np.load(Path(fcdir) / variant / f'fed{seed}' / f'{u}.npz')

def even(idx, t, n):
    idx = idx[np.argsort(t[idx], kind='stable')]
    return idx if len(idx) <= n else idx[np.linspace(0, len(idx) - 1, n).round().astype(int)]

def unit_jobs(fcdir, variant, seed, users):
    tcs = {u: np.bincount(load(fcdir, variant, seed, u)['y_tr'].astype(int), minlength=PC.K).astype(float) for u in users}
    out = []
    for i, u in enumerate(users):
        if variant == 'fl':
            inn = users
        else:
            fold = next((f for f in SM['folds'] if u in f))
            inn = [x for x in SM['eval_users'] if x not in set(fold)]
        ta = sum((tcs[x] for x in inn if x in tcs)) if variant == 'fl' else sum((np.bincount(np.load(PC.SPL / f'{x}.npz')['yk'][np.load(PC.SPL / f'{x}.npz')['part'] == 0].astype(int), minlength=PC.K).astype(float) for x in inn))
        out.append((u, i, (ta + 1) / (ta.sum() + PC.K)))
    return out

def grid_person(a):
    variant, seed, u, i, pop, fcdir = a
    Z = load(fcdir, variant, seed, u)
    W0, b0 = (Z['W'], Z['b'])
    return dict(u=u, all=A1.fit_grid(Z['F_tr'], Z['y_tr'].astype(int), Z['t_tr'], W0, b0, Z['F_enr'], Z['y_enr'].astype(int), Z['t_enr'], pop, None, C.lseed(i), DS, PC.K))

def hcells(Z):
    t0 = float(Z['t0'])
    ttr, tsc = (Z['t_tr'], Z['t_sc'])
    dtr, dsc = (Z['day_tr'].astype(int), Z['day_sc'].astype(int))
    wtr = Z['wd_tr'].astype(int)
    ptr = np.floor((ttr - t0) / 14400).astype(int)
    psc = np.floor((tsc - t0) / 14400).astype(int)
    hr = lambda t: (t % 86400 // 3600).astype(int)
    out = {}
    itr, isc = (np.arange(len(ttr)), np.arange(len(tsc)))
    A = itr[ttr < t0 + 11 * 3600]
    T = isc[(tsc >= t0 + 12 * 3600) & (tsc < t0 + 24 * 3600)]
    out['H1'] = (A, T)
    A = itr[ttr < t0 + 23 * 3600]
    T = isc[dsc == 1]
    out['H2'] = (A, T)
    dates = np.unique(np.floor(np.r_[ttr, tsc] / 86400).astype(int))
    wk = [d for d in dates if (d + 3) % 7 >= 5]
    wend_tr = np.zeros(len(ttr), bool)
    if wk:
        d0 = wk[0]
        wend = {d0, d0 + 1} if (d0 + 3) % 7 == 5 else {d0}
        A = itr[(wtr <= 4) & (ttr < d0 * 86400 - GAP)]
        T = isc[np.isin(np.floor(tsc / 86400).astype(int), list(wend))]
        wend_tr = np.isin(np.floor(ttr / 86400).astype(int), list(wend))
        out['H3'] = (A, T)
    else:
        out['H3'] = (itr[:0], isc[:0])
    dmax = int(max(dtr.max(), dsc.max()))
    A = itr[dtr <= 1]
    T = isc[dsc >= dmax - 1] if dmax - 1 >= 3 else isc[:0]
    out['H4'] = (A, T)
    res = {}
    for h, (A, T) in out.items():
        B = itr[np.isin(ptr, np.unique(psc[T]))] if len(T) else itr[:0]
        if h == 'H3':
            B = B[wend_tr[B]]
        nA, nB = (len(A), len(B))
        n = min(nA, nB)
        info = dict(nA=nA, nB=nB, n=n, nT=int(len(T)))
        if n < MIN_A or len(T) < MIN_T:
            res[h] = (None, info)
            continue
        A2, B2 = (even(A, ttr, n), even(B, ttr, n))
        info['gap_s'] = float(tsc[T].min() - ttr[A2].max())
        info['same_size'] = bool(len(A2) == len(B2) and len(np.intersect1d(A2, B2)) == 0)
        res[h] = (dict(A=A2, B=B2, T=T), info)
    return res
SNAPS_B = (1, 3, 10, 30, 100, 300)

def fit_grid2(F, y, W0, b0, Fe, ye, pop, ls, K, snaps):
    S, Se = (C.lin(F, W0, b0), C.lin(Fe, W0, b0))
    adj = C.prior_u(np.bincount(y, minlength=K).astype(float)) - np.log(pop)
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    r = {'P': {}, 'Sh': {}, 'Sah': {}}
    acc = lambda z: 100 * float((z.argmax(1) == ye).mean())
    for lr in C.LRS:
        for ep, (w, b) in C.train_linear(F, y, W0, b0, None, ls, lr, snaps).items():
            r['P'][f'{ep}|{lr}'] = acc(C.lin(Fe, w, b))
        for ep, (w, b) in C.train_linear(F, y, z0, zb, S + adj, ls, lr, snaps).items():
            hh = C.lin(Fe, w, b)
            r['Sh'][f'{ep}|{lr}'] = acc(Se + hh)
            r['Sah'][f'{ep}|{lr}'] = acc(Se + adj + hh)
    return r

def bgrid_person(a):
    variant, seed, u, i, pop, fcdir = a
    Z = load(fcdir, variant, seed, u)
    W0, b0 = (Z['W'], Z['b'])
    F, y, t = (Z['F_tr'], Z['y_tr'].astype(int), Z['t_tr'])
    Fe, ye = (Z['F_enr'], Z['y_enr'].astype(int))
    out = dict(u=u, cells={})
    allidx = np.arange(len(y))
    for h, (d, info) in hcells(Z).items():
        if d is not None:
            R = even(allidx, t, len(d['A']))
            out['cells'][h] = fit_grid2(F[R], y[R], W0, b0, Fe, ye, pop, C.lseed(i), PC.K, SNAPS_B)
    s = np.load(PC.SPL / f'{u}.npz')
    fed = PC.feature_fed_mask(Z, s)
    out['cells']['fed'] = fit_grid2(F[fed], y[fed], W0, b0, Fe, ye, pop, C.lseed(i), PC.K, SNAPS_B)
    return out

def person(a):
    key, variant, seed, u, i, pop, cfg, Tm, fcdir, cfgB, cfgF = a
    Z = load(fcdir, variant, seed, u)
    W0, b0, K = (Z['W'], Z['b'], PC.K)
    F, y, t = (Z['F_tr'], Z['y_tr'].astype(int), Z['t_tr'])
    ls = C.lseed(i)
    Mo = A1.fit_cells(F, y, t, W0, b0, pop, None, ls, DS, K, cfg)
    ys, ts, tv, yv = (Z['y_sc'].astype(int), Z['t_sc'], Z['t_vis'], Z['y_vis'].astype(int))
    oks, okv = (Z['ok_sc'], Z['ok_vis'])
    nT, nG = (len(SC.NAMES), len(SC.TGRID))
    lin = lambda Fx: C.lin(Fx, W0, b0).astype(np.float64)

    def sc(Fs, ts_, ys_, Fv, tv_, M):
        return A1.score(Fs, ts_, ys_, Fv, tv_, None, W0, b0, M, None, pop, None, Tm, DS, K, False, MAIN)
    m = np.zeros((nT, len(MAIN), 3, 3))
    cf = np.zeros((nT, len(MAIN), K, K), np.int32)
    accS_vis, chg_vis, chg_sc, margin_sc, dis_GS = (np.zeros(nT) for _ in range(5))
    nll_vis, accG_T = (np.zeros((nT, nG)), np.zeros((nT, nG)))
    rv = np.arange(len(yv))
    p0s = p0v = None
    for j, k in enumerate(SC.NAMES):
        Fs, Fv = (Z[f'F_sc_{k}'], Z[f'F_vis_{k}'])
        mm, cc = sc(Fs, ts, ys, Fv, tv, Mo)
        m[j], cf[j] = (mm, cc[:, 0])
        zs, zv = (lin(Fs), lin(Fv))
        ps, pv = (zs.argmax(1), zv.argmax(1))
        if j == 0:
            p0s, p0v = (ps, pv)
        accS_vis[j] = 100 * float((pv == yv).mean())
        chg_vis[j] = float((pv != p0v).mean())
        chg_sc[j] = float((ps != p0s).mean())
        top = np.sort(np.exp(log_softmax(zs)), 1)
        margin_sc[j] = float((top[:, -1] - top[:, -2]).mean())
        dis_GS[j] = float(((zs + Mo['adj']).argmax(1) != ps).mean())
        for g, Tt in enumerate(SC.TGRID):
            nll_vis[j, g] = -float(log_softmax(zv / Tt)[rv, yv].sum())
            accG_T[j, g] = 100 * float(((zs / Tt + Mo['adj']).argmax(1) == ys).mean())
    maj_vis = 100 * float(np.bincount(yv, minlength=K).max() / len(yv))
    nP = len(PC.TARGETS)
    mr = np.full((nP, 2, len(MAIN), 3, 3), np.nan)
    cfr = np.zeros((nP, 2, len(MAIN), K, K), np.int32)
    accS_vis_r, margin_sc_r, dis_GS_r = (np.full((nP, 2), np.nan), np.full((nP, 2), np.nan), np.full((nP, 2), np.nan))
    chg_vis_r, chg_sc_r, maj_vis_r = (np.full(nP, np.nan), np.full(nP, np.nan), np.full(nP, np.nan))
    nvalid_r = np.zeros((nP, 2), int)
    for pi, p in enumerate(PC.TARGETS):
        sv, ss = (okv[:, pi], oks[:, pi])
        nvalid_r[pi] = (int(sv.sum()), int(ss.sum()))
        if sv.sum() < 30 or ss.sum() < 30:
            continue
        preds = []
        for ci, kk in enumerate(('identity', p)):
            Fs, Fv = (Z[f'F_sc_{kk}'][ss], Z[f'F_vis_{kk}'][sv])
            mm, cc = sc(Fs, ts[ss], ys[ss], Fv, tv[sv], Mo)
            mr[pi, ci], cfr[pi, ci] = (mm, cc[:, 0])
            zs, zv = (lin(Fs), lin(Fv))
            accS_vis_r[pi, ci] = 100 * float((zv.argmax(1) == yv[sv]).mean())
            top = np.sort(np.exp(log_softmax(zs)), 1)
            margin_sc_r[pi, ci] = float((top[:, -1] - top[:, -2]).mean())
            dis_GS_r[pi, ci] = float(((zs + Mo['adj']).argmax(1) != zs.argmax(1)).mean())
            preds.append((zv.argmax(1), zs.argmax(1)))
        chg_vis_r[pi] = float((preds[1][0] != preds[0][0]).mean())
        chg_sc_r[pi] = float((preds[1][1] != preds[0][1]).mean())
        maj_vis_r[pi] = 100 * float(np.bincount(yv[sv], minlength=K).max() / sv.sum())
    m5 = np.full((2, len(MAIN), 3, 3), np.nan)
    sv, ss = (okv[:, 0], oks[:, 0])
    if sv.sum() >= 30 and ss.sum() >= 30:
        for ci, kk in enumerate(('mx', 'my')):
            m5[ci] = sc(Z[f'F_sc_{kk}'][ss], ts[ss], ys[ss], Z[f'F_vis_{kk}'][sv], tv[sv], Mo)[0]
    hc = hcells(Z)
    mb = np.full((len(HC), 2, len(MAIN), 3, 3), np.nan)
    cfb = np.zeros((len(HC), 2, len(MAIN), K, K), np.int32)
    nb = np.zeros((len(HC), 4), int)
    propsA, propsB, propsT = (np.full((len(HC), K), np.nan) for _ in range(3))
    gapb = np.full(len(HC), np.nan)
    same = np.zeros(len(HC), bool)
    Fsc = Z['F_sc_identity']
    for hi, h in enumerate(HC):
        d, info = hc[h]
        nb[hi] = (info['nA'], info['nB'], info['n'], info['nT'])
        if d is None or cfgB.get(h) is None:
            continue
        gapb[hi], same[hi] = (info['gap_s'], info['same_size'])
        T = d['T']
        propsT[hi] = np.bincount(ys[T], minlength=K) / len(T)
        for xi, xk in enumerate(('A', 'B')):
            X_ = d[xk]
            Mx = A1.fit_cells(F[X_], y[X_], t[X_], W0, b0, pop, None, ls, DS, K, cfgB[h])
            mm, cc = sc(Fsc[T], ts[T], ys[T], None, None, Mx)
            mb[hi, xi], cfb[hi, xi] = (mm, cc[:, 0])
            (propsA if xk == 'A' else propsB)[hi] = np.bincount(y[X_], minlength=K) / len(X_)
    sp = np.load(PC.SPL / f'{u}.npz')
    fed = PC.feature_fed_mask(Z, sp)
    mf = np.full((3, len(MAIN), 3, 3), np.nan)
    Mf = A1.fit_cells(F[fed], y[fed], t[fed], W0, b0, pop, None, ls, DS, K, cfgF)
    mf[0] = sc(Z['F_sc_identity'], ts, ys, Z['F_vis_identity'], tv, Mf)[0]
    sv, ss = (okv[:, 0], oks[:, 0])
    if sv.sum() >= 30 and ss.sum() >= 30:
        mf[1] = sc(Z['F_sc_identity'][ss], ts[ss], ys[ss], Z['F_vis_identity'][sv], tv[sv], Mf)[0]
        mf[2] = sc(Z['F_sc_RightWrist'][ss], ts[ss], ys[ss], Z['F_vis_RightWrist'][sv], tv[sv], Mf)[0]
    return dict(key=key, u=u, m=m, cf=cf, accS_vis=accS_vis, chg_vis=chg_vis, chg_sc=chg_sc, margin_sc=margin_sc, dis_GS=dis_GS, nll_vis=nll_vis, accG_T=accG_T, maj_vis=maj_vis, pop=np.asarray(pop, float), nvis=len(yv), nsc=len(ys), mr=mr, cfr=cfr, accS_vis_r=accS_vis_r, margin_sc_r=margin_sc_r, dis_GS_r=dis_GS_r, chg_vis_r=chg_vis_r, chg_sc_r=chg_sc_r, maj_vis_r=maj_vis_r, nvalid_r=nvalid_r, m5=m5, mb=mb, cfb=cfb, nb=nb, propsA=propsA, propsB=propsB, propsT=propsT, gapb=gapb, same=same, ntr=len(y), k6=float(Z['k6']), mf=mf, nfed=int(fed.sum()))
ARR = ('m', 'cf', 'accS_vis', 'chg_vis', 'chg_sc', 'margin_sc', 'dis_GS', 'nll_vis', 'accG_T', 'maj_vis', 'pop', 'nvis', 'nsc', 'mr', 'cfr', 'accS_vis_r', 'margin_sc_r', 'dis_GS_r', 'chg_vis_r', 'chg_sc_r', 'maj_vis_r', 'nvalid_r', 'm5', 'mb', 'cfb', 'nb', 'propsA', 'propsB', 'propsT', 'gapb', 'same', 'ntr', 'k6', 'mf', 'nfed')

def workers(n=None):
    return n or max(4, min(28, int((A1.avail_gb() - 6) / 1.2)))

def main():
    args = sys.argv[1:]
    nw = next((int(x) for x in args if x.isdigit()), None)
    limit = int(args[args.index('--limit') + 1]) if '--limit' in args else None
    out = Path(args[args.index('--out') + 1]) if '--out' in args else _REPO / 'results/paaws/results'
    fcdir = Path(args[args.index('--fc') + 1]) if '--fc' in args else FCDIR
    units = [(x.split(':')[0], int(x.split(':')[1])) for x in args[args.index('--units') + 1].split(',')] if '--units' in args else UNITS
    udir = out / 'units'
    udir.mkdir(parents=True, exist_ok=True)
    (out / 'cfg').mkdir(parents=True, exist_ok=True)
    ch = code_hash()
    t0 = time.time()
    users_all = SM['eval_users'][:limit] if limit else SM['eval_users']
    if '--users' in args:
        users_all = args[args.index('--users') + 1].split(',')
        limit = len(users_all)
    with Pool(workers(nw)) as pool:
        for variant, seed in units:
            key = f'{DS}__{variant}__{seed}'
            if (udir / f'{key}.npz').exists():
                continue
            users = [u for u in users_all if (fcdir / variant / f'fed{seed}' / f'{u}.npz').exists()]
            if len(users) < len(users_all):
                print(f'{key}: feature cache only has {len(users)}/{len(users_all)} participants, skipping', flush=True)
                continue
            J = unit_jobs(fcdir, variant, seed, users)
            g = pool.map(grid_person, [(variant, seed, u, i, pop, fcdir) for u, i, pop in J], chunksize=1)
            cfg, grid = ({}, {})
            for c in ('P', 'Sh', 'Sah'):
                b, means = A1.best_cfg(g, 'all', c)
                cfg[c], grid[c] = (b, means)
            tys = [(load(fcdir, variant, seed, u)['t_enr'], load(fcdir, variant, seed, u)['y_enr']) for u in users]
            Tm = C.trans_matrix(tys, PC.K, STEP)
            gb = pool.map(bgrid_person, [(variant, seed, u, i, pop, fcdir) for u, i, pop in J], chunksize=1)
            cfgB, gridB = ({}, {})
            for h in HC + ['fed']:
                rr = [dict(all=r['cells'][h]) for r in gb if h in r['cells']]
                b, means = A1.best_cfg(rr, 'all', 'P') if rr else (None, None)
                cc = {}
                for c in ('P', 'Sh', 'Sah'):
                    bb, mm = A1.best_cfg(rr, 'all', c) if rr else (None, None)
                    cc[c] = bb
                    gridB[f'{h}|{c}'] = mm
                cfgB[h] = cc if rr else None
            cfgF = cfgB.pop('fed')
            C.write_json(out / 'cfg' / f'{key}.json', dict(cfg=cfg, grid=grid, cfgB=cfgB, cfgF=cfgF, gridB=gridB, snapsB=list(SNAPS_B), T_diag=np.diag(Tm).tolist(), n=len(users), seconds=round(time.time() - t0)))
            rows = pool.map(person, [(key, variant, seed, u, i, pop, cfg, Tm, fcdir, cfgB, cfgF) for u, i, pop in J], chunksize=1)
            rows = sorted(rows, key=lambda x: users.index(x['u']))
            tmp = udir / f'{key}.{os.getpid()}.tmp.npz'
            np.savez_compressed(tmp, users=np.array([x['u'] for x in rows]), names=np.array(SC.NAMES), targets=np.array(PC.TARGETS), hcells=np.array(HC), limit=np.array(-1 if limit is None else limit), code_hash=np.array(ch), cfg=np.array(json.dumps(cfg)), cfgB=np.array(json.dumps(cfgB)), cfgF=np.array(json.dumps(cfgF)), **{a_: np.stack([np.asarray(x[a_]) for x in rows]) for a_ in ARR})
            os.replace(tmp, udir / f'{key}.npz')
            print(f'{key} Completed ({len(rows)} participants), elapsed {round(time.time() - t0)} seconds', flush=True)
    done_name = args[args.index('--done') + 1] if '--done' in args else 'MAIN_DONE.json'
    missing = [f'{v}:{s}' for v, s in units if not (udir / f'{DS}__{v}__{s}.npz').exists()]
    if missing:
        print('Unfinished units: ', missing, flush=True)
        return 1
    C.write_json(out / done_name, dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0), units=[f'{v}:{s}' for v, s in units], limit=limit, code_hash=ch))
    return 0
if __name__ == '__main__':
    sys.exit(main())
