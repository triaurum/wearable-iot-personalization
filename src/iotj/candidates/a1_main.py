from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import ctypes
import json
import sys
import time
from multiprocessing import Pool
import numpy as np
import fin_core as C
from fin_core import ALPHAS, CELLS_CLOCK, CELLS_PLAIN, CUT_GAP, LRS, ROT, SEEDS, SM, SNAPS, lin
OUT = C.RES / 'a1'
PA_GAP = 600
PA_MIN_TUNE, PA_MIN_TEST = (100, 100)

def avail_gb():

    class M(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    m = M()
    m.dwLength = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2 ** 30

def workers(n=None):
    return n or max(4, min(28, int((avail_gb() - 4) / 0.8)))

def jobs(ds, base, seed):
    users = C.users_of(ds, base, seed)
    K = C.Z(ds, base, seed, users[0])['W'].shape[0]
    clock = ds in ('CAPTURE-24', 'ExtraSensory')
    tcs = {}
    owns = {}
    for u in users:
        Zu = C.Z(ds, base, seed, u)
        y, t = (Zu['y_tr'].astype(int), Zu['t_tr'])
        tcs[u] = np.bincount(y, minlength=K).astype(float)
        owns[u] = C.counts(ds, y, t, K) if clock else None
    out = []
    if ds == 'CAPTURE-24' and base in ('y', 'ffy'):
        F = C.folds(users)
        for f in F:
            inn = [u for u in users if u not in set(f)]
            ta = sum((tcs[u] for u in inn))
            pop = (ta + 1) / (ta.sum() + K)
            tot = sum((owns[u] for u in inn))
            out += [(u, users.index(u), pop, tot, np.zeros_like(tot)) for u in f]
    else:
        ta = sum(tcs.values())
        pop = (ta + 1) / (ta.sum() + K)
        tot = sum(owns.values()) if clock else None
        out = [(u, i, pop, tot, owns[u]) for i, u in enumerate(users)]
    return (users, K, out)

def cut_masks(ds, Zu, user):
    ttr, te, ts = (Zu['t_tr'], Zu['t_enr'], Zu['t_sc'])
    if ds == 'CAPTURE-24':
        st = np.load(C.SPL / 'CAPTURE-24' / f'{user}.npz')['stream']
        t0 = np.load(C.UNI / 'CAPTURE-24' / f'{user}.npz')['t'][st == 0].min()
        cut = t0 + 3 * 14400
        m, e, l = (ttr < cut - CUT_GAP, te < cut - CUT_GAP, np.floor((ts - t0) / 14400).astype(int) >= 3)
        if m.sum() < 200 or l.sum() < 100:
            return None
        return (m, e, l)
    if ds == 'PAAWS':
        tc = float(np.median(np.concatenate([ttr, te, Zu['t_vis'], ts])))
        m, e, l = (ttr <= tc - PA_GAP, te <= tc - PA_GAP, ts > tc)
        if m.sum() < PA_MIN_TUNE or l.sum() < PA_MIN_TEST:
            return None
        return (m, e, l)
    return None

def fit_grid(F, y, t, W0, b0, Fe, ye, te, pop, A, ls, ds, K):
    S = lin(F, W0, b0)
    Se = lin(Fe, W0, b0)
    tc = np.bincount(y, minlength=K).astype(float)
    adj = C.prior_u(tc) - np.log(pop)
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    r = {k: {} for k in ('P', 'Sh', 'Sah', 'Pf')}
    acc = lambda z: 100 * float((z.argmax(1) == ye).mean())
    for lr in LRS:
        for ep, (w, b) in C.train_linear(F, y, W0, b0, None, ls, lr, SNAPS).items():
            r['P'][f'{ep}|{lr}'] = acc(lin(Fe, w, b))
        for ep, (w, b) in C.train_linear(F, y, z0, zb, S + adj, ls, lr, SNAPS).items():
            h = lin(Fe, w, b)
            r['Sh'][f'{ep}|{lr}'] = acc(Se + h)
            r['Sah'][f'{ep}|{lr}'] = acc(Se + adj + h)
        if A is not None:
            for ep, (w, b) in C.train_linear(F, y, z0, zb, S + A[C.hours(ds, t)], ls, lr, SNAPS).items():
                r['Pf'][f'{ep}|{lr}'] = acc(Se + A[C.hours(ds, te)] + lin(Fe, w, b))
    return {k: v for k, v in r.items() if v}

def grid_person(a):
    ds, base, seed, u, i, pop, tot, own = a
    Zu = C.Z(ds, base, seed, u)
    W0, b0, K = (Zu['W'], Zu['b'], Zu['W'].shape[0])
    A = None if tot is None else C.table(tot, own, pop)
    F, y, t, Fe, ye, te = (Zu['F_tr'], Zu['y_tr'].astype(int), Zu['t_tr'], Zu['F_enr'], Zu['y_enr'].astype(int), Zu['t_enr'])
    ls = C.lseed(i)
    out = dict(u=u, all=fit_grid(F, y, t, W0, b0, Fe, ye, te, pop, A, ls, ds, K))
    cm = cut_masks(ds, Zu, u)
    if cm is not None and cm[1].sum() >= 30:
        m, e, _ = cm
        out['cut'] = fit_grid(F[m], y[m], t[m], W0, b0, Fe[e], ye[e], te[e], pop, A, ls, ds, K)
    return out

def best_cfg(rows, part, cell):
    rr = [r[part][cell] for r in rows if part in r and cell in r[part]]
    if not rr:
        return (None, None)
    means = {c: float(np.mean([x[c] for x in rr])) for c in rr[0]}
    b = sorted(means, key=lambda c: (-round(means[c], 10), int(c.split('|')[0]), float(c.split('|')[1])))[0]
    return ((int(b.split('|')[0]), float(b.split('|')[1])), means)

def fit_cells(F, y, t, W0, b0, pop, A, ls, ds, K, cfg):
    S = lin(F, W0, b0)
    tc = np.bincount(y, minlength=K).astype(float)
    adj = C.prior_u(tc) - np.log(pop)
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    e, lr = cfg['P']
    M = dict(P=C.train_linear(F, y, W0, b0, None, ls, lr, (e,))[e], tc=tc, adj=adj)
    if cfg.get('Sh') == cfg.get('Sah'):
        e, lr = cfg['Sh']
        M['Sh'] = M['Sah'] = C.train_linear(F, y, z0, zb, S + adj, ls, lr, (e,))[e]
    else:
        for k in ('Sh', 'Sah'):
            e, lr = cfg[k]
            M[k] = C.train_linear(F, y, z0, zb, S + adj, ls, lr, (e,))[e]
    if A is not None:
        e, lr = cfg['Pf']
        M['Pf'] = C.train_linear(F, y, z0, zb, S + A[C.hours(ds, t)], ls, lr, (e,))[e]
    return M

def alpha_person(a):
    ds, base, seed, u, i, pop, tot, own, cfg, cfg_cut = a
    if tot is None:
        return dict(u=u)
    Zu = C.Z(ds, base, seed, u)
    W0, b0, K = (Zu['W'], Zu['b'], Zu['W'].shape[0])
    A = C.table(tot, own, pop)
    F, y, Fe, ye, te = (Zu['F_tr'], Zu['y_tr'].astype(int), Zu['F_enr'], Zu['y_enr'].astype(int), Zu['t_enr'])
    ls = C.lseed(i)
    out = dict(u=u)

    def scan(mask, emask, c):
        e, lr = c['P']
        w, b = C.train_linear(F[mask], y[mask], W0, b0, None, ls, lr, (e,))[e]
        tc = np.bincount(y[mask], minlength=K).astype(float)
        zP = lin(Fe[emask], w, b)
        hr = C.hours(ds, te[emask])
        return {str(al): 100 * float(((zP - C.prior_alpha(tc, pop, al) + A[hr] + np.log(pop)).argmax(1) == ye[emask]).mean()) for al in ALPHAS}
    allm = np.ones(len(y), bool)
    out['all'] = scan(allm, np.ones(len(ye), bool), cfg)
    cm = cut_masks(ds, Zu, u)
    if cm is not None and cm[1].sum() >= 30 and cfg_cut:
        out['cut'] = scan(cm[0], cm[1], cfg_cut)
    return out

def best_alpha(rows, part):
    rr = [r[part] for r in rows if part in r]
    if not rr:
        return (None, None)
    means = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
    b = sorted(means, key=lambda k: (-round(means[k], 10), int(k)))[0]
    return (int(b), means)

def logits(F, t, W0, b0, M, A, pop, al, ds, K, clock):
    S = lin(F, W0, b0)
    z = dict(S=S, G=S + M['adj'], Sh=S + lin(F, *M['Sh']), Sah=S + M['adj'] + lin(F, *M['Sah']), P=lin(F, *M['P']))
    if clock:
        at = A[C.hours(ds, t)]
        z.update(Gh=S + at, Pf=S + at + lin(F, *M['Pf']), Pa=z['P'] + at, Ps=z['P'] - C.prior_alpha(M['tc'], pop, al) + at + np.log(pop))
    return z

def score(Fs, ts, ys, Fv, tv, mask, W0, b0, M, A, pop, al, T, ds, K, clock, cells):
    m = np.zeros((len(cells), 3, 3))
    cf = np.zeros((len(cells), 3, K, K), np.int64)
    zs = logits(Fs, ts, W0, b0, M, A, pop, al, ds, K, clock)
    zv = None if Fv is None else logits(Fv, tv, W0, b0, M, A, pop, al, ds, K, clock)
    tt = ts if Fv is None else np.r_[tv, ts]
    nv = 0 if Fv is None else len(tv)
    idx = np.ones(len(ys), bool) if mask is None else mask
    for ci, c in enumerate(cells):
        z = zs[c] if zv is None else np.r_[zv[c], zs[c]]
        f, g = C.smooth(tt, z, pop, T)
        for vi, p in enumerate((zs[c].argmax(1), f[nv:], g[nv:])):
            q = C.conf(p[idx], ys[idx], K)
            cf[ci, vi] = q
            m[ci, vi] = C.met(q)
    return (m, cf)

def eval_person(a):
    ds, base, seed, u, i, pop, tot, own, cfg, cfg_cut, al, al_cut, T = a
    Zu = C.Z(ds, base, seed, u)
    W0, b0, K = (Zu['W'], Zu['b'], Zu['W'].shape[0])
    clock = tot is not None
    A = C.table(tot, own, pop) if clock else None
    cells = CELLS_CLOCK if clock else CELLS_PLAIN
    F, y, t = (Zu['F_tr'], Zu['y_tr'].astype(int), Zu['t_tr'])
    ls = C.lseed(i)
    M = fit_cells(F, y, t, W0, b0, pop, A, ls, ds, K, cfg)
    ys, ts, tv = (Zu['y_sc'].astype(int), Zu['t_sc'], Zu['t_vis'])
    out = dict(u=u, ev={})

    def run(Fs, Fv, mask=None, MM=None, aa=None, y_=None, t_=None, tv_=None):
        return score(Fs, ts if t_ is None else t_, ys if y_ is None else y_, Fv, tv if tv_ is None else tv_, mask, W0, b0, MM or M, A, pop, al if aa is None else aa, T, ds, K, clock, cells)
    has = Zu.has
    Fv0 = Zu['F_vis_identity'] if has('F_vis_identity') else None
    out['ev']['orig'] = run(Zu['F_sc_identity'], Fv0)
    if has('F_sc_x60'):
        rr = [run(Zu[f'F_sc_{k}'], Zu[f'F_vis_{k}'] if has(f'F_vis_{k}') else None) for k in ROT]
        out['ev']['rot60'] = (np.mean([r[0] for r in rr], 0), np.sum([r[1] for r in rr], 0))
    cm = cut_masks(ds, Zu, u)
    if cm is not None and cfg_cut:
        M2 = fit_cells(F[cm[0]], y[cm[0]], t[cm[0]], W0, b0, pop, A, ls, ds, K, cfg_cut)
        out['ev']['cut'] = run(Zu['F_sc_identity'], Fv0, mask=cm[2], MM=M2, aa=al_cut if al_cut else al)
    if ds == 'ExtraSensory' and len(Zu['y_w']) >= 30:
        out['ev']['watch'] = run(Zu['F_w'], None, y_=Zu['y_w'].astype(int), t_=Zu['t_w'])
    if ds == 'PAAWS':
        for tg in ('right', 'bottom'):
            if len(Zu[f'y_sc_{tg}']) >= 30:
                out['ev'][tg] = run(Zu[f'F_sc_{tg}'], None, y_=Zu[f'y_sc_{tg}'].astype(int), t_=Zu[f't_sc_{tg}'])
    return out

def t_matrix(ds, base, seed, users, K):
    step = C.STEP.get(ds)
    tys = []
    for u in users:
        Zu = C.Z(ds, base, seed, u)
        tys.append((Zu['t_enr'], Zu['y_enr']))
    if step is None:
        step = float(np.median(np.concatenate([np.diff(np.sort(t)) for t, _ in tys if len(t) > 1])))
    return (C.trans_matrix(tys, K, step), step)
PAIRS = [('Pf', 'P'), ('Gh', 'P'), ('Ps', 'Pf'), ('Pa', 'Ps'), ('Pf', 'Gh'), ('Gh', 'S'), ('Pf', 'S'), ('P', 'S'), ('G', 'S'), ('Sh', 'P'), ('Sah', 'P'), ('Sh', 'S'), ('Sah', 'S'), ('Ps', 'P'), ('Pa', 'P')]

def summarize(rows, cells, K, seed):
    res = {}
    evs = sorted({e for r in rows for e in r['ev']})
    for ev in evs:
        rr = [r for r in rows if ev in r['ev']]
        n = len(rr)
        A = np.stack([r['ev'][ev][0] for r in rr])
        Cf = np.sum([r['ev'][ev][1] for r in rr], 0)
        boot = C.make_boot(n, 20261200 + seed)
        d = dict(n=n, cells={}, pairs={})
        iS = cells.index('S')
        for ci, c in enumerate(cells):
            d['cells'][c] = {SM[v]: dict(acc=float(A[:, ci, v, 0].mean()), bacc=float(A[:, ci, v, 1].mean()), f1=float(A[:, ci, v, 2].mean()), kappa=C.kappa(Cf[ci, v]), worse=float((A[:, ci, v, 0] < A[:, iS, v, 0]).mean()), worse5=float((A[:, ci, v, 0] < A[:, iS, v, 0] - 5).mean())) for v in range(3)}
        for a_, b_ in PAIRS:
            if a_ not in cells or b_ not in cells:
                continue
            ia, ib = (cells.index(a_), cells.index(b_))
            d['pairs'][f'{a_}-{b_}'] = {SM[v]: dict(acc=dict(C.vci(A[:, ia, v, 0] - A[:, ib, v, 0], boot), p=C.ttest_p(A[:, ia, v, 0] - A[:, ib, v, 0])), bacc=dict(C.vci(A[:, ia, v, 1] - A[:, ib, v, 1], boot), p=C.ttest_p(A[:, ia, v, 1] - A[:, ib, v, 1]))) for v in range(3)}
        if 'Gh' in cells:
            ig = cells.index('Gh')
            d['pairs']['Gh_unsmoothed-S_fwd'] = dict(acc=C.vci(A[:, ig, 0, 0] - A[:, iS, 1, 0], boot), bacc=C.vci(A[:, ig, 0, 1] - A[:, iS, 1, 1], boot))
            ipf = cells.index('Pf')
            d['pairs']['Pf_unsmoothed-S_fwd'] = dict(acc=C.vci(A[:, ipf, 0, 0] - A[:, iS, 1, 0], boot), bacc=C.vci(A[:, ipf, 0, 1] - A[:, iS, 1, 1], boot))
        res[ev] = d
    return res

def run_one(pool, ds, base, seed, dry=False):
    key = f'{ds}__{base}__{seed}'
    f = OUT / f'{key}.json'
    if f.exists() and (not dry):
        return json.loads(f.read_text(encoding='utf-8'))
    t0 = time.time()
    users, K, J = jobs(ds, base, seed)
    jj = [(ds, base, seed) + tuple(j) for j in J]
    g = pool.map(grid_person, jj, chunksize=1)
    cfg, cfg_cut, grid = ({}, {}, {})
    for c in ('P', 'Sh', 'Sah', 'Pf'):
        b, means = best_cfg(g, 'all', c)
        if b:
            cfg[c] = b
            grid[c] = means
        b2, m2 = best_cfg(g, 'cut', c)
        if b2:
            cfg_cut[c] = b2
            grid[c + '|cut'] = m2
    cuts_n = sum(('cut' in r for r in g))
    ar = pool.map(alpha_person, [x + (cfg, cfg_cut or None) for x in jj], chunksize=2)
    al, ma = best_alpha(ar, 'all')
    al_cut, mc = best_alpha(ar, 'cut')
    C.write_json(OUT / f'{key}.cfg.json', dict(cfg=cfg, cfg_cut=cfg_cut, alpha=al, alpha_cut=al_cut, alpha_means=ma, alpha_cut_means=mc, grid=grid, n=len(users), n_cut=cuts_n, seconds_grid=round(time.time() - t0)))
    if dry:
        print(key, cfg, cfg_cut, al, al_cut, round(time.time() - t0), 's', flush=True)
        return None
    T, step = t_matrix(ds, base, seed, users, K)
    rows = pool.map(eval_person, [x + (cfg, cfg_cut or None, al, al_cut, T) for x in jj], chunksize=1)
    cells = CELLS_CLOCK if J[0][3] is not None else CELLS_PLAIN
    R = dict(key=key, cfg=cfg, cfg_cut=cfg_cut, alpha=al, alpha_cut=al_cut, step=step, T_diag=np.diag(T).tolist(), cells=cells, ev=summarize(rows, cells, K, seed), seconds=round(time.time() - t0), time=time.strftime('%Y-%m-%d %H:%M:%S'))
    np.savez(OUT / f'{key}.npz', users=np.array([r['u'] for r in rows]), **{f'{ev}__m': np.stack([r['ev'][ev][0] if ev in r['ev'] else np.full_like(next(iter(r['ev'].values()))[0], np.nan) for r in rows]) for ev in {e for r in rows for e in r['ev']}})
    C.write_json(f, R)
    print(key, 'Completed', round(time.time() - t0), 's', flush=True)
    return R
GROUPS = {'c24': [('CAPTURE-24', b, s) for b in ('v3', 'central', 'y', 'ffy', 'ra_v3', 'Sa') for s in SEEDS], 'es': [('ExtraSensory', b, s) for b in ('S', 'Sa', 'Sc') for s in SEEDS], 'sc': [(d, b, s) for d in C.SCRIPTED for b in ('S', 'Sa') for s in SEEDS], 'pa': [('PAAWS', 'central', s) for s in SEEDS] + [('PAAWS', 'federated', 0)], 'babu': [('CAPTURE-24', 'babu', s) for s in SEEDS] + [('ExtraSensory', 'babu', s) for s in SEEDS]}

def main():
    grp = sys.argv[1]
    if grp == 'judge':
        import a1_judge
        return a1_judge.main()
    nw = next((int(x) for x in sys.argv[2:] if x.isdigit()), None)
    dry = '--dry' in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    if grp == 'only':
        with Pool(int(sys.argv[5])) as pool:
            run_one(pool, sys.argv[2], sys.argv[3], int(sys.argv[4]), dry)
        return 0
    with Pool(workers(nw)) as pool:
        for ds, base, s in GROUPS[grp]:
            run_one(pool, ds, base, s, dry)
    if not dry:
        C.write_json(C.RES / f'a1_{grp}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
    return 0
if __name__ == '__main__':
    sys.exit(main())
