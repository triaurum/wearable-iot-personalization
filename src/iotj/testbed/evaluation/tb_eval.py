from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for _v in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ.setdefault(_v, '1')
import numpy as np
import pandas as pd
import torch
HERE = _REPO / 'src/iotj/testbed/evaluation'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(_REPO / 'src/iotj/metrics'))
import eval_models as EM
import hcore as H
import v2core as V
UNI = _DATA / 'raw/extrasensory/unified'
SPL = _DATA / 'raw/extrasensory/splits'
TRN = _REPO / 'src/iotj/testbed/results/training'
OUT = _REPO / 'src/iotj/testbed/results/evaluation'
DS_TB = {'PAMAP2': 'TB_PAMAP2', 'HHAR': 'TB_HHAR', 'REALDISP': 'TB_REALDISP', 'WISDM': 'TB_WISDM', 'RealWorld': 'TB_RealWorld', 'CAPTURE-24': 'TB_CAPTURE24', 'ExtraSensory': 'TB_ExtraSensory'}
DS_LIST = list(DS_TB)
DELTA, ALPHA = (0.02, 0.05)
CAP_ENR, CAP_POOL, N_DRAW = (600, 1000, 300)
ANGLES_F2, ANGLES_HEAVY = ([15, 30, 60, 120, 180], [60, 120, 180])
KS = [8, 16, 32, 64]
ALPHAS = [0.25, 0.5, 0.75]
U1_ALGOS = ['FedAvg', 'FedROD', 'Ditto', 'FedALA']
U2_ALGOS = ['FedAvg', 'FedROD', 'Ditto', 'APFL', 'FedALA']
ROT_GRID, ROT_KEEP, ROT_SUB, TAU_DRAWS = (2000, 32, 300, 20)
D3M_K, D3M_REF = (20, 50)
TIER_RATIO = 0.7

def to_in(Xw):
    return np.ascontiguousarray(Xw.transpose(0, 2, 1)[:, :, None, :]).astype(np.float32)

def rotation_grid(n, seed=12345):
    q = np.random.default_rng(seed).normal(size=(n - 1, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1), np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
    return np.concatenate([np.eye(3)[None], R], 0)
GRID = rotation_grid(ROT_GRID)

def blocks(y, t):
    b = np.zeros(len(y), int)
    for c in np.unique(y):
        i = np.where(y == c)[0]
        i = i[np.argsort(t[i], kind='stable')]
        b[i] = c * 100000 + np.arange(len(i)) // 5
    return b

def cap(idx, y, t, n):
    if len(idx) <= n:
        return idx
    out = []
    for c in np.unique(y[idx]):
        ic = idx[y[idx] == c]
        ic = ic[np.argsort(t[ic], kind='stable')]
        m = max(1, int(round(n * len(ic) / len(idx))))
        out.append(ic[np.linspace(0, len(ic) - 1, min(m, len(ic))).round().astype(int)])
    return np.concatenate(out)

def mmd(A, B):
    d = np.concatenate([A, B])
    g = 1.0 / max(np.median(((d[:200, None] - d[None, :200]) ** 2).sum(-1)), 1e-06)
    k = lambda P, Q: np.exp(-g * np.maximum((P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None] - 2 * P @ Q.T, 0))
    return float(k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean())

@torch.no_grad()
def feats_rot(m, W, Rs, bs=8192):
    m.eval()
    f = EM._body(m)
    nv = len(W)
    V = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float64)).to(EM.DEV)
    G = torch.from_numpy(np.ascontiguousarray(Rs, dtype=np.float64)).to(EM.DEV)
    out = []
    for i in range(0, len(Rs) * nv, bs):
        j = torch.arange(i, min(i + bs, len(Rs) * nv), device=EM.DEV)
        x = torch.bmm(V[j % nv], G[j // nv]).float().permute(0, 2, 1).unsqueeze(2).contiguous()
        out.append(f(x).float().cpu().numpy())
    return np.concatenate(out)

class DS:

    def __init__(self, name, seed):
        self.name, self.seed, self.tb = (name, seed, DS_TB[name])
        self.sm = json.loads((SPL / name / 'split_meta.json').read_text(encoding='utf-8'))
        self.C = len(self.sm['classes'])
        info = json.loads((_DATA / 'clients' / self.tb / 'clients.json').read_text(encoding='utf-8'))
        self.cid = {c['user']: c['cid'] for c in info['clients']}
        self.users = [u for u in self.sm['eval_users'] if u in self.cid]
        a = json.loads((TRN / self.tb / 'FedAvg' / f'seed{seed}' / 'args.json').read_text(encoding='utf-8'))
        self.rounds = sorted(a['ckpt'])
        self.rk = {k: self.rounds[k] for k in range(11)}

    def ckpt(self, algo, k):
        return torch.load(TRN / self.tb / algo / f'seed{self.seed}' / f'ckpt_r{self.rk[k]}.pt', weights_only=False, map_location='cpu')

    def user(self, u):
        z = np.load(UNI / self.name / f'{u}.npz')
        s = np.load(SPL / self.name / f'{u}.npz')
        X, t, yk, st, pt = (z['X'], z['t'], s['yk'].astype(int), s['stream'], s['part'])
        usable = self.sm['usable'][u]
        ok = np.isin(yk, usable)
        P = {}
        src = (st == 0) & ok
        P['tr'] = np.where((st == 0) & (pt == 0) & (yk >= 0))[0]
        P['enr'] = cap(np.where(src & (pt == 1))[0], yk, t, CAP_ENR)
        P['vis_src'] = cap(np.where(src & (pt == 2))[0], yk, t, CAP_POOL)
        P['sc_src'] = cap(np.where(src & (pt == 3))[0], yk, t, CAP_POOL)
        for k, tn in enumerate(self.sm['targets'], 1):
            for part, nm in ((2, 'vis'), (3, 'sc')):
                P[f'{nm}_{tn}'] = cap(np.where((st == k) & (pt == part) & ok)[0], yk, t, CAP_POOL)
        if self.name == 'ExtraSensory' and 'ctx' in z:
            ctx = z['ctx']
            for nm, cond in (('pocket', ctx == 0), ('other', np.isin(ctx, [1, 2, 3]))):
                for part, pn in ((2, 'vis'), (3, 'sc')):
                    P[f'{pn}_nat{nm}'] = cap(np.where(src & (pt == part) & cond)[0], yk, t, CAP_POOL)
        return dict(X=X, t=t, y=yk, P=P, usable=usable)

def norm_pi(pi, y_a, y_b, C):
    pres = np.zeros(C, bool)
    pres[np.intersect1d(np.unique(y_a), np.unique(y_b))] = True
    p = np.where(pres, pi, 0.0)
    return p / p.sum() if p.sum() > 0 else None

def plan(ds, uidx, U, tiers):
    rng = np.random.default_rng([DS_LIST.index(ds.name), ds.seed, uidx, 2026])
    C, y, P = (ds.C, U['y'], U['P'])
    emp = lambda key: np.bincount(y[P[key]], minlength=C) / max(len(P[key]), 1)
    per = []

    def add(factor, rep, pi, base, rot=None, angle=0, target='', tier=''):
        vk, sk = (f'vis_{base}', f'sc_{base}')
        if vk not in P or len(P[vk]) == 0 or len(P[sk]) == 0:
            return
        p = norm_pi(pi, y[P[vk]], y[P[sk]], C)
        if p is None:
            return
        idx = H._stratified_draw(rng, y[P[vk]], p, N_DRAW)
        if len(idx) == 0:
            return
        per.append(dict(pid=len(per), factor=factor, rep=rep, pi=p, base=base, rot=rot, angle=angle, target=target, tier=tier, idx=idx))

    def dir_pi():
        p = np.zeros(C)
        p[U['usable']] = rng.dirichlet(np.ones(len(U['usable'])))
        return p
    for r in range(2):
        add('F0', r, emp('sc_src'), 'src')
    for r in range(2):
        add('F1', r, dir_pi(), 'src')
    for a in ANGLES_F2:
        add('F2', 0, emp('sc_src'), 'src', rot=H.random_rotation(rng, a), angle=a)
    for tn in ds.sm['targets']:
        for r in range(2):
            if f'sc_{tn}' in P and len(P[f'sc_{tn}']):
                add('FR', r, emp(f'sc_{tn}'), tn, target=tn, tier=tiers.get(tn, ''))
    tierA = [tn for tn in ds.sm['targets'] if tiers.get(tn) == 'A' and len(P.get(f'sc_{tn}', []))]
    for r in range(2):
        if tierA and rng.random() < 0.5:
            tn = tierA[rng.integers(len(tierA))]
            add('F5', r, dir_pi(), tn, target=tn, tier='A')
        else:
            a = int(rng.choice(ANGLES_HEAVY))
            add('F5', r, dir_pi(), 'src', rot=H.random_rotation(rng, a), angle=a)
    if ds.name == 'ExtraSensory':
        for nm in ('pocket', 'other'):
            if f'sc_nat{nm}' in P:
                add('NAT', 0, emp(f'sc_nat{nm}'), f'nat{nm}', target=nm)
    return per

def tiers_for(ds):
    f = OUT / ds.name / f'seed{ds.seed}' / 'tiers.json'
    f0 = OUT / ds.name / 'seed0' / 'tiers.json'
    if f.is_file():
        return json.loads(f.read_text(encoding='utf-8'))['tiers']
    if ds.seed != 0 and f0.is_file():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f0.read_text(encoding='utf-8'), encoding='utf-8')
        return json.loads(f0.read_text(encoding='utf-8'))['tiers']
    ck = ds.ckpt('FedAvg', 10)
    ratios = {tn: [] for tn in ds.sm['targets']}
    for u in ds.users:
        U = ds.user(u)
        m = EM.global_module('FedAvg', ck, ds.C, ds.cid[u])
        acc = lambda key: float((EM.proba(m, to_in(U['X'][U['P'][key]])).argmax(1) == U['y'][U['P'][key]]).mean())
        a0 = acc('sc_src')
        for tn in ds.sm['targets']:
            if len(U['P'].get(f'sc_{tn}', [])):
                ratios[tn].append(acc(f'sc_{tn}') / max(a0, 1e-06))
    res = {tn: float(np.mean(v)) for tn, v in ratios.items() if v}
    tiers = {tn: 'A' if r >= TIER_RATIO else 'B' for tn, r in res.items()}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(ratio=res, tiers=tiers, rule=f'ratio >= {TIER_RATIO} assigned to Tier A; deploying global FedAvg model at round R'), ensure_ascii=False, indent=1), encoding='utf-8')
    return tiers

def stage_P(ds, uidx, u, cks, tiers):
    tm = {}
    t_ = time.time()
    U = ds.user(u)
    cid = ds.cid[u]
    X, y, P = (U['X'], U['y'], U['P'])
    per = plan(ds, uidx, U, tiers)
    Xtr, ytr = (to_in(X[P['tr']]), y[P['tr']])
    M = {}
    for a in U1_ALGOS:
        for k in range(5, 11):
            M[f'G|{a}|{k}'] = EM.global_module(a, cks[a, k], ds.C, cid)
    M['G|APFL|10'] = EM.global_module('APFL', cks['APFL', 10], ds.C, cid)
    for a in EM.ALL_ALGOS:
        for k in (8, 9, 10):
            M[f'P|{a}|{k}'] = EM.personal_module(a, cks[a, k], cid, ds.C, Xtr, ytr, ft_seed=1000 * ds.seed + k)
    M = {k: v for k, v in M.items() if v is not None}
    pairs = [('U1', a, f'G|{a}|{k}', f'G|{a}|{k + 1}', f'{k}->{k + 1}') for a in U1_ALGOS for k in range(5, 10)]
    pairs += [('U1p', a, f'P|{a}|{k}', f'P|{a}|{k + 1}', f'{k}->{k + 1}') for a in EM.ALL_ALGOS for k in (8, 9)]
    pairs += [('U2', a, f'G|{a}|10', f'P|{a}|10', 'G10->P10') for a in U2_ALGOS]
    pairs = [p for p in pairs if p[2] in M and p[3] in M]
    for _, _, o, n, _ in pairs:
        for al in ALPHAS:
            mi = EM.interpolate(M[o], M[n], al)
            if mi is not None:
                M[f'I|{o}|{n}|{al}'] = mi
    tm['model_build'] = time.time() - t_
    t_ = time.time()
    Xin = {'enr': X[P['enr']]}
    for p in per:
        for nm in ('vis', 'sc'):
            key = f"{nm}_{p['base']}" + (f"|r{p['pid']}" if p['rot'] is not None else '')
            if key not in Xin:
                W = X[P[f"{nm}_{p['base']}"]]
                Xin[key] = W @ p['rot'].T if p['rot'] is not None else W
        p['vk'] = f"vis_{p['base']}" + (f"|r{p['pid']}" if p['rot'] is not None else '')
        p['sk'] = f"sc_{p['base']}" + (f"|r{p['pid']}" if p['rot'] is not None else '')
    Xin = {k: to_in(v) for k, v in Xin.items()}
    prob, feat = ({}, {})
    for name, m in M.items():
        for key, xi in Xin.items():
            if name.startswith('I|') and key == 'enr':
                continue
            prob[name, key] = EM.proba(m, xi).astype(np.float16)
            if not name.startswith('I|') and (key == 'enr' or key.startswith('vis_')):
                feat[name, key] = EM.feats(m, xi).astype(np.float16)
    hw = {name: EM.head_wb(m) for name, m in M.items() if not name.startswith('I|')}
    tm['inference'] = time.time() - t_
    t_ = time.time()
    phi = M['G|FedAvg|10']
    Penr0 = prob['G|FedAvg|10', 'enr'].astype(np.float32)
    yenr = y[P['enr']]
    Mcur = np.zeros((ds.C, ds.C))
    for j in range(ds.C):
        mj = yenr == j
        if mj.sum():
            Mcur[:, j] = np.bincount(Penr0[mj].argmax(1), minlength=ds.C) / mj.sum()
    rng = np.random.default_rng([DS_LIST.index(ds.name), ds.seed, uidx, 77])
    Fe_all = feat['G|FedAvg|10', 'enr'].astype(np.float32)
    d0 = ((Fe_all[:200, None] - Fe_all[None, :200]) ** 2).sum(-1)
    gamma = 1.0 / max(float(np.median(d0)), 1e-06)
    Xenr_w = X[P['enr']]

    def pi_of(Vfeat_idx_probs):
        pred = Vfeat_idx_probs.argmax(1)
        return H.bbse(Mcur, np.bincount(pred, minlength=ds.C) / len(pred))

    def mmd_many(Fsets, Fe):
        Ft = torch.from_numpy(np.ascontiguousarray(Fsets)).to(EM.DEV)
        Et = torch.from_numpy(Fe).to(EM.DEV)
        kee = torch.exp(-gamma * torch.cdist(Et, Et) ** 2).mean()
        out = []
        for i in range(0, len(Ft), 200):
            F = Ft[i:i + 200]
            kff = torch.exp(-gamma * torch.cdist(F, F) ** 2).mean((1, 2))
            kfe = torch.exp(-gamma * torch.cdist(F, Et.expand(len(F), -1, -1)) ** 2).mean((1, 2))
            out.append(kff + kee - 2 * kfe)
        return torch.cat(out).cpu().numpy()

    def search(Vw_raw, Fe):
        nv = len(Vw_raw)
        F = feats_rot(phi, Vw_raw, GRID).astype(np.float32).reshape(len(GRID), nv, -1)
        mm = mmd_many(F, Fe)
        best = np.argsort(mm)[:5]
        loc = np.array([GRID[i] @ H.random_rotation(rng, rng.uniform(0, 15)) for i in best for _ in range(40)])
        F2 = feats_rot(phi, Vw_raw, loc).astype(np.float32).reshape(len(loc), nv, -1)
        return (np.concatenate([GRID, loc]), np.concatenate([mm, mmd_many(F2, Fe)]))
    taus = []
    p_src = next((p for p in per if p['factor'] == 'F0'), None)
    if p_src is not None:
        Fv = feat['G|FedAvg|10', 'vis_src'].astype(np.float32)
        Pv = prob['G|FedAvg|10', 'vis_src'].astype(np.float32)
        for _ in range(TAU_DRAWS):
            iv = np.unique(H._stratified_draw(rng, y[P['vis_src']], p_src['pi'], N_DRAW))[:ROT_SUB]
            ie = H._stratified_draw(rng, yenr, pi_of(Pv[iv]), ROT_SUB)
            taus.append(float(mmd_many(Fv[iv][None], Fe_all[ie])[0]))
    tau = float(np.quantile(taus, 0.95)) if taus else np.inf
    rot = {}
    for p in per:
        iv = np.unique(p['idx'])[:ROT_SUB]
        pi_hat = pi_of(prob['G|FedAvg|10', p['vk']][iv].astype(np.float32))
        ie = H._stratified_draw(rng, yenr, pi_hat, ROT_SUB)
        Fe = Fe_all[ie]
        Vw_raw = X[P[f"vis_{p['base']}"]][iv] if p['rot'] is None else (X[P[f"vis_{p['base']}"]] @ p['rot'].T)[iv]
        cand, mm = search(Vw_raw, Fe)
        order = np.argsort(mm)
        feas = [int(i) for i in order[:ROT_KEEP] if mm[i] <= mm.min() + tau]
        Ee = Xenr_w[ie]
        ye = yenr[ie]
        ne = len(Ee)
        acc = {}
        if feas:
            xi = to_in(np.concatenate([Ee @ cand[i].T for i in feas]))
            for name in hw:
                pr = EM.proba(M[name], xi).argmax(1)
                for gi, i in enumerate(feas):
                    pg = pr[gi * ne:(gi + 1) * ne]
                    acc[name, i] = np.array([(pg[ye == j] == j).mean() if (ye == j).any() else np.nan for j in range(ds.C)])
        err = np.nan
        if p['rot'] is not None:
            Rb = cand[order[0]]
            err = float(np.degrees(np.arccos(np.clip((np.trace(Rb.T @ p['rot']) - 1) / 2, -1, 1))))
        rot[p['pid']] = dict(feas=feas, minmmd=float(mm.min()), tau=tau, ok=bool(mm.min() <= tau), pi_hat=pi_hat, acc=acc, rot_err=err)
        gv = lambda W: (lambda m: m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-06))(W.mean(1))
        sv = lambda W: W.std(1).sum(1)
        A_, B_ = (Xenr_w, Vw_raw)
        a_s = A_[sv(A_) <= np.quantile(sv(A_), 0.2)]
        b_s = B_[sv(B_) <= np.quantile(sv(B_), 0.2)]
        if len(a_s) >= 5 and len(b_s) >= 5:
            ga, gb = (gv(a_s), gv(b_s))
            obs = mmd(ga, gb)
            allg = np.concatenate([ga, gb])
            null = []
            for _ in range(100):
                pp = rng.permutation(len(allg))
                null.append(mmd(allg[pp[:len(ga)]], allg[pp[len(ga):]]))
            rot[p['pid']]['grav_p'] = float((1 + (np.array(null) >= obs).sum()) / 101)
        else:
            rot[p['pid']]['grav_p'] = np.nan
    tm['rotation_and_gravity'] = time.time() - t_
    ys = {key: y[P[key.split('|')[0]]] for key in Xin}
    ts = {key: U['t'][P[key.split('|')[0]]] for key in Xin}
    return dict(tm=tm, ds=ds.name, seed=ds.seed, user=u, C=ds.C, per=per, pairs=pairs, prob=prob, feat=feat, hw=hw, rot=rot, ys=ys, ts=ts, acc_models={name: float((prob[name, 'enr'].astype(np.float32).argmax(1) == yenr).mean()) for name in hw})

def ent(P):
    return float(-(P * np.log(P + 1e-12)).sum(1).mean())

def atc_val(Pe, ye, Pd):
    acc = (Pe.argmax(1) == ye).mean()
    conf = Pe.max(1)
    t = np.quantile(conf, 1 - acc) if 0 < acc < 1 else 0.0 if acc >= 1 else 1.0
    return float((Pd.max(1) > t).mean())

def d3m(F_ref, P_ref, W, b, F_dep, rng):
    Hd = 1.0 + (P_ref * (1 - P_ref)).T @ F_ref ** 2
    Ws = W[None] + rng.normal(size=(D3M_K,) + W.shape) / np.sqrt(Hd)[None]

    def stat(F):
        base = (F @ W.T + b).argmax(1)
        return float(max((((F @ w.T + b).argmax(1) != base).mean() for w in Ws)))
    n = len(F_dep)
    ref = np.array([stat(F_ref[rng.integers(0, len(F_ref), n)]) for _ in range(D3M_REF)])
    s = stat(F_dep)
    return (s - ref.mean(), bool(s > np.quantile(ref, 0.9)))

def pick_k(rng, idx, k):
    u, cnt = np.unique(idx, return_counts=True)
    k = min(k, len(u))
    return rng.choice(u, k, replace=False, p=cnt / cnt.sum())

def dapper(Pc, Pn, K=8):

    def f(P):
        pb = P.mean(0)
        return (float((pb * np.log(pb + 1e-12)).sum()), float((P * np.log(P + 1e-12)).sum(1).mean()), pb)
    gn, un, pn = f(Pn)
    gc, uc, pc = f(Pc)
    out = dict(dap_gd=gn, dap_iu=un, dap_dgd=gn - gc, dap_diu=un - uc)
    for j in range(K):
        out[f'dap_pd{j}'] = float(pn[j]) if j < len(pn) else np.nan
        out[f'dap_dpd{j}'] = float(pn[j] - pc[j]) if j < len(pn) else np.nan
    return out

def h32(*parts):
    return zlib.crc32('|'.join(map(str, parts)).encode()) % 2 ** 31

def stage_E(pl, tech_only=False):
    C = pl['C']
    prob = lambda n, k: pl['prob'][n, k].astype(np.float32)
    ye = pl['ys']['enr']
    be = blocks(ye, pl['ts']['enr'])
    rows, prows = ([], [])
    for p in pl['per']:
        vk, sk = (p['vk'], p['sk'])
        yv, ysc = (pl['ys'][vk], pl['ys'][sk])
        bsc = blocks(ysc, pl['ts'][sk])
        bv = blocks(yv, pl['ts'][vk])
        idx = p['idx']
        pi = p['pi']
        rng0 = np.random.default_rng([DS_LIST.index(pl['ds']), pl['seed'], h32(pl['user']), p['pid'], 5])
        g = 'G|FedAvg|10'
        Pe_g = prob(g, 'enr')
        Pv_g = prob(g, vk)[idx]
        Mg = np.zeros((C, C))
        for j in range(C):
            mj = ye == j
            if mj.sum():
                Mg[:, j] = np.bincount(Pe_g[mj].argmax(1), minlength=C) / mj.sum()
        prow = dict(ds=pl['ds'], seed=pl['seed'], user=pl['user'], pid=p['pid'], factor=p['factor'], rep=p['rep'], angle=p['angle'], target=p['target'], tier=p['tier'], rot_ok=pl['rot'][p['pid']]['ok'], rot_minmmd=pl['rot'][p['pid']]['minmmd'], rot_tau=pl['rot'][p['pid']]['tau'], rot_nfeas=len(pl['rot'][p['pid']]['feas']), rot_err=pl['rot'][p['pid']]['rot_err'])
        if not tech_only:
            prow['t1_v2_p'] = V.mixture_test_v2(rng0, Pe_g, ye, be, Pe_g.argmax(1), Mg, Pv_g, Pv_g.argmax(1))
            prow['t1_grav_p'] = pl['rot'][p['pid']]['grav_p']
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import cross_val_score
            Fe = pl['feat'][g, 'enr'].astype(np.float32)
            Fv = pl['feat'][g, vk].astype(np.float32)[np.unique(idx)]
            Xd = np.concatenate([Fe, Fv])
            yd = np.r_[np.zeros(len(Fe)), np.ones(len(Fv))]
            prow['t1_dom_auc'] = float(cross_val_score(LogisticRegression(max_iter=500), Xd, yd, cv=5, scoring='roc_auc').mean())
        prows.append(prow)
        rinfo = pl['rot'][p['pid']]
        for ut, algo, o, n, kp in pl['pairs']:
            rng = np.random.default_rng([DS_LIST.index(pl['ds']), pl['seed'], h32(pl['user']), p['pid'], h32(ut, algo, kp)])
            Psc_o, Psc_n = (prob(o, sk), prob(n, sk))
            cc, cn = (Psc_o.argmax(1) == ysc, Psc_n.argmax(1) == ysc)
            dt, tlo, thi = V.truth_with_ci(rng, cc, cn, ysc, bsc, pi, C)
            row = dict(ds=pl['ds'], seed=pl['seed'], user=pl['user'], pid=p['pid'], factor=p['factor'], rep=p['rep'], angle=p['angle'], target=p['target'], tier=p['tier'], update=ut, algo=algo, kpair=kp, delta_true=dt, true_lo=tlo, true_hi=thi, acc_old=float(np.nansum([pi[j] * cc[ysc == j].mean() for j in range(C) if (ysc == j).any()])))
            for al in ALPHAS:
                key = f'I|{o}|{n}|{al}'
                if (key, sk) in pl['prob']:
                    ca = prob(key, sk).argmax(1) == ysc
                    row[f'delta_a{al}'] = float(np.nansum([pi[j] * (ca[ysc == j].mean() - cc[ysc == j].mean()) for j in range(C) if (ysc == j).any()]))
            if tech_only:
                rows.append(row)
                continue
            Pe_o, Pe_n = (prob(o, 'enr'), prob(n, 'enr'))
            Pv_o, Pv_n = (prob(o, vk), prob(n, vk))
            Pd_o, Pd_n = (Pv_o[idx], Pv_n[idx])
            pe_o, pe_n = (Pe_o.argmax(1), Pe_n.argmax(1))
            pd_o = Pd_o.argmax(1)
            Mo = np.zeros((C, C))
            Mn = np.zeros((C, C))
            for j in range(C):
                mj = ye == j
                if mj.sum():
                    Mo[:, j] = np.bincount(pe_o[mj], minlength=C) / mj.sum()
                    Mn[:, j] = np.bincount(pe_n[mj], minlength=C) / mj.sum()
            p2 = V.mixture_test_v2(rng, np.hstack([Pe_o, Pe_n]), ye, be, pe_o, Mo, np.hstack([Pd_o, Pd_n]), pd_o)
            est, lo, pihat = V.risk_lower_bound(rng, pe_o, pe_n, ye, be, pd_o, bv[idx], C)
            conf_d = float(Pd_n.max(1).mean() - Pd_o.max(1).mean())
            ent_d = ent(Pd_n) - ent(Pd_o)
            atc_d = atc_val(Pe_n, ye, Pd_n) - atc_val(Pe_o, ye, Pd_o)
            doc = float((pe_n == ye).mean() - (pe_o == ye).mean() + (Pd_n.max(1).mean() - Pe_n.max(1).mean()) - (Pd_o.max(1).mean() - Pe_o.max(1).mean()))
            bbse_nt = float((H.bbse(Mo, np.bincount(pd_o, minlength=C) / len(pd_o)) * (np.diag(Mn) - np.diag(Mo))).sum())
            row.update(p_v2=p2, bbse_est=est, bbse_lo=lo, conf_diff=conf_d, ent_diff=ent_d, atc_diff=atc_d, doc_est=doc, bbse_nt_est=bbse_nt, ours_v2='abstain' if p2 < ALPHA else 'accept' if lo > -DELTA else 'reject', dec_conf='accept' if conf_d >= 0 else 'reject', dec_ent='accept' if ent_d <= 0 else 'reject', dec_atc='accept' if atc_d > -DELTA else 'reject', dec_bbse='accept' if bbse_nt > -DELTA else 'reject', dec_doc='accept' if doc > -DELTA else 'reject')
            co_v, cn_v = (Pv_o.argmax(1) == yv, Pv_n.argmax(1) == yv)
            yhat = ((Pv_o + Pv_n) / 2).argmax(1)
            uu = np.unique(idx)
            for k in KS:
                pk = pick_k(rng, idx, k)
                dk = cn_v[pk].astype(float) - co_v[pk].astype(float)
                bs = dk[rng.integers(0, len(pk), (200, len(pk)))].mean(1)
                lo_k = float(np.quantile(bs, 0.05))
                row[f'A{k}_est'] = float(dk.mean())
                row[f'A{k}'] = 'accept' if lo_k > -DELTA else 'reject'
                ps_u = (Pv_n[uu].argmax(1) == yhat[uu]).astype(float) - (Pv_o[uu].argmax(1) == yhat[uu]).astype(float)
                rect = dk - ((Pv_n[pk].argmax(1) == yhat[pk]).astype(float) - (Pv_o[pk].argmax(1) == yhat[pk]).astype(float))
                e_pp = ps_u.mean() + rect.mean()
                sd = np.sqrt(ps_u.var() / len(uu) + rect.var() / max(len(pk), 1))
                row[f'PPRM{k}_est'] = float(e_pp)
                row[f'PPRM{k}'] = 'accept' if e_pp - 1.645 * sd > -DELTA else 'reject'
                if k == 32:
                    best_a, best_v = (1.0, dk.mean())
                    for al in ALPHAS:
                        key = f'I|{o}|{n}|{al}'
                        if (key, vk) in pl['prob']:
                            va = ((prob(key, vk).argmax(1) == yv)[pk].astype(float) - co_v[pk].astype(float)).mean()
                            if va > best_v:
                                best_a, best_v = (al, va)
                    if 0.0 > best_v:
                        best_a = 0.0
                    row['T3_A32_alpha'] = best_a
            if o in pl['hw'] and n in pl['hw']:
                Fe_o, Fe_n = (pl['feat'][o, 'enr'].astype(np.float32), pl['feat'][n, 'enr'].astype(np.float32))
                Fv_o, Fv_n = (pl['feat'][o, vk].astype(np.float32)[uu], pl['feat'][n, vk].astype(np.float32)[uu])
                so, fo = d3m(Fe_o, Pe_o, *pl['hw'][o], Fv_o, rng)
                sn, fn = d3m(Fe_n, Pe_n, *pl['hw'][n], Fv_n, rng)
                row.update(d3m_score=sn - so, dec_d3m='reject' if fn else 'accept')
            if rinfo['feas'] and all(((nm, rinfo['feas'][0]) in rinfo['acc'] for nm in (o, n))):
                vals = [float(np.nansum(rinfo['pi_hat'] * np.nan_to_num(rinfo['acc'][n, g] - rinfo['acc'][o, g]))) for g in rinfo['feas']]
                row.update(rot_lo=min(vals), rot_hi=max(vals), rot_ok=rinfo['ok'])
            if p2 >= ALPHA:
                route, lab = ('accept' if est > -DELTA else 'reject', 0)
            elif rinfo['ok'] and 'rot_lo' in row and (row['rot_hi'] < -DELTA or row['rot_lo'] > -DELTA):
                route, lab = ('reject' if row['rot_hi'] < -DELTA else 'accept', 0)
            else:
                route, lab = (row['A32'], 32)
            row.update(dec_route=route, route_labels=lab)
            row.update(dapper(Pd_o, Pd_n))
            rows.append(row)
    return (rows, prows)

def run(ds_name, seed, n_users, workers, tech_only, tag=''):
    t0 = time.time()
    ds = DS(ds_name, seed)
    out = OUT / ds_name / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    tiers = tiers_for(ds)
    algos = sorted(set(EM.ALL_ALGOS))
    cks = {(a, k): ds.ckpt(a, k) for a in algos for k in range(5, 11)}
    users = ds.users[:n_users] if n_users else ds.users
    parts = out / f"_parts{('_tech' if tech_only else '')}{tag}"
    parts.mkdir(exist_ok=True)

    def keep(u, acc):

        def cb(f):
            if f.exception() is None:
                pd.to_pickle(dict(r=f.result()[0], pr=f.result()[1], acc=acc), parts / f'{u}.pkl')
        return cb
    rows, prows, acc_log, futs, accs = ([], [], [], {}, {})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, u in enumerate(users):
            if (parts / f'{u}.pkl').is_file():
                continue
            tu = time.time()
            pl = stage_P(ds, ds.users.index(u), u, cks, tiers)
            accs[u] = dict(user=u, **{k: round(v, 3) for k, v in pl['acc_models'].items()})
            futs[u] = pool.submit(stage_E, pl, tech_only)
            futs[u].add_done_callback(keep(u, accs[u]))
            print(f"{time.strftime('%H:%M:%S')} {ds_name} seed{seed} P segments {i + 1}/{len(users)} {u}: {time.time() - tu:.0f} seconds, {len(pl['per'])} periods x {len(pl['pairs'])} pairs; " + ', '.join((f'{k} {v:.0f}s' for k, v in pl['tm'].items())), flush=True)
            del pl
        for u in users:
            if u in futs:
                (r, pr), a_ = (futs[u].result(), accs[u])
            else:
                d = pd.read_pickle(parts / f'{u}.pkl')
                r, pr, a_ = (d['r'], d['pr'], d['acc'])
            rows += r
            prows += pr
            acc_log.append(a_)
    ev = pd.DataFrame(rows)
    pe = pd.DataFrame(prows)
    ev.to_csv(out / (('events_tech' if tech_only else 'events') + tag + '.csv'), index=False, encoding='utf-8-sig')
    pe.to_csv(out / (('periods_tech' if tech_only else 'periods') + tag + '.csv'), index=False, encoding='utf-8-sig')
    acc = pd.DataFrame(acc_log)
    L = [f"# Technical Summary: {ds_name} seed{seed} ({('debug mode, technical metrics only' if tech_only else 'full evaluation')})\n", f'- Participants {len(users)}; periods {len(pe)}; events {len(ev)}; elapsed {(time.time() - t0) / 60:.1f} min', f'- Tiers: {json.dumps(tiers, ensure_ascii=False)}', f'- Period factor counts: {pe.factor.value_counts().to_dict()}', f"- Update event counts: {ev['update'].value_counts().to_dict()}", f'- Events with NaN ground truth: {int(ev.delta_true.isna().sum())}', f'- Column missingness rates: ' + ('; '.join((f'{c} {ev[c].isna().mean():.0%}' for c in ev.columns if ev[c].isna().any())) or 'none'), f"- Rotation counterfactual: fraction of periods explained by rotation (min MMD <= tau) by factor: {pe.groupby('factor').rot_ok.mean().round(2).to_dict()}", f"- Rotation recovery error (deg, synthetic rotated periods): median {pe.rot_err.median():.1f}, by angle {pe.groupby('angle').rot_err.median().round(1).to_dict()}", '\n## Mean Enrollment Accuracy Across Models\n', acc.drop(columns='user').mean().round(3).to_frame('acc').to_string()]
    (out / (('technical_summary_debug' if tech_only else 'technical_summary') + tag + '.md')).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[:7]), flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='PAMAP2')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--users', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tech-only', action='store_true')
    ap.add_argument('--tag', default='', help='Output filename suffix for debugging')
    a = ap.parse_args()
    for d in a.datasets.split(','):
        for s in a.seeds.split(','):
            run(d, int(s), a.users, a.workers, a.tech_only, a.tag)
