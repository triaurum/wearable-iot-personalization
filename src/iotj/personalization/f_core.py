from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
from pathlib import Path
import numpy as np
import torch
UNI, SPL = (Path(_iotj_path('processed/unified')), Path(_iotj_path('processed/split')))
FCACHE = Path(_iotj_path('derived/main/fcache'))
BS, LOCAL_SEED, DS_IDX = (64, 27, None)
LRS = [0.001, 0.005, 0.02, 0.05]
SNAPS = (1, 3, 10, 30)
ROT = ['x60', 'y60', 'z60']
CLOCK_OFF = None

def ab(pred, y):
    return (100 * float((pred == y).mean()), 100 * float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])))

def train_linear(F, y, W0, b0, offset, seed, lr, snaps):
    torch.set_num_threads(1)
    Ft, yt = (torch.from_numpy(F.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    W, b = (torch.tensor(W0, dtype=torch.float32, requires_grad=True), torch.tensor(b0, dtype=torch.float32, requires_grad=True))
    off = None if offset is None else torch.from_numpy(offset.astype(np.float32))
    opt = torch.optim.SGD([W, b], lr=lr)
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    out = {}
    for ep in range(1, max(snaps) + 1):
        perm = torch.randperm(len(Ft), generator=g)
        for k in range(len(Ft) // BS):
            i = perm[k * BS:(k + 1) * BS]
            z = Ft[i] @ W.T + b
            if off is not None:
                z = z + off[i]
            loss = torch.nn.functional.cross_entropy(z, yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in snaps:
            out[ep] = (W.detach().numpy().copy(), b.detach().numpy().copy())
    return out

def load(base, seed, user):
    return np.load(FCACHE / base / f'fed{seed}' / f'{user}.npz')

def lin(F, W, b):
    return F @ W.T + b

def grid_person(a):
    base, seed, user, lseed, pop = a
    Z = load(base, seed, user)
    Ftr, ytr, Fe, ye = (Z['F_tr'], Z['y_tr'].astype(int), Z['F_enr'], Z['y_enr'].astype(int))
    W0, b0 = (Z['W'], Z['b'])
    tc = np.bincount(ytr, minlength=len(pop)).astype(float)
    adj = np.log((tc + 1) / (tc + 1).sum()) - np.log(pop)
    Str, Se = (lin(Ftr, W0, b0), lin(Fe, W0, b0))
    res = dict(user=user, S=ab(Se.argmax(1), ye), G=ab((Se + adj).argmax(1), ye), head={}, sep={})
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    for lr in LRS:
        for ep, (W, b) in train_linear(Ftr, ytr, W0, b0, None, lseed, lr, SNAPS).items():
            res['head'][f'{ep}|{lr}'] = ab(lin(Fe, W, b).argmax(1), ye)
        for ep, (W, b) in train_linear(Ftr, ytr, z0, zb, Str + adj, lseed, lr, SNAPS).items():
            res['sep'][f'{ep}|{lr}'] = ab((Se + adj + lin(Fe, W, b)).argmax(1), ye)
    return res

def eval_person(a):
    base, seed, user, lseed, pop, head_cfg, sep_cfg = a
    Z = load(base, seed, user)
    Ftr, ytr = (Z['F_tr'], Z['y_tr'].astype(int))
    W0, b0 = (Z['W'], Z['b'])
    tc = np.bincount(ytr, minlength=len(pop)).astype(float)
    adj = np.log((tc + 1) / (tc + 1).sum()) - np.log(pop)
    Str = lin(Ftr, W0, b0)
    e0, l0 = head_cfg
    Wh, bh = train_linear(Ftr, ytr, W0, b0, None, lseed, l0, (e0,))[e0]
    Wr, br = train_linear(Ftr, ytr, W0, b0, None, lseed, 0.02, (10,))[10]
    e1, l1 = sep_cfg
    Wp, bp = train_linear(Ftr, ytr, np.zeros_like(W0), np.zeros_like(b0), Str + adj, lseed, l1, (e1,))[e1]
    y, t = (Z['y_sc'].astype(int), Z['t_sc'])
    names = ['S', 'G', 'head_sel', 'head_ref', 'sep', 'sep_prime']

    def preds(k):
        F = Z[f'F_sc_{k}']
        S = lin(F, W0, b0)
        h = lin(F, Wp, bp)
        return dict(S=S.argmax(1), G=(S + adj).argmax(1), head_sel=lin(F, Wh, bh).argmax(1), head_ref=lin(F, Wr, br).argmax(1), sep=(S + adj + h).argmax(1), sep_prime=(S + h).argmax(1))
    po = preds('identity')
    row = {'orig': {n: ab(po[n], y) for n in names}}
    rr = [preds(k) for k in ROT]
    row['rot60'] = {n: tuple(np.mean([ab(r[n], y) for r in rr], 0).tolist()) for n in names}
    st = np.load(SPL / 'CAPTURE-24' / f'{user}.npz')['stream']
    t0 = np.load(UNI / 'CAPTURE-24' / f'{user}.npz')['t'][st == 0].min()
    unit = np.floor((t - t0) / 14400).astype(int)
    rows = []
    for kk in np.unique(unit):
        s = unit == kk
        if s.sum() < 60:
            continue
        d = float((np.bincount(y[s], minlength=len(pop)) / s.sum() * adj).sum())
        a_g, a_p = (ab(po['G'][s], y[s]), ab(po['sep'][s], y[s]))
        rows.append([d, a_p[0] - a_g[0], a_p[1] - a_g[1]])
    Ftr_mean = (lin(Ftr, Wp, bp) - lin(Ftr, Wp, bp).mean(1, keepdims=True)).mean(0)
    cadj = adj - adj.mean()
    beta_res = float((Ftr_mean * cadj).sum() / max((cadj * cadj).sum(), 1e-09))
    saved = np.load(SEL_DIR(base, seed) / f'{user}.npz')['head__sc_src__identity'].argmax(1)
    return dict(user=user, row=row, rows=rows, beta_res=beta_res, repro=float((po['head_ref'] != saved).mean()))

def SEL_DIR(base, seed):
    if base == 'v4':
        return Path(_iotj_path('derived/main_v4/sel/infer_v4')) / f'fed{seed}' / 'CAPTURE-24'
    return Path(_iotj_path('derived/sel/infer')) / base / f'fed{seed}' / 'CAPTURE-24'

def hour_own(a):
    user, K, off = a
    z = np.load(UNI / 'CAPTURE-24' / f'{user}.npz')
    sp = np.load(SPL / 'CAPTURE-24' / f'{user}.npz')
    tr = np.where((sp['stream'] == 0) & (sp['part'] == 0))[0]
    h = ((z['t'][tr] + off) % 86400 // 3600).astype(int)
    c = np.zeros((24, K))
    np.add.at(c, (h, sp['yk'][tr].astype(int)), 1)
    return c

def split_half(F, y, t, t0):
    u = np.floor((t - t0) / 14400).astype(int)
    return (u <= 2, u >= 3)

def even_take(n_have, n):
    return np.linspace(0, n_have - 1, n).round().astype(int)

def time_person(a):
    base, seed, user, lseed, pop, tot, own, off = a
    Z = load(base, seed, user)
    Ftr, ytr, ttr = (Z['F_tr'], Z['y_tr'].astype(int), Z['t_tr'])
    W0, b0 = (Z['W'], Z['b'])
    st = np.load(SPL / 'CAPTURE-24' / f'{user}.npz')['stream']
    t0 = np.load(UNI / 'CAPTURE-24' / f'{user}.npz')['t'][st == 0].min()
    e_tr, l_tr = split_half(Ftr, ytr, ttr, t0)
    Fs, ys, ts = (Z['F_sc_identity'], Z['y_sc'].astype(int), Z['t_sc'])
    e_sc, l_sc = split_half(Fs, ys, ts, t0)
    out = dict(user=user)
    hr = ((ts + off) % 86400 // 3600).astype(int)
    Ss = lin(Fs, W0, b0)
    loo = tot - own
    pipoph = (loo + 1) / (loo + 1).sum(1, keepdims=True)
    lpop = np.log(pop)
    for name, near_tr, far_tr, test in (('late', l_tr, e_tr, l_sc), ('early', e_tr, l_tr, e_sc)):
        n = min(int(near_tr.sum()), int(far_tr.sum()))
        if n < 200 or int(test.sum()) < 100:
            continue
        rec = dict(n_train=n, n_test=int(test.sum()))
        y = ys[test]
        Sx = Ss[test]
        rec['S'] = ab(Sx.argmax(1), y)
        rec['Gpop_h'] = ab((Sx + np.log(pipoph[hr[test]]) - lpop).argmax(1), y)
        for arm, mask in (('near', near_tr), ('far', far_tr)):
            idx = np.where(mask)[0]
            idx = idx[np.argsort(ttr[idx], kind='stable')][even_take(len(idx), n)]
            tc = np.bincount(ytr[idx], minlength=len(pop)).astype(float)
            adj = np.log((tc + 1) / (tc + 1).sum()) - lpop
            W, b = train_linear(Ftr[idx], ytr[idx], W0, b0, None, lseed, 0.02, (10,))[10]
            rec[f'P_{arm}'] = ab(lin(Fs[test], W, b).argmax(1), y)
            rec[f'G_{arm}'] = ab((Sx + adj).argmax(1), y)
        out[name] = rec
    return out
