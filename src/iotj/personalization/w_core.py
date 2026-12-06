from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np
import f_core as F
CLOCK_OFF = 0
ROT = F.ROT

def hours(t):
    return ((t + CLOCK_OFF) % 86400 // 3600).astype(int)

def habit_table(tot, own, pop):
    loo = tot - own
    return np.log((loo + 1) / (loo + 1).sum(1, keepdims=True)) - np.log(pop)

def _t0(user):
    st = np.load(F.SPL / 'CAPTURE-24' / f'{user}.npz')['stream']
    return np.load(F.UNI / 'CAPTURE-24' / f'{user}.npz')['t'][st == 0].min()

def _arm_idx(mask, ttr, n):
    idx = np.where(mask)[0]
    return idx[np.argsort(ttr[idx], kind='stable')][F.even_take(len(idx), n)]

def _dirs(Z, user):
    t0 = _t0(user)
    e_tr, l_tr = F.split_half(Z['F_tr'], Z['y_tr'], Z['t_tr'], t0)
    e_sc, l_sc = F.split_half(Z['F_sc_identity'], Z['y_sc'], Z['t_sc'], t0)
    return (('late', l_tr, e_tr, l_sc), ('early', e_tr, l_tr, e_sc))

def w_person(a):
    base, seed, user, lseed, pop, cfg = a
    Z = F.load(base, seed, user)
    Ftr, ytr, ttr = (Z['F_tr'], Z['y_tr'].astype(int), Z['t_tr'])
    W0, b0 = (Z['W'], Z['b'])
    Fs, ys = (Z['F_sc_identity'], Z['y_sc'].astype(int))
    Ss = F.lin(Fs, W0, b0)
    lpop = np.log(pop)
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    out = dict(user=user)
    for name, near_tr, far_tr, test in _dirs(Z, user):
        n = min(int(near_tr.sum()), int(far_tr.sum()))
        if n < 200 or int(test.sum()) < 100:
            continue
        y, Sx = (ys[test], Ss[test])
        rec = dict(n_train=n, n_test=int(test.sum()), S=F.ab(Sx.argmax(1), y))
        for arm, mask in (('near', near_tr), ('far', far_tr)):
            idx = _arm_idx(mask, ttr, n)
            tc = np.bincount(ytr[idx], minlength=len(pop)).astype(float)
            adj = np.log((tc + 1) / (tc + 1).sum()) - lpop
            off = F.lin(Ftr[idx], W0, b0) + adj
            rec[f'G_{arm}'] = F.ab((Sx + adj).argmax(1), y)
            for tag, (e, lr) in (('sel', cfg), ('ref', (10, 0.02))):
                Wp, bp = F.train_linear(Ftr[idx], ytr[idx], z0, zb, off, lseed, lr, (e,))[e]
                h = F.lin(Fs[test], Wp, bp)
                rec[f'sep_{tag}_{arm}'] = F.ab((Sx + adj + h).argmax(1), y)
                rec[f'pri_{tag}_{arm}'] = F.ab((Sx + h).argmax(1), y)
        out[name] = rec
    return out

def fac_grid(a):
    base, seed, user, lseed, pop, tot, own = a
    Z = F.load(base, seed, user)
    Ftr, ytr, Fe, ye = (Z['F_tr'], Z['y_tr'].astype(int), Z['F_enr'], Z['y_enr'].astype(int))
    W0, b0 = (Z['W'], Z['b'])
    Sel = np.load(F.SEL_DIR(base, seed) / f'{user}.npz')
    if not np.array_equal(Sel['y__enr'].astype(int), ye):
        raise RuntimeError(f'{user}: enrollment windows differ from archived output')
    A = habit_table(tot, own, pop)
    a_tr, a_en = (A[hours(Z['t_tr'])], A[hours(Sel['t__enr'])])
    Se = F.lin(Fe, W0, b0)
    res = dict(user=user, Gh=F.ab((Se + a_en).argmax(1), ye), fac={})
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    off = F.lin(Ftr, W0, b0) + a_tr
    for lr in F.LRS:
        for ep, (W, b) in F.train_linear(Ftr, ytr, z0, zb, off, lseed, lr, F.SNAPS).items():
            res['fac'][f'{ep}|{lr}'] = F.ab((Se + a_en + F.lin(Fe, W, b)).argmax(1), ye)
    return res

def _night_mask(t, t0):
    blk = np.floor((t - t0) / 14400).astype(int)
    hr = (t % 86400 // 3600).astype(int)
    m = np.zeros(len(t), bool)
    for k in np.unique(blk):
        s = blk == k
        m[s] = (hr[s] < 6).mean() > 0.5
    return m

def fac_eval(a):
    base, seed, user, lseed, pop, tot, own, cfg, head_cfg = a
    Z = F.load(base, seed, user)
    Ftr, ytr, ttr = (Z['F_tr'], Z['y_tr'].astype(int), Z['t_tr'])
    W0, b0 = (Z['W'], Z['b'])
    y, ts = (Z['y_sc'].astype(int), Z['t_sc'])
    tc = np.bincount(ytr, minlength=len(pop)).astype(float)
    adj_u = np.log((tc + 1) / (tc + 1).sum()) - np.log(pop)
    A = habit_table(tot, own, pop)
    a_tr, a_sc = (A[hours(ttr)], A[hours(ts)])
    z0, zb = (np.zeros_like(W0), np.zeros_like(b0))
    Str = F.lin(Ftr, W0, b0)
    e, lr = cfg
    Wf, bf = F.train_linear(Ftr, ytr, z0, zb, Str + a_tr, lseed, lr, (e,))[e]
    Wu, bu = F.train_linear(Ftr, ytr, z0, zb, Str + a_tr + adj_u, lseed, lr, (e,))[e]
    eh, lh = head_cfg
    Wh, bh = F.train_linear(Ftr, ytr, W0, b0, None, lseed, lh, (eh,))[eh]

    def preds(k):
        Fk = Z[f'F_sc_{k}']
        S = F.lin(Fk, W0, b0)
        return dict(S=S.argmax(1), G=(S + adj_u).argmax(1), Gh=(S + a_sc).argmax(1), Guh=(S + a_sc + adj_u).argmax(1), head=F.lin(Fk, Wh, bh).argmax(1), fac=(S + a_sc + F.lin(Fk, Wf, bf)).argmax(1), fac_u=(S + a_sc + adj_u + F.lin(Fk, Wu, bu)).argmax(1))
    names = ['S', 'G', 'Gh', 'Guh', 'head', 'fac', 'fac_u']
    po = preds('identity')
    out = dict(user=user, orig={n: F.ab(po[n], y) for n in names})
    rr = [preds(k) for k in ROT]
    out['rot60'] = {n: tuple(np.mean([F.ab(r[n], y) for r in rr], 0).tolist()) for n in names}
    night = _night_mask(ts, _t0(user))
    for nm, m in (('night', night), ('day', ~night)):
        out[nm] = {n: F.ab(po[n][m], y[m]) for n in names} if m.sum() >= 30 else None
    Ss = F.lin(Z['F_sc_identity'], W0, b0)
    Fs = Z['F_sc_identity']
    for name, near_tr, far_tr, test in _dirs(Z, user):
        n = min(int(near_tr.sum()), int(far_tr.sum()))
        if n < 200 or int(test.sum()) < 100:
            continue
        yt, Sx, at = (y[test], Ss[test], a_sc[test])
        rec = dict(S=F.ab(Sx.argmax(1), yt), Gh=F.ab((Sx + at).argmax(1), yt))
        for arm, mask in (('near', near_tr), ('far', far_tr)):
            idx = _arm_idx(mask, ttr, n)
            Wp, bp = F.train_linear(Ftr[idx], ytr[idx], z0, zb, Str[idx] + a_tr[idx], lseed, lr, (e,))[e]
            rec[f'fac_{arm}'] = F.ab((Sx + at + F.lin(Fs[test], Wp, bp)).argmax(1), yt)
            Wq, bq = F.train_linear(Ftr[idx], ytr[idx], W0, b0, None, lseed, 0.02, (10,))[10]
            rec[f'head_{arm}'] = F.ab(F.lin(Fs[test], Wq, bq).argmax(1), yt)
        out[name] = rec
    return out
