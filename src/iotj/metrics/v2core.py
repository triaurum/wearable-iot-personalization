from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import numpy as np
import hcore as H

def class_blocks(y, blk):
    out = {}
    for j in np.unique(y):
        mj = np.where(y == j)[0]
        out[int(j)] = [mj[blk[mj] == b] for b in np.unique(blk[mj])]
    return out

def split_blocks_by_class(rng, y, blk, frac):
    first = np.zeros(len(y), bool)
    for j in np.unique(y):
        bj = np.unique(blk[y == j])
        rng.shuffle(bj)
        if len(bj) >= 2:
            k = min(max(int(round(len(bj) * frac)), 1), len(bj) - 1)
        else:
            k = len(bj)
        first[np.isin(blk, bj[:k]) & (y == j)] = True
    return first

def _gamma(Z1, Z2):
    allZ = np.vstack([Z1, Z2])
    med = np.median(((allZ[:, None] - allZ[None]) ** 2).sum(-1))
    return 1.0 / (med + 1e-08)

def _kernel(A, B, gamma):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0))

def mixture_test_v2(rng, Z_enr, y_enr, blk_enr, pred_enr, M_cur, Z_dep, pred_dep, n_null=200):
    C = M_cur.shape[0]
    n = len(Z_dep)
    perm = rng.permutation(n)
    A, B = (perm[:n // 2], perm[n // 2:])
    pi_A = H.bbse(M_cur, np.bincount(pred_dep[A], minlength=C) / len(A))
    h1 = split_blocks_by_class(rng, y_enr, blk_enr, 0.5)
    i1, i2 = (np.where(h1)[0], np.where(~h1)[0])
    gamma = _gamma(Z_enr, Z_dep)
    ref = i1[H._stratified_draw(rng, y_enr[i1], pi_A, len(B))]
    obs = H._mmd2(Z_dep[B], Z_enr[ref], gamma)
    K = _kernel(Z_enr, Z_enr, gamma)
    null = np.empty(n_null)
    for b in range(n_null):
        ps = i2[H._stratified_draw(rng, y_enr[i2], pi_A, n)]
        pp = rng.permutation(len(ps))
        A2, B2 = (ps[pp[:len(ps) // 2]], ps[pp[len(ps) // 2:]])
        pi2 = H.bbse(M_cur, np.bincount(pred_enr[A2], minlength=C) / max(len(A2), 1))
        r2 = i1[H._stratified_draw(rng, y_enr[i1], pi2, len(B2))]
        null[b] = K[np.ix_(B2, B2)].mean() + K[np.ix_(r2, r2)].mean() - 2 * K[np.ix_(B2, r2)].mean()
    return (1 + (null >= obs).sum()) / (1 + n_null)

def mixture_test_v1(rng, Z_enr, y_enr, pred_enr, M_cur, Z_dep, pred_dep, n_null=200):
    C = M_cur.shape[0]
    n = len(Z_dep)
    perm = rng.permutation(n)
    A, B = (perm[:n // 2], perm[n // 2:])
    pi_A = H.bbse(M_cur, np.bincount(pred_dep[A], minlength=C) / len(A))
    return H.mixture_test(rng, Z_enr, y_enr, Z_dep[B], pi_A, n_null)

def per_class_acc(pred, y, C):
    acc = np.full(C, np.nan)
    cnt = np.zeros(C)
    for j in range(C):
        m = y == j
        cnt[j] = m.sum()
        if cnt[j]:
            acc[j] = (pred[m] == j).mean()
    return (acc, cnt)

def risk_lower_bound(rng, pc_enr, pn_enr, y_enr, blk_enr, pc_dep, blk_dep, C, B=150, q=0.05):
    M = np.zeros((C, C))
    for j in range(C):
        m = y_enr == j
        if m.sum():
            M[:, j] = np.bincount(pc_enr[m], minlength=C) / m.sum()
    rc, _ = per_class_acc(pc_enr, y_enr, C)
    rn, _ = per_class_acc(pn_enr, y_enr, C)
    pi = H.bbse(M, np.bincount(pc_dep, minlength=C) / len(pc_dep))
    est = float(np.nansum(pi * (rn - rc)))
    cb = class_blocks(y_enr, blk_enr)
    dep_blocks = [np.where(blk_dep == b)[0] for b in np.unique(blk_dep)]
    deltas = np.empty(B)
    for b in range(B):
        e = np.concatenate([np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))]) for bl in cb.values()])
        ye = y_enr[e]
        pce = pc_enr[e]
        pne = pn_enr[e]
        Mb = np.zeros((C, C))
        rcb = np.zeros(C)
        rnb = np.zeros(C)
        for j in range(C):
            mj = ye == j
            if mj.sum():
                Mb[:, j] = np.bincount(pce[mj], minlength=C) / mj.sum()
                rcb[j] = (pce[mj] == j).mean()
                rnb[j] = (pne[mj] == j).mean()
        d = np.concatenate([dep_blocks[i] for i in rng.integers(0, len(dep_blocks), len(dep_blocks))])
        pib = H.bbse(Mb, np.bincount(pc_dep[d], minlength=C) / len(d))
        deltas[b] = (pib * (rnb - rcb)).sum()
    return (est, float(np.quantile(deltas, q)), pi)

def truth_with_ci(rng, cc, cn, y_sc, blk_sc, pi, C, B=200):
    cb = class_blocks(y_sc, blk_sc)
    diff = cn.astype(float) - cc.astype(float)
    point = 0.0
    for j in range(C):
        if j in cb:
            point += pi[j] * diff[y_sc == j].mean()
    boots = np.zeros(B)
    for j, bl in cb.items():
        sums = np.array([diff[ix].sum() for ix in bl])
        lens = np.array([len(ix) for ix in bl])
        pick = rng.integers(0, len(bl), (B, len(bl)))
        boots += pi[j] * sums[pick].sum(1) / lens[pick].sum(1)
    lo, hi = np.quantile(boots, [0.05, 0.95])
    return (float(point), float(lo), float(hi))

def few_labels(rng, correct_c, correct_n, idx_draw, k, delta, B=200, q=0.05):
    u, cnt = np.unique(idx_draw, return_counts=True)
    k = min(k, len(u))
    pick = rng.choice(u, k, replace=False, p=cnt / cnt.sum())
    diff = correct_n[pick].astype(float) - correct_c[pick].astype(float)
    bs = diff[rng.integers(0, k, (B, k))].mean(1)
    lo = float(np.quantile(bs, q))
    return (float(diff.mean()), lo, 'accept' if lo > -delta else 'reject')

def population_reference(mc, mn, pop_ctx, pop_wrist, own_wrist, own_ctx, pc_dep, C):

    def stats(F, y):
        pcm, pnm = (mc.predict(F), mn.predict(F))
        ac, cnt = per_class_acc(pcm, y, C)
        an, _ = per_class_acc(pnm, y, C)
        corr_c = np.array([(pcm[y == j] == j).sum() for j in range(C)])
        corr_n = np.array([(pnm[y == j] == j).sum() for j in range(C)])
        M = np.zeros((C, C))
        for j in range(C):
            if cnt[j]:
                M[:, j] = np.bincount(pcm[y == j], minlength=C)
        return (an - ac, corr_c, corr_n, cnt, M)
    q = np.bincount(pc_dep, minlength=C) / len(pc_dep)
    per = [stats(F, y) for F, y in pop_ctx]
    d_k = np.array([p[0] for p in per])
    cnt = sum((p[3] for p in per))
    dbar = (sum((p[2] for p in per)) - sum((p[1] for p in per))) / np.maximum(cnt, 1)
    Mpop = sum((p[4] for p in per)) / np.maximum(cnt, 1)[None]
    pi_pop = H.bbse(Mpop, q)
    est_pop = float((pi_pop * dbar).sum())
    lo_b = float((pi_pop * np.nanmin(d_k, 0)).sum())
    hi_b = float((pi_pop * np.nanmax(d_k, 0)).sum())
    perw = [stats(F, y) for F, y in pop_wrist]
    cntw = sum((p[3] for p in perw))
    dbar_w = (sum((p[2] for p in perw)) - sum((p[1] for p in perw))) / np.maximum(cntw, 1)
    d_own_w = stats(*own_wrist)[0]
    est_did = float((pi_pop * (d_own_w + dbar - dbar_w)).sum())
    d_oc, _, _, cnt_oc, M_oc = stats(*own_ctx)
    pi_oc = H.bbse(M_oc / np.maximum(cnt_oc, 1)[None], q)
    est_own_ctx = float(np.nansum(pi_oc * d_oc))
    return dict(c_pop_est=est_pop, c_pop_lo=lo_b, c_pop_hi=hi_b, c_did_est=est_did, own_ctx_est=est_own_ctx)
