from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import numpy as np
from scipy.optimize import nnls

def window_features(W):
    feats = []
    for c in range(W.shape[2]):
        x = W[:, :, c]
        feats += [x.mean(1), x.std(1), x.min(1), x.max(1), np.percentile(x, 25, axis=1), np.percentile(x, 75, axis=1), np.abs(np.diff(x, axis=1)).mean(1)]
    acc_m = np.linalg.norm(W[:, :, 0:3], axis=2)
    gyr_m = np.linalg.norm(W[:, :, 3:6], axis=2)
    feats += [acc_m.mean(1), acc_m.std(1), gyr_m.mean(1), gyr_m.std(1)]
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        xa, xb = (W[:, :, a], W[:, :, b])
        xa = xa - xa.mean(1, keepdims=True)
        xb = xb - xb.mean(1, keepdims=True)
        den = np.sqrt((xa ** 2).sum(1) * (xb ** 2).sum(1)) + 1e-08
        feats.append((xa * xb).sum(1) / den)
    return np.stack(feats, 1).astype(np.float32)

def random_rotation(rng, angle_deg):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    t = np.deg2rad(angle_deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

def rotate_windows(W, R):
    out = W.copy()
    out[:, :, 0:3] = W[:, :, 0:3] @ R.T
    out[:, :, 3:6] = W[:, :, 3:6] @ R.T
    return out

class MLP:

    def __init__(self, d, h, C, rng, mu=None, sd=None):
        self.W1 = (rng.normal(size=(d, h)) * np.sqrt(2 / d)).astype(np.float32)
        self.b1 = np.zeros(h, np.float32)
        self.W2 = (rng.normal(size=(h, C)) * np.sqrt(1 / h)).astype(np.float32)
        self.b2 = np.zeros(C, np.float32)
        self.mu = np.zeros(d, np.float32) if mu is None else mu.astype(np.float32)
        self.sd = np.ones(d, np.float32) if sd is None else sd.astype(np.float32)

    def copy(self):
        m = MLP.__new__(MLP)
        for k in ['W1', 'b1', 'W2', 'b2', 'mu', 'sd']:
            setattr(m, k, getattr(self, k).copy())
        return m

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def set_params(self, ps):
        self.W1, self.b1, self.W2, self.b2 = [p.copy() for p in ps]

    def _forward(self, F):
        Z = (F - self.mu) / self.sd
        H = np.maximum(Z @ self.W1 + self.b1, 0)
        L = H @ self.W2 + self.b2
        L = L - L.max(1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(1, keepdims=True)
        return (Z, H, P)

    def predict_proba(self, F):
        return self._forward(F)[2]

    def predict(self, F):
        return self.predict_proba(F).argmax(1)

    def sgd(self, F, y, epochs, lr, rng, batch=64, wd=0.0001, head_only=False):
        n = len(y)
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                Z, H, P = self._forward(F[b])
                G = P.copy()
                G[np.arange(len(b)), y[b]] -= 1
                G /= len(b)
                gW2 = H.T @ G + wd * self.W2
                gb2 = G.sum(0)
                if not head_only:
                    GH = G @ self.W2.T * (H > 0)
                    gW1 = Z.T @ GH + wd * self.W1
                    gb1 = GH.sum(0)
                    self.W1 -= lr * gW1
                    self.b1 -= lr * gb1
                self.W2 -= lr * gW2
                self.b2 -= lr * gb2

def fedavg_train(clients, d, C, rounds, rng, h=64, lr=0.05, local_epochs=1, snapshots=()):
    n_tot = sum((len(y) for _, y in clients))
    mu = sum((F.sum(0) for F, _ in clients)) / n_tot
    var = sum((((F - mu) ** 2).sum(0) for F, _ in clients)) / n_tot
    g = MLP(d, h, C, rng, mu, np.sqrt(var) + 1e-06)
    snaps = {}
    for r in range(1, rounds + 1):
        new = [np.zeros_like(p) for p in g.params()]
        for F, y in clients:
            m = g.copy()
            m.sgd(F, y, local_epochs, lr, rng)
            w = len(y) / n_tot
            for i, p in enumerate(m.params()):
                new[i] += w * p
        g.set_params(new)
        if r in snapshots:
            snaps[r] = g.copy()
    return (g, snaps)

def confusion(model, F, y, C):
    pred = model.predict(F)
    M = np.zeros((C, C))
    for j in range(C):
        mj = y == j
        if mj.sum() > 0:
            M[:, j] = np.bincount(pred[mj], minlength=C) / mj.sum()
    return M

def bbse(M, q):
    C = len(q)
    A = np.vstack([M, 10.0 * np.ones((1, C))])
    b = np.concatenate([q, [10.0]])
    pi, _ = nnls(A, b)
    s = pi.sum()
    return pi / s if s > 0 else np.ones(C) / C

def pred_dist(model, F, C):
    return np.bincount(model.predict(F), minlength=C) / len(F)

def _mmd2(X, Y, gamma):

    def k(A, B):
        d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
        return np.exp(-gamma * np.maximum(d, 0))
    return k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean()

def _stratified_draw(rng, y, pi, n):
    counts = rng.multinomial(n, pi)
    out = []
    for j, c in enumerate(counts):
        pool = np.where(y == j)[0]
        if c > 0 and len(pool) > 0:
            out.append(rng.choice(pool, c, replace=True))
    return np.concatenate(out) if out else np.array([], int)

def mixture_test(rng, Z_enr, y_enr, Z_dep, pi, n_null=200):
    n = len(Z_dep)
    allZ = np.vstack([Z_enr, Z_dep])
    med = np.median(((allZ[:, None] - allZ[None]) ** 2).sum(-1))
    gamma = 1.0 / (med + 1e-08)
    obs = _mmd2(Z_dep, Z_enr[_stratified_draw(rng, y_enr, pi, n)], gamma)
    d_enr = (Z_enr ** 2).sum(1)[:, None] + (Z_enr ** 2).sum(1)[None] - 2 * Z_enr @ Z_enr.T
    K_enr = np.exp(-gamma * np.maximum(d_enr, 0))
    half1 = np.zeros(len(y_enr), bool)
    for j in np.unique(y_enr):
        idx = np.where(y_enr == j)[0]
        rng.shuffle(idx)
        half1[idx[:len(idx) // 2]] = True
    i1, i2 = (np.where(half1)[0], np.where(~half1)[0])
    null = np.empty(n_null)
    for b in range(n_null):
        a = i1[_stratified_draw(rng, y_enr[i1], pi, n)]
        c = i2[_stratified_draw(rng, y_enr[i2], pi, n)]
        null[b] = K_enr[np.ix_(a, a)].mean() + K_enr[np.ix_(c, c)].mean() - 2 * K_enr[np.ix_(a, c)].mean()
    return (1 + (null >= obs).sum()) / (1 + n_null)

def ours_decide(rng, m_cur, m_new, F_enr, y_enr, F_dep, C, delta=0.02, alpha=0.05, B=200):
    n = len(F_dep)
    perm = rng.permutation(n)
    A, Bh = (perm[:n // 2], perm[n // 2:])
    M_cur = confusion(m_cur, F_enr, y_enr, C)
    M_new = confusion(m_new, F_enr, y_enr, C)
    pi_all = bbse(M_cur, pred_dist(m_cur, F_dep, C))
    pi_A = bbse(M_cur, pred_dist(m_cur, F_dep[A], C))
    Z_enr = np.hstack([m_cur.predict_proba(F_enr), m_new.predict_proba(F_enr)])
    Z_dep = np.hstack([m_cur.predict_proba(F_dep[Bh]), m_new.predict_proba(F_dep[Bh])])
    p_mmd = mixture_test(rng, Z_enr, y_enr, Z_dep, pi_A)
    pc_enr, pn_enr = (m_cur.predict(F_enr), m_new.predict(F_enr))
    pc_dep = m_cur.predict(F_dep)
    deltas = np.empty(B)
    cls_idx = [np.where(y_enr == j)[0] for j in range(C)]
    for b in range(B):
        e = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in cls_idx if len(ix)])
        ye = y_enr[e]
        Mc = np.zeros((C, C))
        rc = np.zeros(C)
        rn = np.zeros(C)
        for j in range(C):
            mj = ye == j
            if mj.sum():
                Mc[:, j] = np.bincount(pc_enr[e][mj], minlength=C) / mj.sum()
                rc[j] = (pc_enr[e][mj] == j).mean()
                rn[j] = (pn_enr[e][mj] == j).mean()
        d = rng.choice(n, n, replace=True)
        pib = bbse(Mc, np.bincount(pc_dep[d], minlength=C) / n)
        deltas[b] = (pib * (rn - rc)).sum()
    est = (pi_all * (np.diag(M_new) - np.diag(M_cur))).sum()
    lo = np.quantile(deltas, 0.05)
    if p_mmd < alpha:
        dec = 'abstain'
    elif lo > -delta:
        dec = 'accept'
    else:
        dec = 'reject'
    return dict(decision=dec, est=est, lo=lo, p=p_mmd, pi_hat=pi_all)

def baseline_decisions(m_cur, m_new, F_enr, y_enr, F_dep, C, delta=0.02):
    Pc, Pn = (m_cur.predict_proba(F_dep), m_new.predict_proba(F_dep))
    out = {}
    out['always_accept'] = 'accept'
    out['confidence'] = 'accept' if Pn.max(1).mean() >= Pc.max(1).mean() else 'reject'
    ent = lambda P: -(P * np.log(P + 1e-12)).sum(1).mean()
    out['entropy'] = 'accept' if ent(Pn) <= ent(Pc) else 'reject'

    def atc(m, P_dep):
        Pe = m.predict_proba(F_enr)
        acc = (Pe.argmax(1) == y_enr).mean()
        conf = Pe.max(1)
        t = np.quantile(conf, 1 - acc) if 0 < acc < 1 else 0.0 if acc >= 1 else 1.0
        return (P_dep.max(1) > t).mean()
    out['atc'] = 'accept' if atc(m_new, Pn) - atc(m_cur, Pc) > -delta else 'reject'
    M_cur = confusion(m_cur, F_enr, y_enr, C)
    M_new = confusion(m_new, F_enr, y_enr, C)
    pi = bbse(M_cur, pred_dist(m_cur, F_dep, C))
    est = (pi * (np.diag(M_new) - np.diag(M_cur))).sum()
    out['bbse_no_test'] = 'accept' if est > -delta else 'reject'
    return out
