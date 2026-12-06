from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import json
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/candidates'
EXP = _REPO / 'src/iotj'
RES = _REPO / 'results/candidates/results'
FC = Path(_iotj_path('derived/final/fc'))
OLD = Path(_iotj_path('derived/main/fcache'))
PA = {'central': Path(_iotj_path('derived/main/p/fcache')), 'federated': Path(_iotj_path('derived/main/pf/fcache'))}
C24_ENR = Path(_iotj_path('derived/infer/fedavg/fed0/CAPTURE-24'))
SPL = Path(_iotj_path('processed/split'))
UNI = Path(_iotj_path('processed/unified'))
PDS = _DATA / 'clients/TB_C24v2'
SCRIPTED = ['WISDM', 'HHAR', 'PAMAP2', 'RealWorld', 'REALDISP']
SEEDS = [0, 1, 2]
ROT = ['x60', 'y60', 'z60']
BS = 64
LRS = (0.001, 0.005, 0.02, 0.05)
SNAPS = (1, 3, 10, 30)
ALPHAS = (1, 10, 100, 1000)
LOCAL_SEED = 27
NBOOT = 2000
STEP = {'CAPTURE-24': 10.0, 'ExtraSensory': 60.0}
ES_T1, ES_T2 = (1446368400, 1457863200)
CUT_GAP = 3600
GAP = 1800.0
CELLS_CLOCK = ['S', 'G', 'Gh', 'Sh', 'Sah', 'Pf', 'P', 'Pa', 'Ps']
CELLS_PLAIN = ['S', 'G', 'Sh', 'Sah', 'P']
NAMES = {'S': 'S', 'G': 'G', 'Gh': 'G_pop,h', 'Sh': 'S+h', 'Sah': 'S + personal prior + hourly bias', 'Pf': 'P_fac', 'P': 'P', 'Pa': 'P+a_t', 'Ps': 'P_swap'}
SM = ('none', 'fwd', 'fb')

def hours(ds, t, fixed=False):
    t = np.asarray(t, np.float64)
    if ds == 'ExtraSensory':
        off = -7 * 3600 if fixed else np.where((t >= ES_T1) & (t < ES_T2), -8 * 3600, -7 * 3600)
        return ((t + off) % 86400 // 3600).astype(np.int64)
    return (t % 86400 // 3600).astype(np.int64)

def counts(ds, y, t, K, shift=0, fixed=False):
    o = np.zeros((24, K))
    np.add.at(o, ((hours(ds, t, fixed) + shift) % 24, np.asarray(y).astype(int)), 1)
    return o

def table(tot, own, pop):
    loo = tot - own
    return np.log((loo + 1) / (loo + 1).sum(1, keepdims=True)) - np.log(pop)

def prior_u(tc):
    return np.log((tc + 1) / (tc + 1).sum())

def prior_alpha(tc, pop, alpha):
    return np.log((tc + alpha * pop) / (tc.sum() + alpha))

def c24_users():
    meta = json.loads((_DATA / 'clients/TB_C24v2/clients.json').read_text(encoding='utf-8'))
    return sorted((c['user'] for c in meta['clients'] if c['eval']))

def folds(users):
    perm = np.random.default_rng(20261102).permutation(len(users))
    return [[users[i] for i in chunk] for chunk in np.array_split(perm, 5)]

def folder(ds, base, seed):
    if ds == 'PAAWS':
        return PA[base] / f'fed{seed}'
    if ds == 'CAPTURE-24' and base not in ('Sa', 'babu'):
        return OLD / base / f'fed{seed}'
    return FC / ds / base / f'fed{seed}'

def users_of(ds, base, seed):
    if ds == 'CAPTURE-24':
        return c24_users()
    return sorted((p.stem for p in folder(ds, base, seed).glob('*.npz') if not p.name.endswith('.tmp.npz')))

class Z:

    def __init__(self, ds, base, seed, user):
        self.ds, self.user = (ds, user)
        self.z = np.load(folder(ds, base, seed) / f'{user}.npz')
        self.files = set(self.z.files)
        self._enr = None

    def __getitem__(self, k):
        if k in self.files:
            return self.z[k]
        if k == 't_enr':
            if self._enr is None:
                zz = np.load(C24_ENR / f'{self.user}.npz')
                if not np.array_equal(zz['y__enr'].astype(int), self.z['y_enr'].astype(int)):
                    raise ValueError(f'{self.user} enrollment windows differ from archived inference cache')
                self._enr = zz['t__enr']
            return self._enr
        if k == 'F_sc_identity' and 'F_sc' in self.files:
            return self.z['F_sc']
        if k == 'F_vis_identity' and 'F_vis' in self.files:
            return self.z['F_vis']
        raise KeyError(k)

    def has(self, k):
        return k in self.files or (k == 'F_sc_identity' and 'F_sc' in self.files) or (k == 'F_vis_identity' and 'F_vis' in self.files) or (k == 't_enr')

def lin(F, W, b):
    return F @ W.T + b

def lseed(i):
    return LOCAL_SEED * 1000003 + i

def train_linear(F, y, W0, b0, off, seed, lr, snaps, perm_fn=None):
    F = F.astype(np.float32)
    off = None if off is None else off.astype(np.float32)
    y = np.asarray(y).astype(np.int64)
    W, b = (W0.astype(np.float32).copy(), b0.astype(np.float32).copy())
    rng = np.random.default_rng(int(seed))
    n = len(F)
    rows = np.arange(BS)
    out = {}
    for ep in range(1, max(snaps) + 1):
        perm = rng.permutation(n) if perm_fn is None else perm_fn(ep)
        for k in range(n // BS):
            i = perm[k * BS:(k + 1) * BS]
            Fb = F[i]
            z = Fb @ W.T + b
            if off is not None:
                z = z + off[i]
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            p[rows, y[i]] -= 1.0
            W -= lr * (p.T @ Fb) / BS
            b -= lr * p.mean(0)
        if ep in snaps:
            out[ep] = (W.copy(), b.copy())
    return out

def conf(pred, y, K):
    return np.bincount(K * np.asarray(y).astype(int) + np.asarray(pred).astype(int), minlength=K * K).reshape(K, K)

def met(C):
    C = np.asarray(C, float)
    ny = C.sum(1)
    tp = np.diag(C)
    ok = ny > 0
    acc = 100 * tp.sum() / max(C.sum(), 1)
    rec = tp[ok] / ny[ok]
    npred = C.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(ny + npred > 0, 2 * tp / (ny + npred), 0.0)
    return (acc, 100 * float(rec.mean()), 100 * float(f1[ok].mean()))

def kappa(C):
    C = np.asarray(C, float)
    n = C.sum()
    if n == 0:
        return float('nan')
    po = np.trace(C) / n
    pe = float((C.sum(0) * C.sum(1)).sum()) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float('nan')

def trans_matrix(tys, K, step):
    C = np.ones((K, K))
    lim = step * 1.05
    for t, y in tys:
        o = np.argsort(t, kind='stable')
        t, y = (t[o], np.asarray(y)[o].astype(int))
        ok = np.diff(t) <= lim
        np.add.at(C, (y[:-1][ok], y[1:][ok]), 1)
    return C / C.sum(1, keepdims=True)

def fb(E, T, p0):
    n, K = E.shape
    a = np.empty((n, K))
    v = p0 * E[0]
    a[0] = v / v.sum()
    for i in range(1, n):
        v = a[i - 1] @ T * E[i]
        a[i] = v / v.sum()
    b = np.ones((n, K))
    for i in range(n - 2, -1, -1):
        v = T @ (E[i + 1] * b[i + 1])
        b[i] = v / v.sum()
    return (a.argmax(1), (a * b).argmax(1))

def smooth(t, z, pop, T):
    o = np.argsort(t, kind='stable')
    ts = t[o]
    zz = z[o] - z[o].max(1, keepdims=True)
    P = np.exp(zz)
    P /= P.sum(1, keepdims=True)
    E = P / pop[None, :]
    brk = np.r_[0, np.where(np.diff(ts) > GAP)[0] + 1, len(ts)]
    f, g = (np.empty(len(ts), int), np.empty(len(ts), int))
    for s, e in zip(brk[:-1], brk[1:]):
        f[s:e], g[s:e] = fb(E[s:e], T, pop)
    a, c = (np.empty(len(ts), int), np.empty(len(ts), int))
    a[o], c[o] = (f, g)
    return (a, c)

def make_boot(n, seed):
    return np.random.default_rng(seed).integers(0, n, size=(NBOOT, n))

def vci(x, boot):
    x = np.asarray(x, float)
    m = x[boot].mean(1)
    return dict(v=float(x.mean()), ci=[float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))])

def ttest_p(x):
    from math import erfc, sqrt
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    if s == 0:
        return 1.0 if x.mean() == 0 else 0.0
    return float(erfc(abs(x.mean()) / (s / sqrt(len(x))) / sqrt(2)))

def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    os.replace(tmp, p)

def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

def t3(vals, fmt='{:.1f}'):
    return '/'.join((fmt.format(v) for v in vals))
