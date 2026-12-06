from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key, '3')
import numpy as np
import torch
HERE = _REPO / 'src/iotj/knn'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
import infer_v2 as IV
C, EM = (IV.C, IV.EM)
NAME, NCL = ('CAPTURE-24', 6)
BASES, SEEDS = (['v3', 'central'], [0, 1, 2])
KS, TS, LS = ([5, 10, 20, 50], [0.5, 1.0, 2.0], [0.25, 0.5, 0.75, 1.0])
MODELS = _REPO / 'results/model_selection/models'
STORE = Path(os.environ.get('KNN_STORE', _iotj_path('derived/knn')))
SELDIR = Path(os.environ.get('KNN_SELDIR', str(_REPO / 'results/knn/selection')))
SMOKE = os.environ.get('KNN_SMOKE') == '1'

def gkey(k, T, lam):
    return f'{k}|{T}|{lam}'

def model_path(base, seed):
    return MODELS / base / f'seed{seed}' / NAME / 'G_sbn.pt'

def sel_path(base, seed):
    return SELDIR / f'{base}_seed{seed}.json'

def folder(phase, base, seed):
    return STORE / 'gridA' / base / f'fed{seed}' if phase == 'A' else STORE / 'infer' / base / f'fed{seed}' / NAME
_cache = {}

def base_model(base, seed):
    key = (base, seed)
    if key not in _cache:
        _cache.clear()
        _cache[key] = EM._net(torch.load(model_path(base, seed), map_location='cpu', weights_only=False), NCL)
    return _cache[key]

@torch.no_grad()
def feats_logits(m, X, R=None):
    Wn = X if R is None else (X @ R.T).astype(np.float32)
    Xin = IV.to_in(Wn)
    m.eval()
    body = EM._body(m)
    head = m.head if hasattr(m, 'head') else m.fc
    F, Z = ([], [])
    for i in range(0, len(Xin), 2048):
        f = body(torch.from_numpy(Xin[i:i + 2048]).to(EM.DEV)).float()
        z = head(f).float()
        if not (torch.isfinite(f).all() and torch.isfinite(z).all()):
            raise FloatingPointError('nonfinite features or scores')
        F.append(f)
        Z.append(z)
    return (torch.cat(F), torch.cat(Z))

class Memory:

    def __init__(self, F, y):
        self.F, self.y = (F, torch.from_numpy(y.astype(np.int64)).to(F.device))
        d = torch.cdist(F, F)
        d.fill_diagonal_(float('inf'))
        kk = min(10, len(F) - 1)
        self.dbar = float(torch.topk(d, kk, largest=False).values.mean(1).median())
        self.kmax = min(max(KS), len(F))

    def neighbours(self, Fq):
        d = torch.cdist(Fq, self.F)
        dist, idx = torch.topk(d, self.kmax, largest=False)
        return (dist, self.y[idx])

    def p_knn(self, dist, lab, k, T):
        k = min(k, dist.shape[1])
        w = torch.exp(-(dist[:, :k] - dist[:, :1]) / (T * self.dbar))
        P = torch.zeros(dist.shape[0], NCL, device=dist.device)
        P.scatter_add_(1, lab[:, :k], w)
        return P / P.sum(1, keepdim=True)

def mix(mem, dist, lab, z, k, T, lam):
    p = lam * mem.p_knn(dist, lab, k, T) + (1 - lam) * torch.softmax(z, 1)
    return p

def acc_bacc(pred, y):
    cl = np.unique(y)
    return [100 * float((pred == y).mean()), 100 * float(np.mean([(pred[y == c] == c).mean() for c in cl]))]

def prepare(base, seed, user):
    X, y, t, day, P = IV.load_user(NAME, user)
    m = base_model(base, seed)
    Fm, _ = feats_logits(m, X[P['tr']])
    return (X, y, t, day, P, m, Memory(Fm, y[P['tr']]))

def phase_a(base, seed, user):
    X, y, t, day, P, m, mem = prepare(base, seed, user)
    ie = P['enr']
    ye = y[ie]
    Fe, ze = feats_logits(m, X[ie])
    dist, lab = mem.neighbours(Fe)
    res = dict(base=base, seed=seed, user=user, n_mem=int(len(P['tr'])), n_enr=int(len(ie)), dbar=mem.dbar, S=acc_bacc(ze.argmax(1).cpu().numpy(), ye), grid={})
    for k in KS:
        for T in TS:
            for lam in LS:
                pred = mix(mem, dist, lab, ze, k, T, lam).argmax(1).cpu().numpy()
                res['grid'][gkey(k, T, lam)] = acc_bacc(pred, ye)
    return res

def phase_b(base, seed, user, sel):
    X, y, t, day, P, m, mem = prepare(base, seed, user)
    k, T, lam = sel['main']
    lam_pp = sel['pp'][user]
    arrays = {'train_counts': np.bincount(y[P['tr']], minlength=NCL)}
    roles = ['enr', 'vis_src'] if SMOKE else ['enr', 'vis_src', 'sc_src']
    for r in roles:
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
        trans = IV.TRANSFORMS if r in ('vis_src', 'sc_src') else IV.TRANSFORMS[:1]
        for tkey, R in trans:
            F, z = feats_logits(m, X[ids], None if tkey == 'identity' else R)
            dist, lab = mem.neighbours(F)
            arrays[f'S__{r}__{tkey}'] = z.cpu().numpy()
            arrays[f'knn__{r}__{tkey}'] = torch.log(mix(mem, dist, lab, z, k, T, lam) + 1e-12).cpu().numpy()
            arrays[f'knn_pp__{r}__{tkey}'] = torch.log(mix(mem, dist, lab, z, k, T, lam_pp) + 1e-12).cpu().numpy()
    arrays['settings'] = np.array(json.dumps(dict(main=[k, T, lam], lam_pp=lam_pp, dbar=mem.dbar)))
    return (arrays, roles)

def items(bases=BASES, seeds=SEEDS, phase=None):
    users = sorted(C.read_json(C.SPL / NAME / 'split_meta.json')['eval_users'])
    out = []
    for base in bases:
        for s in seeds:
            if not model_path(base, s).is_file():
                raise FileNotFoundError(model_path(base, s))
            chosen_phase = phase or ('B' if sel_path(base, s).exists() else 'A')
            if chosen_phase == 'B' and not sel_path(base, s).is_file():
                raise FileNotFoundError(sel_path(base, s))
            out += [(chosen_phase, base, s, u) for u in users]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--bases', nargs='+', choices=BASES, default=BASES)
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    ap.add_argument('--phase', choices=('A', 'B'))
    a = ap.parse_args()
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    n, failed, completed = (0, 0, 0)
    for phase, base, seed, user in items(a.bases, a.seeds, a.phase):
        f = folder(phase, base, seed)
        marker = f / f'{user}.done.json'
        if marker.exists():
            if phase == 'B' and not (f / f'{user}.npz').is_file():
                raise FileNotFoundError(f'Incomplete prediction cache: {f / user}')
            completed += 1
            continue
        if not IV.claim(f, user):
            failed += 1
            continue
        try:
            if phase == 'A':
                res = phase_a(base, seed, user)
                res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
                C.atomic_json(f / f'{user}.done.json', res)
            else:
                sel = json.loads(sel_path(base, seed).read_text(encoding='utf-8'))
                arrays, roles = phase_b(base, seed, user, sel)
                tmp = f / f'{user}.tmp.npz'
                np.savez(tmp, **arrays)
                os.replace(tmp, f / f'{user}.npz')
                C.atomic_json(f / f'{user}.done.json', dict(base=base, seed=seed, user=user, roles=roles, finished=time.strftime('%Y-%m-%d %H:%M:%S')))
            n += 1
        except Exception as exc:
            failed += 1
            traceback.print_exc()
            C.atomic_json(STORE / 'failures' / f'{phase}_{base}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
        finally:
            try:
                os.remove(f / f'{user}.lock')
            except OSError:
                pass
        torch.cuda.empty_cache()
        if a.limit and n >= a.limit:
            break
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if (failed or (n == 0 and completed == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
