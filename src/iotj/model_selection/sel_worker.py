from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import argparse
import copy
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
import torch.nn as nn
HERE = _REPO / 'src/iotj/model_selection'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
import infer_v2 as IV
C, EM = (IV.C, IV.EM)
NAME = 'CAPTURE-24'
BASES = ['v3', 'central']
SEEDS = [0, 1, 2]
METHODS = ['head', 'full']
LRS = [0.001, 0.005, 0.02]
SNAPS = (1, 3, 10)
STORE = Path(os.environ.get('SEL_STORE', _iotj_path('derived/sel')))
SMOKE = os.environ.get('SEL_SMOKE') == '1'
SELDIR = Path(os.environ.get('SEL_SELDIR', str(_REPO / 'results/model_selection/selection')))
V3_INF = Path(_iotj_path('derived/infer/fedavg'))
REPRO = {'full|10|0.005': 'full', 'head|10|0.005': 'head', 'full|1|0.001': 'full_light', 'head|1|0.001': 'head_light'}

def gkey(m, e, lr):
    return f'{m}|{e}|{lr}'

def model_path(base, seed):
    return _REPO / 'results/model_selection/models' / base / f'seed{seed}' / NAME / 'G_sbn.pt'

def sel_path(base, seed):
    return SELDIR / f'{base}_seed{seed}.json'

def folder(phase, base, seed):
    return STORE / ('gridA' if phase == 'A' else 'infer') / base / f'fed{seed}' / ('' if phase == 'A' else NAME)

def train_snap(start, X, y, variant, seed, lr, snaps=SNAPS):
    m = copy.deepcopy(start).to(EM.DEV)
    for p in m.parameters():
        p.requires_grad = False
    head = m.head if hasattr(m, 'head') else m.fc
    params = list(head.parameters()) if variant == 'head' else list(m.parameters())
    for p in params:
        p.requires_grad = True
    opt = torch.optim.SGD(params, lr=lr)
    Xt, yt = (torch.from_numpy(X).to(EM.DEV), torch.from_numpy(y.astype(np.int64)).to(EM.DEV))
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    bn_trains = variant == 'full'
    out = {}
    for ep in range(1, max(snaps) + 1):
        m.train() if bn_trains else m.eval()
        perm = torch.randperm(len(Xt), generator=g)
        for b in range(len(Xt) // EM.FT_BS):
            i = perm[b * EM.FT_BS:(b + 1) * EM.FT_BS].to(EM.DEV)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(Xt[i]), yt[i])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite loss in {variant} lr={lr} epoch={ep}')
            loss.backward()
            opt.step()
        if ep in snaps:
            out[ep] = copy.deepcopy(m).eval()
    return out

def acc_bacc(pred, y):
    cl = np.unique(y)
    return [100 * float((pred == y).mean()), 100 * float(np.mean([(pred[y == c] == c).mean() for c in cl]))]
_cache = {}

def base_model(base, seed):
    key = (base, seed)
    if key not in _cache:
        _cache.clear()
        _cache[key] = EM._net(torch.load(model_path(base, seed), map_location='cpu', weights_only=False), 6)
    return _cache[key]

def user_seed(users, user):
    return C.LOCAL_SEED * 1000003 + list(C.DS).index(NAME) * 10007 + users.index(user)

def phase_a(base, seed, user, users):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ie = P['enr']
    ye = y[ie]
    lseed = user_seed(users, user)
    res = dict(base=base, seed=seed, user=user, n_enr=int(len(ie)), S=acc_bacc(IV.scores(S, X[ie], None).argmax(1), ye), grid={}, failed=[])
    preds = {}
    for m in METHODS:
        for lr in LRS:
            try:
                snaps = train_snap(S, Xtr, ytr, m, lseed, lr)
            except FloatingPointError as exc:
                res['failed'] += [gkey(m, e, lr) for e in SNAPS]
                print(f'{base} {seed} {user}: {exc}', flush=True)
                continue
            for e, mod in snaps.items():
                p = IV.scores(mod, X[ie], None).argmax(1)
                preds[gkey(m, e, lr)] = p
                res['grid'][gkey(m, e, lr)] = acc_bacc(p, ye)
            del snaps
    if base == 'v3':
        Z = np.load(V3_INF / f'fed{seed}' / NAME / f'{user}.npz')
        if not np.array_equal(Z['idx__enr'], ie.astype(np.int32)):
            raise ValueError(f'{user}: enrollment window indices differ from archived v3 output')
        res['repro'] = {k: None if k not in preds else float((preds[k] != Z[f'{v}__enr__identity'].argmax(1)).mean()) for k, v in REPRO.items()}
    return res

def phase_b(base, seed, user, users, sel):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    lseed = user_seed(users, user)
    want = {'head': sel['head'], 'full': sel['full'], 'head_pp': sel['pp'][user]['head'], 'full_pp': sel['pp'][user]['full']}
    models, trained = ({'S': S}, {})
    for name, (e, lr) in want.items():
        m = name.split('_')[0]
        k = gkey(m, e, lr)
        if k not in trained:
            trained[k] = train_snap(S, Xtr, ytr, m, lseed, lr, snaps=(e,))[e]
        models[name] = trained[k]
    arrays = {'train_counts': np.bincount(ytr, minlength=6)}
    roles = ['enr', 'vis_src'] if SMOKE else [r for r in ('enr', 'vis_src', 'sc_src') if len(P[r])]
    for r in roles:
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
    for mname, m in models.items():
        for r in roles:
            trans = IV.TRANSFORMS if r in ('vis_src', 'sc_src') else IV.TRANSFORMS[:1]
            for tkey, R in trans:
                arrays[f'{mname}__{r}__{tkey}'] = IV.scores(m, X[P[r]], None if tkey == 'identity' else R)
    arrays['settings'] = np.array(json.dumps(want))
    return (arrays, roles, want)

def items(bases=BASES, seeds=SEEDS, phase=None):
    sm = C.read_json(C.SPL / NAME / 'split_meta.json')
    users = sorted(sm['eval_users'])
    out = []
    for base in bases:
        for s in seeds:
            if not model_path(base, s).is_file():
                raise FileNotFoundError(model_path(base, s))
            chosen_phase = phase or ('B' if sel_path(base, s).exists() else 'A')
            if chosen_phase == 'B' and not sel_path(base, s).is_file():
                raise FileNotFoundError(sel_path(base, s))
            out += [(chosen_phase, base, s, u) for u in users]
    return (out, users)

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
    todo, users = items(a.bases, a.seeds, a.phase)
    for phase, base, seed, user in todo:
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
                res = phase_a(base, seed, user, users)
                res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
                C.atomic_json(f / f'{user}.done.json', res)
            else:
                sel = json.loads(sel_path(base, seed).read_text(encoding='utf-8'))
                arrays, roles, want = phase_b(base, seed, user, users, sel)
                tmp = f / f'{user}.tmp.npz'
                np.savez(tmp, **arrays)
                os.replace(tmp, f / f'{user}.npz')
                C.atomic_json(f / f'{user}.done.json', dict(base=base, seed=seed, user=user, roles=roles, settings=want, finished=time.strftime('%Y-%m-%d %H:%M:%S')))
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
