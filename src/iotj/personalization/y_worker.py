from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import json
import os
import sys
import time
import traceback
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key, '3')
import numpy as np
import torch
import mv_common as M
sys.path.insert(0, str(M.EXP / 'model_selection'))
sys.path.insert(0, str(M.EXP / 'knn'))
import sel_worker as SW
import knn_worker as KW
IV, C, EM = (SW.IV, SW.C, SW.EM)
NAME = 'CAPTURE-24'
OUT = M.STORE / 'y' / 'infer'
ONLY_ENR = os.environ.get('Y_ONLY_ENR') == '1'
FOLDS = M.folds() if (M.D.PFL_DS / 'clients.json').exists() else []
FOLD_OF = {u: f for f, us in enumerate(FOLDS) for u in us}
_cache = {}

def fold_of(user):
    if user not in FOLD_OF:
        FOLDS[:] = M.folds()
        FOLD_OF.clear()
        FOLD_OF.update({u: f for f, us in enumerate(FOLDS) for u in us})
    return FOLD_OF[user]

def model_file(seed, fold):
    return M.STORE / 'y' / 'models' / f'seed{seed}' / f'fold{fold}' / 'G_sbn.pt'

def s_out(seed, fold):
    key = (seed, fold)
    if key not in _cache:
        _cache.clear()
        _cache[key] = EM._net(torch.load(model_file(seed, fold), map_location='cpu', weights_only=False), 6)
    return _cache[key]

def settings(seed):
    a = json.loads((_REPO / 'results/model_selection/selection' / f'central_seed{seed}.json').read_text(encoding='utf-8'))
    b = json.loads((_REPO / 'results/knn/selection' / f'central_seed{seed}.json').read_text(encoding='utf-8'))
    return dict(head=a['head'], full=a['full'], knn=b['main'])

def run_one(seed, user, users):
    fold = fold_of(user)
    X, y, t, day, P = IV.load_user(NAME, user)
    S = s_out(seed, fold)
    st = settings(seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    lseed = SW.user_seed(users, user)
    models = {'S': S}
    for m in ('head', 'full'):
        e, lr = st[m]
        models[m] = SW.train_snap(S, Xtr, ytr, m, lseed, lr, snaps=(e,))[e]
    Fm, _ = KW.feats_logits(S, X[P['tr']])
    mem = KW.Memory(Fm, ytr)
    k, T, lam = st['knn']
    arrays = {'train_counts': np.bincount(ytr, minlength=6), 'fold': np.array(fold), 'settings': np.array(json.dumps(st))}
    roles = ['enr'] if ONLY_ENR else [r for r in ('enr', 'vis_src', 'sc_src') if len(P[r])]
    for r in roles:
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
        trans = IV.TRANSFORMS if r in ('vis_src', 'sc_src') else IV.TRANSFORMS[:1]
        for tkey, R in trans:
            for mname, m in models.items():
                arrays[f'{mname}__{r}__{tkey}'] = IV.scores(m, X[ids], None if tkey == 'identity' else R)
            F, z = KW.feats_logits(S, X[ids], None if tkey == 'identity' else R)
            dist, lab = mem.neighbours(F)
            arrays[f'knn__{r}__{tkey}'] = torch.log(KW.mix(mem, dist, lab, z, k, T, lam) + 1e-12).cpu().numpy()
    return (arrays, fold, st)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    users = M.eval_users()
    n, failed, skipped_done = (0, 0, 0)
    for seed in M.SEEDS:
        f = OUT / f'seed{seed}'
        f.mkdir(parents=True, exist_ok=True)
        for user in users:
            if (f / f'{user}.done.json').exists() and (f / f'{user}.npz').exists():
                skipped_done += 1
                continue
            mf = model_file(seed, fold_of(user))
            if not mf.exists():
                failed += 1
                print(f'Missing required model: {mf}', file=sys.stderr, flush=True)
                C.atomic_json(M.STORE / 'y' / 'failures' / f'{seed}_{user}.json', dict(error=f'FileNotFoundError({str(mf)!r})', pid=os.getpid()))
                continue
            if not IV.claim(f, user):
                continue
            try:
                arrays, fold, st = run_one(seed, user, users)
                tmp = f / f'{user}.tmp.npz'
                np.savez(tmp, **arrays)
                os.replace(tmp, f / f'{user}.npz')
                C.atomic_json(f / f'{user}.done.json', dict(seed=seed, user=user, fold=fold, settings=st, finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                n += 1
            except Exception as exc:
                failed += 1
                traceback.print_exc()
                C.atomic_json(M.STORE / 'y' / 'failures' / f'{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
            finally:
                try:
                    os.remove(f / f'{user}.lock')
                except OSError:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if a.limit and n >= a.limit:
                print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
                return 1 if failed else 0
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if (failed or (n == 0 and skipped_done == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
