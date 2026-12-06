from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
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
import knn_worker as KW
IV, C, EM = (KW.IV, KW.C, KW.EM)
NAME = 'CAPTURE-24'
BASES = os.environ.get('F_BASES', 'v3,central').split(',')
KEYS = ['identity', 'x60', 'y60', 'z60']
OUT = M.STORE / 'fcache'
_cache = {}

def model_file(base, seed):
    if base == 'v4':
        return M.STORE / 'v4' / 'models' / f'seed{seed}' / 'CAPTURE-24' / 'G_sbn.pt'
    return _REPO / 'results/model_selection/models' / base / f'seed{seed}' / NAME / 'G_sbn.pt'

def net(base, seed):
    if (base, seed) not in _cache:
        _cache.clear()
        _cache[base, seed] = EM._net(torch.load(model_file(base, seed), map_location='cpu', weights_only=False), 6)
    return _cache[base, seed]

def run_one(base, seed, user):
    X, y, t, day, P = IV.load_user(NAME, user)
    m = net(base, seed)
    head = m.head if hasattr(m, 'head') else m.fc
    tr = dict(TRANS)
    arrays = dict(W=head.weight.detach().cpu().numpy(), b=head.bias.detach().cpu().numpy())
    Ftr, _ = KW.feats_logits(m, X[P['tr']])
    arrays.update(F_tr=Ftr.cpu().numpy(), y_tr=y[P['tr']].astype(np.int16), t_tr=t[P['tr']].astype(np.float64))
    Fe, _ = KW.feats_logits(m, X[P['enr']])
    arrays.update(F_enr=Fe.cpu().numpy(), y_enr=y[P['enr']].astype(np.int16), t_enr=t[P['enr']].astype(np.float64))
    for r, nm in (('vis_src', 'vis'), ('sc_src', 'sc')):
        ids = P[r]
        arrays[f'y_{nm}'], arrays[f't_{nm}'] = (y[ids].astype(np.int16), t[ids].astype(np.float64))
        for k in KEYS:
            F, _ = KW.feats_logits(m, X[ids], None if k == 'identity' else tr[k])
            arrays[f'F_{nm}_{k}'] = F.cpu().numpy()
    return arrays
TRANS = list(IV.TRANSFORMS)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--bases', default='')
    ap.add_argument('--seeds', default='')
    a = ap.parse_args(argv)
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    users = M.eval_users()
    bases = [x for x in (a.bases or os.environ.get('F_BASES', '')).split(',') if x] or list(BASES)
    seed_spec = a.seeds or os.environ.get('F_SEEDS', '')
    seeds = [int(x) for x in seed_spec.split(',') if x] if seed_spec else list(M.SEEDS)
    n, failed, skipped_done = (0, 0, 0)
    for base in bases:
        for seed in seeds:
            f = OUT / base / f'fed{seed}'
            mf = model_file(base, seed)
            if users and all(((f / f'{u}.done.json').exists() and (f / f'{u}.npz').exists() for u in users)):
                skipped_done += len(users)
                continue
            if not mf.exists():
                failed += 1
                print(f'Missing required model: {mf}', file=sys.stderr, flush=True)
                C.atomic_json(OUT / 'failures' / f'{base}_{seed}_model.json', dict(error=f'FileNotFoundError({str(mf)!r})', pid=os.getpid()))
                continue
            f.mkdir(parents=True, exist_ok=True)
            for user in users:
                if (f / f'{user}.done.json').exists() and (f / f'{user}.npz').exists():
                    skipped_done += 1
                    continue
                if not IV.claim(f, user):
                    continue
                try:
                    arrays = run_one(base, seed, user)
                    tmp = f / f'{user}.tmp.npz'
                    np.savez(tmp, **arrays)
                    os.replace(tmp, f / f'{user}.npz')
                    C.atomic_json(f / f'{user}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                    n += 1
                except Exception as exc:
                    failed += 1
                    traceback.print_exc()
                    C.atomic_json(OUT / 'failures' / f'{base}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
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
