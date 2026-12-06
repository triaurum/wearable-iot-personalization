"""Predict each client with its round-480 LG-FedAvg model."""
from __future__ import annotations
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
from mv_common import D

sys.path.insert(0, str(M.EXP / 'model_selection'))
import sel_worker as SW  # noqa: E402

IV, C, EM = SW.IV, SW.C, SW.EM
NAME = 'CAPTURE-24'
STORE = M.STORE / 'lg'
_ck = {}


def ckpt(seed):
    if seed not in _ck:
        _ck.clear()
        _ck[seed] = torch.load(STORE / 'train' / f's{seed}' / 'seg5' / 'ckpt_r80.pt', map_location='cpu', weights_only=False)
    return _ck[seed]


def run_one(seed, user, cid):
    X, y, t, day, P = IV.load_user(NAME, user)
    m = EM._net(ckpt(seed)['clients'][cid]['model'], 6)
    arrays = {'train_counts': np.bincount(y[P['tr']], minlength=6)}
    for r in ('enr', 'vis_src', 'sc_src'):
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
        for tkey, R in (IV.TRANSFORMS if r == 'sc_src' else IV.TRANSFORMS[:1]):
            arrays[f'pers__{r}__{tkey}'] = IV.scores(m, X[ids], None if tkey == 'identity' else R)
    return arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seeds', nargs='+', type=int, default=M.SEEDS)
    a = ap.parse_args()
    torch.set_num_threads(3)
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    users = M.eval_users()
    cid = {c['user']: c['cid'] for c in json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))['clients']}
    n, failed, completed = 0, 0, 0
    for seed in a.seeds:
        f = STORE / 'infer' / f'fed{seed}' / NAME
        f.mkdir(parents=True, exist_ok=True)
        for user in users:
            marker = f / f'{user}.done.json'
            if marker.exists():
                if not (f / f'{user}.npz').is_file():
                    raise FileNotFoundError(f'Incomplete prediction cache for {user}')
                completed += 1
                continue
            if not IV.claim(f, user):
                failed += 1
                continue
            try:
                arrays = run_one(seed, user, cid[user])
                tmp = f / f'{user}.tmp.npz'
                np.savez(tmp, **arrays)
                os.replace(tmp, f / f'{user}.npz')
                C.atomic_json(f / f'{user}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                n += 1
            except Exception as exc:
                failed += 1
                traceback.print_exc()
                C.atomic_json(STORE / 'failures' / f'{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
            finally:
                try:
                    os.remove(f / f'{user}.lock')
                except OSError:
                    pass
            torch.cuda.empty_cache()
            if a.limit and n >= a.limit:
                print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
                return 1 if failed else 0
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if (failed or (n == 0 and completed == 0)) else 0


if __name__ == '__main__':
    sys.exit(main())
