from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import os
import sys
import time
import traceback
import numpy as np
import torch
import mv_common as M
import f_cache as FC
import y_worker as Y
IV, C, EM = (FC.IV, FC.C, FC.EM)
_cur = {}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('base')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seeds', default='')
    a = ap.parse_args(argv)
    orig_fc_net = FC.net
    orig_y_mf = Y.model_file
    FC.net = lambda base, seed: Y.s_out(seed, Y.fold_of(_cur['user']))
    try:
        if a.base == 'ffy':
            Y.model_file = lambda seed, fold: M.STORE / 'ff' / 'models' / f'fold{fold}' / 'G_sbn.pt' if seed == 0 else M.STORE / 'ff' / 'models' / f'seed{seed}' / f'fold{fold}' / 'G_sbn.pt'
            seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else [0]
        else:
            seeds = M.SEEDS
        torch.set_num_threads(3)
        EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.backends.cudnn.benchmark = False
        users = M.eval_users()
        n, failed, skipped_done = (0, 0, 0)
        for seed in seeds:
            f = FC.OUT / a.base / f'fed{seed}'
            f.mkdir(parents=True, exist_ok=True)
            for user in users:
                if (f / f'{user}.done.json').exists() and (f / f'{user}.npz').exists():
                    skipped_done += 1
                    continue
                if not IV.claim(f, user):
                    continue
                try:
                    _cur['user'] = user
                    arrays = FC.run_one(a.base, seed, user)
                    tmp = f / f'{user}.tmp.npz'
                    np.savez(tmp, **arrays)
                    os.replace(tmp, f / f'{user}.npz')
                    C.atomic_json(f / f'{user}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                    n += 1
                except Exception as exc:
                    failed += 1
                    traceback.print_exc()
                    C.atomic_json(FC.OUT / 'failures' / f'{a.base}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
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
    finally:
        FC.net = orig_fc_net
        Y.model_file = orig_y_mf
if __name__ == '__main__':
    sys.exit(main())
