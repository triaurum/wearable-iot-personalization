from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
os.environ['V2_STORE'] = _iotj_path('processed/extrasensory_within_block')
os.environ['V2_UNIFIED'] = _iotj_path('processed/unified')
import argparse
import sys
import time
import traceback
from pathlib import Path
HERE = _REPO / 'src/iotj/extrasensory'
sys.path.insert(0, str(_REPO / 'src/iotj/candidates'))
import numpy as np
import torch
import fin_gpu as Gp
from fin_gpu import C, EM, IV
FC = Gp.FC / 'ExtraSensory' / 'Ssp'
SEEDS = [0, 1, 2]

def model_file(seed):
    return Path(_iotj_path('derived/essp')) / 'models' / f'seed{seed}' / 'G_sbn.pt'

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--model', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    assert str(C.STORE) == _iotj_path('processed/extrasensory_within_block'), C.STORE
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    users = Gp.users_of('ExtraSensory')
    seeds = SEEDS if a.seed is None else [a.seed]
    n = failed = skipped_done = 0
    for s in seeds:
        mf = Path(a.model) if a.model else model_file(s)
        d = Path(a.out) if a.out else FC / f'fed{s}'
        if users and all(((d / f'{u}.done.json').exists() and (d / f'{u}.npz').exists() for u in users)):
            skipped_done += len(users)
            continue
        if not mf.exists():
            failed += 1
            print(f'Missing required model: {mf}', file=sys.stderr, flush=True)
            C.atomic_json(_REPO / 'results/extrasensory/results/failures' / f'cache_{s}_model.json', dict(error=f'FileNotFoundError({str(mf)!r})', pid=os.getpid()))
            continue
        net = EM._net(torch.load(mf, map_location='cpu', weights_only=False), Gp.ncl('ExtraSensory'))
        for u in users:
            if (d / f'{u}.done.json').exists() and (d / f'{u}.npz').exists():
                skipped_done += 1
                continue
            if not IV.claim(d, u):
                continue
            try:
                arrays, _ = Gp.fc_arrays(net, 'ExtraSensory', u)
                tmp = d / f'{u}.tmp.npz'
                np.savez(tmp, **arrays)
                os.replace(tmp, d / f'{u}.npz')
                C.atomic_json(d / f'{u}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                n += 1
            except Exception as exc:
                failed += 1
                traceback.print_exc()
                C.atomic_json(_REPO / 'results/extrasensory/results/failures' / f'cache_{s}_{u}.json', dict(error=repr(exc), pid=os.getpid()))
            finally:
                try:
                    os.remove(d / f'{u}.lock')
                except OSError:
                    pass
            if a.limit and n >= a.limit:
                break
        if a.limit and n >= a.limit:
            break
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if (failed or (n == 0 and skipped_done == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
