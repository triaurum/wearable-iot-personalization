from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import json
import os
import sys
import time
import traceback
import numpy as np
import torch
import fin_gpu as Gp
from fin_gpu import C, EM, EXP, FINAL, IV, KEYS, TB, TRANS
sys.path.insert(0, str(EXP / 'model_selection'))
import sel_worker as SW
LRS, SNAPS = ([0.001, 0.005, 0.02], (1, 3, 10))
_ck = {}

def ckpt(algo, ds, seed):
    k = (algo, ds, seed)
    if k not in _ck:
        _ck.clear()
        training_algo = 'FedRep' if algo == 'FedRep_lr0.01' else algo
        learning_rate = 'lr0.01' if algo == 'FedRep_lr0.01' else 'lr0.05'
        _ck[k] = torch.load(FINAL / 'train' / training_algo / TB[ds] / learning_rate / f'seed{seed}' / 'seg11' / 'ckpt_r40.pt', map_location='cpu', weights_only=False)
    return _ck[k]

def cid_map(ds):
    return {c['user']: c['cid'] for c in json.loads((_DATA / 'clients' / TB[ds] / 'clients.json').read_text(encoding='utf-8'))['clients']}

def logits(m, X, ids, k):
    return IV.scores(m, X[ids], None if k == 'identity' else TRANS[k])

def run_pers(algo, ds, seed, u, cid, K):
    X, y, t, P = Gp.windows(ds, u)
    m = EM.personal_module(algo, ckpt(algo, ds, seed), cid, K)
    a = dict(train_counts=np.bincount(y[P['tr']], minlength=K))
    names = dict(enr='enr', vis='vis_src', sc='sc_src', w='sc_watch')
    for r, ids in P.items():
        if r == 'tr' or len(ids) == 0:
            continue
        n = names[r]
        a[f'y__{n}'], a[f't__{n}'] = (y[ids].astype(np.int16), t[ids].astype(np.float64))
        for k in KEYS if r in ('vis', 'sc') else ['identity']:
            a[f'pers__{n}__{k}'] = logits(m, X, ids, k)
    return a

def run_babu(ds, seed, u, cid, K, ls):
    X, y, t, P = Gp.windows(ds, u)
    start = EM._net(ckpt('FedBABU', ds, seed)['clients'][cid]['model'], K)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    a = dict(train_counts=np.bincount(ytr, minlength=K))
    names = dict(enr='enr', sc='sc_src', w='sc_watch')
    for r, n in names.items():
        if r in P:
            a[f'y__{n}'], a[f't__{n}'] = (y[P[r]].astype(np.int16), t[P[r]].astype(np.float64))
    for lr in LRS:
        for ep, m in SW.train_snap(start, Xtr, ytr, 'full', ls, lr, SNAPS).items():
            for r, n in names.items():
                if r not in P or len(P[r]) == 0:
                    continue
                for k in KEYS if r == 'sc' else ['identity']:
                    a[f'z_{ep}_{lr}__{n}__{k}'] = logits(m, X, P[r], k).astype(np.float32)
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('algos')
    ap.add_argument('ds')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(3)
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    ds = a.ds
    K = Gp.ncl(ds)
    users = Gp.users_of(ds)
    cid = cid_map(ds)
    n = failed = 0
    for algo in a.algos.split(','):
        for seed in Gp.SEEDS:
            d = FINAL / 'infer' / algo / f'fed{seed}' / ds
            for i, u in enumerate(users):
                if not IV.claim(d, u):
                    continue
                try:
                    arr = run_babu(ds, seed, u, cid[u], K, C.LOCAL_SEED * 1000003 + list(C.DS).index(ds) * 10007 + i) if algo == 'FedBABU' else run_pers(algo, ds, seed, u, cid[u], K)
                    tmp = d / f'{u}.tmp.npz'
                    np.savez(tmp, **arr)
                    os.replace(tmp, d / f'{u}.npz')
                    C.atomic_json(d / f'{u}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                    n += 1
                except Exception as exc:
                    failed += 1
                    traceback.print_exc()
                    C.atomic_json(FINAL / 'failures' / f'blw_{algo}_{ds}_{seed}_{u}.json', dict(error=repr(exc), pid=os.getpid()))
                finally:
                    try:
                        os.remove(d / f'{u}.lock')
                    except OSError:
                        pass
                torch.cuda.empty_cache()
                if a.limit and n >= a.limit:
                    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
                    return 1 if failed else 0
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if failed else 0
if __name__ == '__main__':
    sys.exit(main())
