from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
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
import mv_common as M
import e_worker as E
IV, C, EM, SW = (E.IV, E.C, E.EM, E.SW)
NAME = E.NAME
BASES = E.BASES
THETA, HEADL, SNAPS = ([0.0001, 0.0003], [0.005, 0.02], (1, 3, 10))
STORE = Path(os.environ.get('E3_STORE', str(M.STORE / 'e3')))
SELDIR = Path(os.environ.get('E3_SEL', str(M.HERE / 'selection_e3')))

def train_two(start, X, y, seed, lr_t, lr_h, snaps=SNAPS):
    m = copy.deepcopy(start).to(EM.DEV)
    head = m.head if hasattr(m, 'head') else m.fc
    hp = list(head.parameters())
    hid = {id(p) for p in hp}
    bp = [p for p in m.parameters() if id(p) not in hid]
    for p in m.parameters():
        p.requires_grad = True
    opt = torch.optim.SGD([dict(params=bp, lr=lr_t), dict(params=hp, lr=lr_h)])
    Xt, yt = (torch.from_numpy(X).to(EM.DEV), torch.from_numpy(y.astype(np.int64)).to(EM.DEV))
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    out = {}
    for ep in range(1, max(snaps) + 1):
        m.eval()
        perm = torch.randperm(len(Xt), generator=g)
        for b in range(len(Xt) // EM.FT_BS):
            i = perm[b * EM.FT_BS:(b + 1) * EM.FT_BS].to(EM.DEV)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(Xt[i]), yt[i])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite loss two lr_t={lr_t} lr_h={lr_h} epoch={ep}')
            loss.backward()
            opt.step()
        if ep in snaps:
            out[ep] = copy.deepcopy(m).eval()
    return out

def phase_low(base, seed, user, users):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = E.base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ie, ye = (P['enr'], y[P['enr']])
    ls = SW.user_seed(users, user)
    res = dict(user=user, grid={}, failed=[])
    for lt in THETA:
        for lh in HEADL:
            try:
                for e, mod in train_two(S, Xtr, ytr, ls, lt, lh).items():
                    res['grid'][f'{e}|{lt}|{lh}'] = SW.acc_bacc(IV.scores(mod, X[ie], None).argmax(1), ye)
            except FloatingPointError as exc:
                res['failed'] += [f'{e}|{lt}|{lh}' for e in SNAPS]
                print(user, exc, flush=True)
    return res

def phase_final(base, seed, user, users, sel):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = E.base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ls = SW.user_seed(users, user)
    e, lt, lh = sel['two']
    m = train_two(S, Xtr, ytr, ls, lt, lh, snaps=(e,))[e]
    arrays = {'train_counts': np.bincount(ytr, minlength=6)}
    for r in ('enr', 'vis_src', 'sc_src'):
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
        for tkey, R in IV.TRANSFORMS if r == 'sc_src' else IV.TRANSFORMS[:1]:
            arrays[f'two__{r}__{tkey}'] = IV.scores(m, X[ids], None if tkey == 'identity' else R)
    return arrays

def select(base, seed, users):
    d = STORE / 'low' / base / f'fed{seed}'
    rs = [json.loads((d / f'{u}.done.json').read_text(encoding='utf-8')) for u in users]
    bad = {k for r in rs for k in r['failed']}
    keys = [k for k in rs[0]['grid'] if k not in bad]
    tb = {k: float(np.mean([r['grid'][k][0] for r in rs])) for k in keys}
    tbb = {k: float(np.mean([r['grid'][k][1] for r in rs])) for k in keys}
    a = sorted(tb, key=lambda k: (-round(tb[k], 10), int(k.split('|')[0]), float(k.split('|')[1]), float(k.split('|')[2])))[0].split('|')
    M.write_json(SELDIR / f'{base}_seed{seed}.json', dict(base=base, seed=seed, two=[int(a[0]), float(a[1]), float(a[2])], table=tb, table_bacc=tbb, failed=sorted(bad), selected_at=M.now()))

def do_unit(f, user, fn, counters, tag):
    if not IV.claim(f, user):
        return 0
    try:
        fn()
        counters[0] += 1
        return 1
    except Exception as exc:
        counters[1] += 1
        traceback.print_exc()
        C.atomic_json(STORE / 'failures' / f'{tag}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
        return 0
    finally:
        try:
            os.remove(f / f'{user}.lock')
        except OSError:
            pass
        torch.cuda.empty_cache()

def run_pass(users, limit, counters):
    worked = 0
    for base in BASES:
        for seed in M.SEEDS:
            sp = SELDIR / f'{base}_seed{seed}.json'
            phase = 'final' if sp.exists() else 'low'
            f = STORE / phase / base / f'fed{seed}'
            f.mkdir(parents=True, exist_ok=True)
            for user in users:
                if phase == 'low':
                    fn = lambda: C.atomic_json(f / f'{user}.done.json', dict(phase_low(base, seed, user, users), finished=M.now()))
                else:

                    def fn():
                        arrays = phase_final(base, seed, user, users, M.read_json(sp))
                        tmp = f / f'{user}.tmp.npz'
                        np.savez(tmp, **arrays)
                        os.replace(tmp, f / f'{user}.npz')
                        C.atomic_json(f / f'{user}.done.json', dict(finished=M.now()))
                worked += do_unit(f, user, fn, counters, f'{phase}_{base}_{seed}')
                if limit and counters[0] >= limit:
                    return worked
            if phase == 'low' and len(list(f.glob('*.done.json'))) >= len(users) and (not sp.exists()):
                select(base, seed, users)
    return worked

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(3)
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    users = M.eval_users()
    counters = [0, 0]
    total = len(BASES) * len(M.SEEDS) * len(users)
    while True:
        w = run_pass(users, a.limit, counters)
        if a.limit and counters[0] >= a.limit:
            break
        dirs = [STORE / 'final' / b / f'fed{s}' for b in BASES for s in M.SEEDS]
        if sum((len(list(d.glob('*.done.json'))) if d.exists() else 0 for d in dirs)) >= total:
            break
        if not w:
            if counters[1]:
                break
            time.sleep(15)
    print(f'pid {os.getpid()} done {counters[0]} failed {counters[1]}', flush=True)
    return 1 if counters[1] else 0
if __name__ == '__main__':
    sys.exit(main())
