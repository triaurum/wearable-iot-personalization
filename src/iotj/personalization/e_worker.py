from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import copy
import json
import os
import sys
import time
import traceback
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key, '3')
import numpy as np
import torch
import torch.nn as nn
import mv_common as M
sys.path.insert(0, str(M.EXP / 'model_selection'))
import sel_worker as SW
import f_core as F
import f_main as FM
import w_core as W
IV, C, EM = (SW.IV, SW.C, SW.EM)
NAME = 'CAPTURE-24'
BASES = ['v3', 'central']
LRS, SNAPS = ([0.001, 0.005, 0.02], (1, 3, 10))
BNS = ['e', 't']
STORE = M.STORE / 'e'
SELDIR = M.HERE / 'selection_e'
KEEP = {'identity', 'x60', 'y60', 'z60'}
_cache, _hab = ({}, {})

def base_model(base, seed):
    if (base, seed) not in _cache:
        _cache.clear()
        _cache[base, seed] = EM._net(torch.load(SW.model_path(base, seed), map_location='cpu', weights_only=False), 6)
    return _cache[base, seed]

def habit(base, seed, users):
    if (base, seed) not in _hab:
        _hab.clear()
        own = {u: F.hour_own((u, 6, W.CLOCK_OFF)) for u in users}
        _hab[base, seed] = (FM.pop_of(base, seed, users), own, sum(own.values()))
    return _hab[base, seed]

def train_body(start, X, y, off, seed, lr, bn, snaps=SNAPS):
    m = copy.deepcopy(start).to(EM.DEV)
    for p in m.parameters():
        p.requires_grad = False
    body = m.base if hasattr(m, 'base') else m.body
    params = list(body.parameters())
    for p in params:
        p.requires_grad = True
    opt = torch.optim.SGD(params, lr=lr)
    Xt, yt = (torch.from_numpy(X).to(EM.DEV), torch.from_numpy(y.astype(np.int64)).to(EM.DEV))
    ot = None if off is None else torch.from_numpy(off.astype(np.float32)).to(EM.DEV)
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    out = {}
    for ep in range(1, max(snaps) + 1):
        m.train() if bn == 't' else m.eval()
        perm = torch.randperm(len(Xt), generator=g)
        for b in range(len(Xt) // EM.FT_BS):
            i = perm[b * EM.FT_BS:(b + 1) * EM.FT_BS].to(EM.DEV)
            opt.zero_grad()
            z = m(Xt[i])
            if ot is not None:
                z = z + ot[i]
            loss = nn.functional.cross_entropy(z, yt[i])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite loss bn={bn} lr={lr} epoch={ep}')
            loss.backward()
            opt.step()
        if ep in snaps:
            out[ep] = copy.deepcopy(m).eval()
    return out

def offsets(base, seed, user, users, y_tr, t_tr):
    pop, own, tot = habit(base, seed, users)
    tc = np.bincount(y_tr, minlength=len(pop)).astype(float)
    adj = np.log((tc + 1) / (tc + 1).sum()) - np.log(pop)
    A = W.habit_table(tot, own[user], pop)
    return (adj, A, A[W.hours(t_tr)])

def phase_a1(base, seed, user, users):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ie, ye = (P['enr'], y[P['enr']])
    ls = SW.user_seed(users, user)
    res = dict(user=user, S=SW.acc_bacc(IV.scores(S, X[ie], None).argmax(1), ye), grid={}, failed=[])
    for bn in BNS:
        for lr in LRS:
            try:
                for e, mod in train_body(S, Xtr, ytr, None, ls, lr, bn).items():
                    res['grid'][f'{bn}|{e}|{lr}'] = SW.acc_bacc(IV.scores(mod, X[ie], None).argmax(1), ye)
            except FloatingPointError as exc:
                res['failed'] += [f'{bn}|{e}|{lr}' for e in SNAPS]
                print(user, exc, flush=True)
    return res

def phase_a2(base, seed, user, users, bn):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ie, ye = (P['enr'], y[P['enr']])
    ls = SW.user_seed(users, user)
    adj, A, a_tr = offsets(base, seed, user, users, ytr, t[P['tr']])
    a_en = A[W.hours(t[ie])]
    res = dict(user=user, grid={}, failed=[])
    for name, off_tr, off_en in (('adj', np.broadcast_to(adj, a_tr.shape), adj[None, :]), ('hour', a_tr, a_en)):
        for lr in LRS:
            try:
                for e, mod in train_body(S, Xtr, ytr, off_tr, ls, lr, bn).items():
                    res['grid'][f'{name}|{e}|{lr}'] = SW.acc_bacc((IV.scores(mod, X[ie], None) + off_en).argmax(1), ye)
            except FloatingPointError as exc:
                res['failed'] += [f'{name}|{e}|{lr}' for e in SNAPS]
                print(user, exc, flush=True)
    return res

def phase_b(base, seed, user, users, s1, s2):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ls = SW.user_seed(users, user)
    adj, A, a_tr = offsets(base, seed, user, users, ytr, t[P['tr']])
    bn = s1['bn']
    models = {'body': train_body(S, Xtr, ytr, None, ls, s1['lr'], bn, snaps=(s1['epoch'],))[s1['epoch']], 'body_adj': train_body(S, Xtr, ytr, np.broadcast_to(adj, a_tr.shape), ls, s2['adj'][1], bn, snaps=(s2['adj'][0],))[s2['adj'][0]], 'body_t': train_body(S, Xtr, ytr, a_tr, ls, s2['hour'][1], bn, snaps=(s2['hour'][0],))[s2['hour'][0]]}
    arrays = {'train_counts': np.bincount(ytr, minlength=6), 'adj': adj}
    for r in ('enr', 'vis_src', 'sc_src'):
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
        for mname, m in models.items():
            for tkey, R in IV.TRANSFORMS if r == 'sc_src' else IV.TRANSFORMS[:1]:
                if mname != 'body' and tkey not in KEEP:
                    continue
                arrays[f'{mname}__{r}__{tkey}'] = IV.scores(m, X[ids], None if tkey == 'identity' else R)
    return arrays

def _pick(means, key):
    return sorted(means, key=lambda k: (-round(means[k], 10),) + key(k))[0]

def select1(base, seed, users):
    d = STORE / 'a1' / base / f'fed{seed}'
    rs = [json.loads((d / f'{u}.done.json').read_text(encoding='utf-8')) for u in users]
    bad = {k for r in rs for k in r['failed']}
    keys = [k for k in rs[0]['grid'] if k not in bad]
    means = {k: float(np.mean([r['grid'][k][0] for r in rs])) for k in keys}
    baccs = {k: float(np.mean([r['grid'][k][1] for r in rs])) for k in keys}
    k = _pick(means, lambda k: (int(k.split('|')[1]), float(k.split('|')[2]), 0 if k.startswith('e') else 1))
    a = k.split('|')
    M.write_json(SELDIR / f'{base}_seed{seed}_a1.json', dict(base=base, seed=seed, bn=a[0], epoch=int(a[1]), lr=float(a[2]), table=means, table_bacc=baccs, S_enr=float(np.mean([r['S'][0] for r in rs])), failed=sorted(bad), selected_at=M.now()))

def select2(base, seed, users):
    d = STORE / 'a2' / base / f'fed{seed}'
    rs = [json.loads((d / f'{u}.done.json').read_text(encoding='utf-8')) for u in users]
    bad = {k for r in rs for k in r['failed']}
    out = dict(base=base, seed=seed, failed=sorted(bad), selected_at=M.now())
    for name in ('adj', 'hour'):
        keys = [k for k in rs[0]['grid'] if k.startswith(name + '|') and k not in bad]
        means = {k: float(np.mean([r['grid'][k][0] for r in rs])) for k in keys}
        a = _pick(means, lambda k: (int(k.split('|')[1]), float(k.split('|')[2]))).split('|')
        out[name] = [int(a[1]), float(a[2])]
        out[f'table_{name}'] = means
    M.write_json(SELDIR / f'{base}_seed{seed}_a2.json', out)

def run_pass(users, limit, counters):
    worked = 0
    for base in BASES:
        for seed in M.SEEDS:
            s1p, s2p = (SELDIR / f'{base}_seed{seed}_a1.json', SELDIR / f'{base}_seed{seed}_a2.json')
            for phase in ('a1', 'a2', 'infer'):
                if phase == 'a1' and s1p.exists() or (phase == 'a2' and (s2p.exists() or not s1p.exists())) or (phase == 'infer' and (not s2p.exists())):
                    continue
                f = STORE / phase / base / f'fed{seed}'
                f.mkdir(parents=True, exist_ok=True)
                for user in users:
                    if not IV.claim(f, user):
                        continue
                    try:
                        if phase == 'a1':
                            C.atomic_json(f / f'{user}.done.json', dict(phase_a1(base, seed, user, users), finished=M.now()))
                        elif phase == 'a2':
                            bn = M.read_json(s1p)['bn']
                            C.atomic_json(f / f'{user}.done.json', dict(phase_a2(base, seed, user, users, bn), finished=M.now()))
                        else:
                            arrays = phase_b(base, seed, user, users, M.read_json(s1p), M.read_json(s2p))
                            tmp = f / f'{user}.tmp.npz'
                            np.savez(tmp, **arrays)
                            os.replace(tmp, f / f'{user}.npz')
                            C.atomic_json(f / f'{user}.done.json', dict(finished=M.now()))
                        counters[0] += 1
                        worked += 1
                    except Exception as exc:
                        counters[1] += 1
                        traceback.print_exc()
                        C.atomic_json(STORE / 'failures' / f'{phase}_{base}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
                    finally:
                        try:
                            os.remove(f / f'{user}.lock')
                        except OSError:
                            pass
                    torch.cuda.empty_cache()
                    if limit and counters[0] >= limit:
                        return worked
                done = len(list(f.glob('*.done.json')))
                if done >= len(users):
                    if phase == 'a1' and (not s1p.exists()):
                        select1(base, seed, users)
                    if phase == 'a2' and (not s2p.exists()):
                        select2(base, seed, users)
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
        done = sum((len(list((STORE / 'infer' / b / f'fed{s}').glob('*.done.json'))) if (STORE / 'infer' / b / f'fed{s}').exists() else 0 for b in BASES for s in M.SEEDS))
        if done >= total:
            break
        if not w:
            if counters[1]:
                break
            time.sleep(15)
    print(f'pid {os.getpid()} done {counters[0]} failed {counters[1]}', flush=True)
    return 1 if counters[1] else 0
if __name__ == '__main__':
    sys.exit(main())
