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
import f_core as F
import w_core as W
import y_worker as Y
IV, C, EM, SW = (E.IV, E.C, E.EM, E.SW)
NAME = E.NAME
BASES = E.BASES
LOW, WLRS, SNAPS = ([0.0001, 0.0003], [0.0003, 0.001, 0.005], (1, 3, 10))
STORE = Path(os.environ.get('E2_STORE', str(M.STORE / 'e2')))
SELDIR = Path(os.environ.get('E2_SEL', str(M.HERE / 'selection_e2')))
_fold = {}

def train_whole(start, X, y, off, seed, lr, snaps=SNAPS):
    m = copy.deepcopy(start).to(EM.DEV)
    params = list(m.parameters())
    for p in params:
        p.requires_grad = True
    opt = torch.optim.SGD(params, lr=lr)
    Xt, yt = (torch.from_numpy(X).to(EM.DEV), torch.from_numpy(y.astype(np.int64)).to(EM.DEV))
    ot = None if off is None else torch.from_numpy(off.astype(np.float32)).to(EM.DEV)
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    out = {}
    for ep in range(1, max(snaps) + 1):
        m.eval()
        perm = torch.randperm(len(Xt), generator=g)
        for b in range(len(Xt) // EM.FT_BS):
            i = perm[b * EM.FT_BS:(b + 1) * EM.FT_BS].to(EM.DEV)
            opt.zero_grad()
            z = m(Xt[i])
            if ot is not None:
                z = z + ot[i]
            loss = nn.functional.cross_entropy(z, yt[i])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite loss whole lr={lr} epoch={ep}')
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
    adj, A, a_tr = E.offsets(base, seed, user, users, ytr, t[P['tr']])
    a_en = A[W.hours(t[ie])]
    adj_tr = np.broadcast_to(adj, a_tr.shape)
    res = dict(user=user, grid={}, failed=[])
    body = lambda off, lr: E.train_body(S, Xtr, ytr, off, ls, lr, 'e')
    whole = lambda off, lr: train_whole(S, Xtr, ytr, off, ls, lr)
    arms = (('body', body, None, 0.0, LOW), ('adj', body, adj_tr, adj[None, :], LOW), ('hour', body, a_tr, a_en, LOW), ('whole', whole, None, 0.0, WLRS), ('whole_t', whole, a_tr, a_en, WLRS))
    for name, fn, off_tr, off_en, lrs in arms:
        for lr in lrs:
            try:
                for e, mod in fn(off_tr, lr).items():
                    res['grid'][f'{name}|{e}|{lr}'] = SW.acc_bacc((IV.scores(mod, X[ie], None) + off_en).argmax(1), ye)
            except FloatingPointError as exc:
                res['failed'] += [f'{name}|{e}|{lr}' for e in SNAPS]
                print(user, exc, flush=True)
    return res

def phase_final(base, seed, user, users, sel):
    X, y, t, day, P = IV.load_user(NAME, user)
    S = E.base_model(base, seed)
    Xtr, ytr = (IV.to_in(X[P['tr']]), y[P['tr']])
    ls = SW.user_seed(users, user)
    adj, A, a_tr = E.offsets(base, seed, user, users, ytr, t[P['tr']])
    bn = sel['bn']
    models = {}
    for mname, k, off in (('body', 'body', None), ('body_adj', 'adj', np.broadcast_to(adj, a_tr.shape)), ('body_t', 'hour', a_tr)):
        if sel['changed'][k]:
            e, lr = sel[k]
            models[mname] = E.train_body(S, Xtr, ytr, off, ls, lr, bn, snaps=(e,))[e]
    for mname, off in (('whole', None), ('whole_t', a_tr)):
        e, lr = sel[mname]
        models[mname] = train_whole(S, Xtr, ytr, off, ls, lr, snaps=(e,))[e]
    arrays = {'train_counts': np.bincount(ytr, minlength=6), 'adj': adj}
    for r in ('enr', 'vis_src', 'sc_src'):
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
        for mname, m in models.items():
            for tkey, R in IV.TRANSFORMS if r == 'sc_src' else IV.TRANSFORMS[:1]:
                if mname not in ('body', 'whole') and tkey not in E.KEEP:
                    continue
                arrays[f'{mname}__{r}__{tkey}'] = IV.scores(m, X[ids], None if tkey == 'identity' else R)
    return (arrays, half_day(base, seed, user, S, X, y, t, P, Xtr, ytr, a_tr, A, ls, bn, sel['hour']))

def half_day(base, seed, user, S, X, y, t, P, Xtr, ytr, a_tr, A, ls, bn, cfg):
    Z = F.load(base, seed, user)
    ids = P['sc_src']
    if not (np.array_equal(Z['y_tr'].astype(int), ytr) and np.array_equal(Z['y_sc'].astype(int), y[ids]) and np.allclose(Z['t_tr'], t[P['tr']]) and np.allclose(Z['t_sc'], t[ids])):
        raise RuntimeError(f'{user}: windows differ from cache')
    a_sc = A[W.hours(t[ids])]
    e, lr = cfg
    out = {}
    for name, near_tr, far_tr, test in W._dirs(Z, user):
        n = min(int(near_tr.sum()), int(far_tr.sum()))
        if n < 200 or int(test.sum()) < 100:
            continue
        yt = y[ids][test]
        rec = dict(n_train=n, n_test=int(test.sum()))
        for arm, mask in (('near', near_tr), ('far', far_tr)):
            idx = W._arm_idx(mask, Z['t_tr'], n)
            try:
                m = E.train_body(S, Xtr[idx], ytr[idx], a_tr[idx], ls, lr, bn, snaps=(e,))[e]
                rec[f'et_{arm}'] = F.ab((IV.scores(m, X[ids][test], None) + a_sc[test]).argmax(1), yt)
            except FloatingPointError as exc:
                rec[f'et_{arm}'] = None
                print(user, name, arm, exc, flush=True)
        out[name] = rec
    return out

def fold_habit(fold, users):
    if fold not in _fold:
        _fold.clear()
        inn = [u for u in users if u not in set(M.folds()[fold])]
        tc = sum((np.bincount(F.load('y', 0, u)['y_tr'].astype(int), minlength=6).astype(float) for u in inn))
        _fold[fold] = (tc / tc.sum(), sum((F.hour_own((u, 6, W.CLOCK_OFF)) for u in inn)))
    return _fold[fold]

def phase_new(seed, user, users, sel):
    fold = Y.FOLD_OF[user]
    S = Y.s_out(seed, fold)
    X, y, t, day, P = IV.load_user(NAME, user)
    pop, tot = fold_habit(fold, users)
    A = W.habit_table(tot, np.zeros_like(tot), pop)
    e, lr = sel['hour']
    m = E.train_body(S, IV.to_in(X[P['tr']]), y[P['tr']], A[W.hours(t[P['tr']])], SW.user_seed(users, user), lr, sel['bn'], snaps=(e,))[e]
    ids = P['sc_src']
    a_sc, ys = (A[W.hours(t[ids])], y[ids])
    tr = dict(IV.TRANSFORMS)
    rr = [F.ab((IV.scores(m, X[ids], tr[k]) + a_sc).argmax(1), ys) for k in F.ROT]
    return dict(user=user, fold=fold, orig=F.ab((IV.scores(m, X[ids], None) + a_sc).argmax(1), ys), rot60=np.mean(rr, 0).tolist())

def select(base, seed, users):
    d = STORE / 'low' / base / f'fed{seed}'
    rs = [json.loads((d / f'{u}.done.json').read_text(encoding='utf-8')) for u in users]
    bad = {k for r in rs for k in r['failed']}
    keys = [k for k in rs[0]['grid'] if k not in bad]
    low = {k: float(np.mean([r['grid'][k][0] for r in rs])) for k in keys}
    lowb = {k: float(np.mean([r['grid'][k][1] for r in rs])) for k in keys}
    part = lambda name: {k: v for k, v in low.items() if k.startswith(name + '|')}
    s1 = M.read_json(E.SELDIR / f'{base}_seed{seed}_a1.json')
    s2 = M.read_json(E.SELDIR / f'{base}_seed{seed}_a2.json')
    tb = dict(s1['table'])
    tb.update({'e|' + k.split('|', 1)[1]: v for k, v in part('body').items()})
    a = E._pick(tb, lambda k: (int(k.split('|')[1]), float(k.split('|')[2]), 0 if k.startswith('e') else 1)).split('|')
    out = dict(base=base, seed=seed, bn=a[0], body=[int(a[1]), float(a[2])], table_body=tb, failed=sorted(bad), low_bacc=lowb, selected_at=M.now())
    changed = dict(body=(a[0], int(a[1]), float(a[2])) != (s1['bn'], s1['epoch'], s1['lr']))
    bykey = lambda k: (int(k.split('|')[1]), float(k.split('|')[2]))
    for name in ('adj', 'hour'):
        t2 = dict(s2[f'table_{name}'])
        t2.update(part(name))
        out[name] = list(bykey(E._pick(t2, bykey)))
        out[f'table_{name}'] = t2
        changed[name] = out[name] != list(s2[name])
    for name in ('whole', 'whole_t'):
        out[name] = list(bykey(E._pick(part(name), bykey)))
        out[f'table_{name}'] = part(name)
    out['changed'] = changed
    M.write_json(SELDIR / f'{base}_seed{seed}.json', out)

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
                        arrays, half = phase_final(base, seed, user, users, M.read_json(sp))
                        tmp = f / f'{user}.tmp.npz'
                        np.savez(tmp, **arrays)
                        os.replace(tmp, f / f'{user}.npz')
                        C.atomic_json(f / f'{user}.done.json', dict(half=half, finished=M.now()))
                worked += do_unit(f, user, fn, counters, f'{phase}_{base}_{seed}')
                if limit and counters[0] >= limit:
                    return worked
            if phase == 'low' and len(list(f.glob('*.done.json'))) >= len(users) and (not sp.exists()):
                select(base, seed, users)
    for seed in M.SEEDS:
        sp = SELDIR / f'central_seed{seed}.json'
        if not sp.exists():
            continue
        f = STORE / 'new' / f'seed{seed}'
        f.mkdir(parents=True, exist_ok=True)
        for user in users:
            fn = lambda: C.atomic_json(f / f'{user}.done.json', dict(phase_new(seed, user, users, M.read_json(sp)), finished=M.now()))
            worked += do_unit(f, user, fn, counters, f'new_{seed}')
            if limit and counters[0] >= limit:
                return worked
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
    total = len(BASES) * len(M.SEEDS) * len(users) + len(M.SEEDS) * len(users)
    while True:
        w = run_pass(users, a.limit, counters)
        if a.limit and counters[0] >= a.limit:
            break
        dirs = [STORE / 'final' / b / f'fed{s}' for b in BASES for s in M.SEEDS] + [STORE / 'new' / f'seed{s}' for s in M.SEEDS]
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
