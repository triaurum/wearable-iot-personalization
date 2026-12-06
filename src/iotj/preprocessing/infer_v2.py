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
import common as C
sys.path.insert(0, str(C.EXP / 'testbed' / 'evaluation'))
sys.path.insert(0, str(C.EXP / 'model_variants'))
import eval_models as EM
import e1_worker as W
import run_training as RT
TRANSFORMS = C.transforms()

def to_in(Xw):
    return np.ascontiguousarray(Xw.transpose(0, 2, 1)[:, :, None, :]).astype(np.float32)

def even(idx, t, cap):
    idx = idx[np.argsort(t[idx], kind='stable')]
    return idx if len(idx) <= cap else idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]

@torch.no_grad()
def scores(model, X, R):
    Wn = X if R is None else (X @ R.T).astype(np.float32)
    Xin = to_in(Wn)
    model.eval()
    out = []
    for i in range(0, len(Xin), 2048):
        z = model(torch.from_numpy(Xin[i:i + 2048]).to(EM.DEV)).float()
        if not torch.isfinite(z).all():
            raise FloatingPointError('nonfinite scores')
        out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

def ckpt_path(algo, seed, name):
    tb = C.DS[name]['tb']
    R = RT.rounds(tb)[0]
    return C.TRAIN / algo / tb / f'seed{seed}' / f'ckpt_r{R}.pt'

def gsbn_path(seed, name):
    return C.MODELS / f'seed{seed}' / name / 'G_sbn.pt'

def ready_items():
    out = []
    for name in C.DS:
        sm = C.read_json(C.SPL / name / 'split_meta.json')
        if not sm:
            continue
        users = sorted(sm['eval_users'])
        for s in C.FED_SEEDS:
            if gsbn_path(s, name).exists():
                out += [('fedavg', s, name, u) for u in users]
        for a in C.ALGOS:
            for s in C.ALGO_SEEDS:
                if ckpt_path(a, s, name).exists() and gsbn_path(s, name).exists():
                    out += [(a, s, name, u) for u in users]
    return out

def folder(kind, seed, name):
    return C.INFER / kind / f'fed{seed}' / name

def claim(f, user):
    f.mkdir(parents=True, exist_ok=True)
    if (f / f'{user}.done.json').exists():
        return False
    lock = f / f'{user}.lock'
    if lock.exists():
        try:
            pid = int(lock.read_text().split()[0])
        except Exception:
            pid = 0
        if not C.pid_alive(pid):
            try:
                lock.unlink()
            except OSError:
                return False
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.strftime('%H:%M:%S')}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False

def load_user(name, u):
    z = np.load(C.UNI / name / f'{u}.npz')
    s = np.load(C.SPL / name / f'{u}.npz')
    X, t, yk, part, stream, day = (z['X'], z['t'], s['yk'].astype(int), s['part'], s['stream'], s['day'])
    ok = yk >= 0
    P = {'tr': np.where((stream == 0) & (part == 0) & ok)[0], 'enr': even(np.where((stream == 0) & (part == 1) & ok)[0], t, C.CAP_ENR), 'vis_src': even(np.where((stream == 0) & (part == 2) & ok)[0], t, C.CAP_POOL), 'sc_src': even(np.where((stream == 0) & (part == 3) & ok)[0], t, C.CAP_POOL)}
    if name == 'ExtraSensory':
        P['vis_watch'] = even(np.where((stream == 1) & (part == 2) & ok)[0], t, C.CAP_POOL)
        P['sc_watch'] = even(np.where((stream == 1) & (part == 3) & ok)[0], t, C.CAP_POOL)
    return (X, yk, t, day, P)
_cache = {}

def run_one(kind, seed, name, user):
    sm = C.read_json(C.SPL / name / 'split_meta.json')
    ncl = len(sm['classes'])
    X, y, t, day, P = load_user(name, user)
    arrays = {'train_counts': np.bincount(y[P['tr']], minlength=ncl)}
    roles = [r for r in P if r != 'tr' and len(P[r])]
    for r in roles:
        ids = P[r]
        arrays[f'idx__{r}'] = ids.astype(np.int32)
        arrays[f'y__{r}'] = y[ids].astype(np.int16)
        arrays[f't__{r}'] = t[ids].astype(np.float64)
        arrays[f'day__{r}'] = day[ids].astype(np.int16)
    if kind == 'fedavg':
        key = ('S', seed, name)
        if key not in _cache:
            _cache.clear()
            _cache[key] = EM._net(torch.load(gsbn_path(seed, name), map_location='cpu', weights_only=False), ncl)
        S = _cache[key]
        users = sorted(sm['eval_users'])
        lseed = C.LOCAL_SEED * 1000003 + list(C.DS).index(name) * 10007 + users.index(user)
        models = {'S': S}
        Xtr = to_in(X[P['tr']])
        ytr = y[P['tr']]
        for save, (ep, lr), part in C.VARIANTS:
            EM.FT_EPOCHS, EM.FT_LR = (ep, lr)
            models[save] = W.train_variant(S, Xtr, ytr, part, lseed)
        EM.FT_EPOCHS, EM.FT_LR = (10, 0.005)
    else:
        key = (kind, seed, name)
        if key not in _cache:
            _cache.clear()
            _cache[key] = torch.load(ckpt_path(kind, seed, name), map_location='cpu', weights_only=False)
        ck = _cache[key]
        info = C.read_json(C.PFLDS / C.DS[name]['tb'] / 'clients.json')
        cid = {c['user']: c['cid'] for c in info['clients']}[user]
        models = {'pers': EM.personal_module(kind, ck, cid, ncl)}
    for mname, m in models.items():
        for r in roles:
            trans = TRANSFORMS if r in ('vis_src', 'sc_src') else TRANSFORMS[:1]
            for tkey, R in trans:
                arrays[f'{mname}__{r}__{tkey}'] = scores(m, X[P[r]], None if tkey == 'identity' else R)
    f = folder(kind, seed, name)
    f.mkdir(parents=True, exist_ok=True)
    tmp = f / f'{user}.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, f / f'{user}.npz')
    C.atomic_json(f / f'{user}.done.json', dict(kind=kind, seed=seed, dataset=name, user=user, roles=roles, finished=time.strftime('%Y-%m-%d %H:%M:%S')))

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    n, failed, skipped_done = (0, 0, 0)
    for kind, seed, name, user in ready_items():
        f = folder(kind, seed, name)
        if (f / f'{user}.done.json').exists() and (f / f'{user}.npz').exists():
            skipped_done += 1
            continue
        if not claim(f, user):
            continue
        try:
            run_one(kind, seed, name, user)
            n += 1
        except Exception as exc:
            failed += 1
            traceback.print_exc()
            C.atomic_json(C.LOGS / 'infer_failures' / f'{kind}_{seed}_{name}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
        finally:
            try:
                os.remove(f / f'{user}.lock')
            except OSError:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if a.limit and n >= a.limit:
            break
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if (failed or (n == 0 and skipped_done == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
