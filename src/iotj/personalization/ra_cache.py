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
import ra_core as RA
sys.path.insert(0, str(M.EXP / 'model_selection'))
sys.path.insert(0, str(M.EXP / 'knn'))
import knn_worker as KW
import sel_worker as SW
IV, C, EM = (KW.IV, KW.C, KW.EM)
NAME = 'CAPTURE-24'
JROT = 10
KEYS = ['identity', 'x60', 'y60', 'z60']
_cache = {}

def model_file(base, seed):
    if base in ('ra_v3', 'ra_c'):
        return M.STORE / 'ra' / 'models' / base / f'seed{seed}' / 'G_sbn.pt'
    return SW.model_path(base, seed)

def net(base, seed):
    if (base, seed) not in _cache:
        _cache.clear()
        _cache[base, seed] = EM._net(torch.load(model_file(base, seed), map_location='cpu', weights_only=False), 6)
    return _cache[base, seed]

def run_hold(base, seed, user, users):
    X, y, t, day, P = IV.load_user(NAME, user)
    m = net(base, seed)
    ids = P['sc_src']
    arrays = dict(y_sc=y[ids].astype(np.int16))
    for k, R in RA.EXTRA.items():
        F, _ = KW.feats_logits(m, X[ids], R)
        arrays[f'F_sc_{k}'] = F.cpu().numpy()
    return arrays

def rot_feats(m, X, seed):
    body = EM._body(m)
    m.eval()
    xin = torch.from_numpy(IV.to_in(X)).to(EM.DEV)
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    out = []
    with torch.no_grad():
        for _ in range(JROT):
            R = RA.random_rotations(len(xin), gen).to(EM.DEV)
            xr = RA.rotate_in(xin, R)
            out.append(torch.cat([body(xr[i:i + 2048]).float() for i in range(0, len(xr), 2048)]).cpu().numpy())
    return np.stack(out)

def run_ra(base, seed, user, users):
    X, y, t, day, P = IV.load_user(NAME, user)
    m = net(base, seed)
    head = m.head if hasattr(m, 'head') else m.fc
    tr = dict(IV.TRANSFORMS)
    arrays = dict(W=head.weight.detach().cpu().numpy(), b=head.bias.detach().cpu().numpy())
    Ftr, _ = KW.feats_logits(m, X[P['tr']])
    arrays.update(F_tr=Ftr.cpu().numpy(), y_tr=y[P['tr']].astype(np.int16), t_tr=t[P['tr']].astype(np.float64))
    arrays['F_tr_rot'] = rot_feats(m, X[P['tr']], SW.user_seed(users, user))
    Fe, _ = KW.feats_logits(m, X[P['enr']])
    arrays.update(F_enr=Fe.cpu().numpy(), y_enr=y[P['enr']].astype(np.int16), t_enr=t[P['enr']].astype(np.float64))
    ids = P['vis_src']
    arrays.update(y_vis=y[ids].astype(np.int16), t_vis=t[ids].astype(np.float64))
    Fv, _ = KW.feats_logits(m, X[ids])
    arrays['F_vis_identity'] = Fv.cpu().numpy()
    ids = P['sc_src']
    arrays.update(y_sc=y[ids].astype(np.int16), t_sc=t[ids].astype(np.float64))
    for k in KEYS:
        F, _ = KW.feats_logits(m, X[ids], None if k == 'identity' else tr[k])
        arrays[f'F_sc_{k}'] = F.cpu().numpy()
    for k, R in RA.EXTRA.items():
        F, _ = KW.feats_logits(m, X[ids], R)
        arrays[f'F_sc_{k}'] = F.cpu().numpy()
    return arrays

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=('hold', 'ra'))
    ap.add_argument('--bases', nargs='+')
    ap.add_argument('--seeds', nargs='+', type=int, default=M.SEEDS)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    users = M.eval_users()
    bases, out, fn = (('v3', 'central'), M.STORE / 'fcache_hold', run_hold) if a.phase == 'hold' else (('ra_v3', 'ra_c'), M.STORE / 'fcache', run_ra)
    if a.bases:
        if not set(a.bases) <= set(bases):
            raise ValueError(f'Invalid bases for {a.phase}: {a.bases}')
        bases = a.bases
    n, failed, skipped_done = (0, 0, 0)
    for base in bases:
        for seed in a.seeds:
            f = out / base / f'fed{seed}'
            f.mkdir(parents=True, exist_ok=True)
            for user in users:
                if (f / f'{user}.done.json').exists() and (f / f'{user}.npz').exists():
                    skipped_done += 1
                    continue
                if not IV.claim(f, user):
                    continue
                try:
                    arrays = fn(base, seed, user, users)
                    tmp = f / f'{user}.tmp.npz'
                    np.savez(tmp, **arrays)
                    os.replace(tmp, f / f'{user}.npz')
                    C.atomic_json(f / f'{user}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
                    n += 1
                except Exception as exc:
                    failed += 1
                    traceback.print_exc()
                    C.atomic_json(out / 'failures' / f'{a.phase}_{base}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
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
