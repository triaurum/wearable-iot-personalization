from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import os
import sys
import time
import traceback
from pathlib import Path
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '3')
HERE = _REPO / 'src/iotj/sensing'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/personalization'))
sys.path.insert(0, str(HERE))
import numpy as np
import torch
from scipy.signal import resample_poly
import f_cache as FC
import mv_common as M
import sens_common as SC
import y_worker as Y
KW, IV, C, EM = (FC.KW, FC.IV, FC.C, FC.EM)
NAME = 'CAPTURE-24'
OUT = Path(SC.SENS_FC)

def _mirror(i):
    D = np.eye(3)
    D[i, i] = -1.0
    return D

def _resample(f_low):
    up, down = {20: (2, 3), 15: (1, 2), 10: (1, 3)}[f_low]

    def fn(X, ctx):
        Yl = resample_poly(X.astype(np.float64), up, down, axis=1, padtype='line')
        Yh = resample_poly(Yl, down, up, axis=1, padtype='line')
        n = X.shape[1]
        if Yh.shape[1] < n:
            Yh = np.concatenate([Yh, np.repeat(Yh[:, -1:], n - Yh.shape[1], 1)], 1)
        return Yh[:, :n].astype(np.float32)
    return fn

def _clip(g):
    return lambda X, ctx: np.clip(X, -g, g).astype(np.float32)

def _quant(step):
    return lambda X, ctx: (np.round(X.astype(np.float64) / step) * step).astype(np.float32)

def offset_sign(uid):
    return np.random.default_rng([20261107, uid, 11]).choice([-1.0, 1.0], size=3)

def gain_u(uid):
    return np.random.default_rng([20261107, uid, 12]).uniform(-1.0, 1.0, size=3)

def noise_z(uid, pool, shape):
    return np.random.default_rng([20261107, uid, pool, 13]).standard_normal(shape)

def _offset(a):
    return lambda X, ctx: (X.astype(np.float64) + a * offset_sign(ctx['uid'])).astype(np.float32)

def _gain(a):
    return lambda X, ctx: (X.astype(np.float64) * (1.0 + a * gain_u(ctx['uid']))).astype(np.float32)

def _noise(s):
    return lambda X, ctx: (X.astype(np.float64) + s * noise_z(ctx['uid'], ctx['pool'], X.shape)).astype(np.float32)

def build_transforms():
    T = [('identity', None, None)]
    for a in SC.AX:
        for g in (15, 30, 45, 60, 90, 180):
            T.append((f'{a}{g}', C.rotation(a, g), None))
    for i, a in enumerate(SC.AX):
        T.append((f'm{a}', _mirror(i), None))
    T.append(('neg', -np.eye(3), None))
    T += [(f'rs{f}', None, _resample(f)) for f in (20, 15, 10)]
    T += [('clip4', None, _clip(4.0)), ('clip2', None, _clip(2.0))]
    T += [('q10', None, _quant(16.0 / 1024)), ('q8', None, _quant(16.0 / 256))]
    T += [('off05', None, _offset(0.05)), ('off10', None, _offset(0.1))]
    T += [('gain05', None, _gain(0.05)), ('gain10', None, _gain(0.1))]
    T += [('n001', None, _noise(0.001)), ('n003', None, _noise(0.003)), ('n01', None, _noise(0.01)), ('n03', None, _noise(0.03))]
    return T
TRANS = build_transforms()
assert [t[0] for t in TRANS] == SC.NAMES, 'Transform order differs from sens_common.NAMES'
_ra = {}

def model_for(base, seed, user):
    if base == 'v3':
        return FC.net('v3', seed)
    if base == 'ffy':
        Y.model_file = lambda s, fold: M.STORE / 'ff' / 'models' / f'fold{fold}' / 'G_sbn.pt' if s == 0 else M.STORE / 'ff' / 'models' / f'seed{s}' / f'fold{fold}' / 'G_sbn.pt'
        return Y.s_out(seed, Y.fold_of(user))
    if base == 'ra_v3':
        if seed not in _ra:
            _ra.clear()
            _ra[seed] = EM._net(torch.load(M.STORE / 'ra' / 'models' / 'ra_v3' / f'seed{seed}' / 'G_sbn.pt', map_location='cpu', weights_only=False), 6)
        return _ra[seed]
    raise ValueError(base)

def uid_of(user):
    return int(''.join((ch for ch in user if ch.isdigit())) or 0)

def run_one(base, seed, user):
    X, y, t, _day, P = IV.load_user(NAME, user)
    m = model_for(base, seed, user)
    uid = uid_of(user)
    arrays = {}
    for code, (r, nm) in enumerate((('vis_src', 'vis'), ('sc_src', 'sc'))):
        ids = P[r]
        arrays[f'y_{nm}'], arrays[f't_{nm}'] = (y[ids].astype(np.int16), t[ids].astype(np.float64))
        Xr = X[ids]
        for k, R, fn in TRANS:
            if fn is None:
                F, _ = KW.feats_logits(m, Xr, R)
            else:
                F, _ = KW.feats_logits(m, fn(Xr, dict(uid=uid, pool=code)), None)
            arrays[f'F_{nm}_{k}'] = F.cpu().numpy()
    return arrays

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--bases', default='v3,ffy,ra_v3')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--users', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    out = Path(a.out)
    users = a.users.split(',') if a.users else M.eval_users()
    n = failed = skipped_done = 0
    for base in a.bases.split(','):
        for seed in [int(s) for s in a.seeds.split(',')]:
            f = out / base / f'fed{seed}'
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
                    C.atomic_json(f / f'{user}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), n_trans=len(TRANS)))
                    n += 1
                except Exception as exc:
                    failed += 1
                    traceback.print_exc()
                    C.atomic_json(out / 'failures' / f'{base}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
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
    if a.tag and (not failed):
        C.atomic_json(_REPO / 'results/sensing/results' / f'feat_done_{a.tag}.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), done=n, pid=os.getpid()))
    return 1 if (failed or (n == 0 and skipped_done == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
