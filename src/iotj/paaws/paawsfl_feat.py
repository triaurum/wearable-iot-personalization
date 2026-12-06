from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '3')
HERE = _REPO / 'src/iotj/paaws'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/sensing'))
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import sens_feat as SF
import paawsfl_common as PC
KW, IV, EM, C = (SF.KW, SF.IV, SF.EM, SF.C)
STORE = Path(_iotj_path('derived/paawsfl'))
SM = json.loads((PC.SPL / 'split_meta.json').read_text(encoding='utf-8')) if (PC.SPL / 'split_meta.json').exists() else {}
FOLD_OF = {u: f for f, us in enumerate(SM.get('folds', ())) for u in us}
_cache = {}

def fold_of(user):
    if user not in FOLD_OF and (PC.SPL / 'split_meta.json').exists():
        SM.clear()
        SM.update(json.loads((PC.SPL / 'split_meta.json').read_text(encoding='utf-8')))
        FOLD_OF.clear()
        FOLD_OF.update({u: f for f, us in enumerate(SM.get('folds', ())) for u in us})
    return FOLD_OF[user]

def model_file(variant, seed, user):
    if variant == 'fl':
        return STORE / 'models' / 'fl' / f'seed{seed}' / 'G_sbn.pt'
    return STORE / 'models' / 'ffl' / f'seed{seed}' / f'fold{fold_of(user)}' / 'G_sbn.pt'

def net(path):
    path = str(path)
    if path not in _cache:
        _cache.clear()
        _cache[path] = EM._net(torch.load(path, map_location='cpu', weights_only=False), PC.K)
    return _cache[path]

def run_one(mpath, user, trial_max_windows=0):
    z, s = (np.load(PC.UNI / f'{user}.npz'), np.load(PC.SPL / f'{user}.npz'))
    X, t, ok = (z['X'], z['t'], z['ok'])
    y, part, day, wd = (s['yk'].astype(int), s['part'], s['day'], s['wd'])
    m = net(mpath)
    head = m.head if hasattr(m, 'head') else m.fc
    uid = SF.uid_of(user)
    arrays = dict(W=head.weight.detach().cpu().numpy(), b=head.bias.detach().cpu().numpy(), t0=np.array(float(t.min())), model=np.array(str(mpath)))
    arrays['trial_max_windows'] = np.array(trial_max_windows)
    tg = {p: np.load(PC.UNI / 'targets' / f'{user}_{p}.npy', mmap_mode='r') for p in PC.TARGETS}
    for code, (r, pk) in enumerate((('tr', 0), ('enr', 1), ('vis', 2), ('sc', 3))):
        ids = np.where(part == pk)[0]
        if trial_max_windows and len(ids) > trial_max_windows:
            def bounded(ix, cap):
                return ix if len(ix) <= cap else ix[np.linspace(0, len(ix) - 1, cap).round().astype(int)]
            if r == 'tr':
                fed_ids, other_ids = ids[s['fed'][ids]], ids[~s['fed'][ids]]
                fed_ids = bounded(fed_ids, trial_max_windows // 2)
                ids = np.sort(np.r_[fed_ids, bounded(other_ids, trial_max_windows - len(fed_ids))])
            else:
                ids = bounded(ids, trial_max_windows)
        arrays[f'source_indices_{r}'] = ids
        if r == 'tr':
            arrays['fed_tr'] = s['fed'][ids]
        arrays[f'y_{r}'], arrays[f't_{r}'] = (y[ids].astype(np.int16), t[ids].astype(np.float64))
        arrays[f'day_{r}'], arrays[f'wd_{r}'] = (day[ids].astype(np.int16), wd[ids].astype(np.int8))
        Xr = X[ids]
        if r in ('tr', 'enr'):
            F, _ = KW.feats_logits(m, Xr, None)
            arrays[f'F_{r}'] = F.cpu().numpy()
            continue
        arrays[f'ok_{r}'] = ok[ids]
        for k, R, fn in SF.TRANS:
            if fn is None:
                F, _ = KW.feats_logits(m, Xr, R)
            else:
                F, _ = KW.feats_logits(m, fn(Xr, dict(uid=uid, pool=code - 2)), None)
            arrays[f'F_{r}_{k}'] = F.cpu().numpy()
        for p in PC.TARGETS:
            F, _ = KW.feats_logits(m, np.ascontiguousarray(tg[p][ids]), None)
            arrays[f'F_{r}_{p}'] = F.cpu().numpy()
        if r == 'vis':
            F2, _ = KW.feats_logits(m, Xr[:2048], None)
            arrays['k6'] = np.array(float(np.abs(F2.cpu().numpy() - arrays['F_vis_identity'][:2048]).max()))
    return arrays

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='fl,ffl')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--users', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=str(STORE / 'fc'))
    ap.add_argument('--model', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--trial-max-windows', type=int, default=0, help='bounded workflow features per pool, requiring an explicit model and separate output')
    a = ap.parse_args(argv)
    if a.trial_max_windows < 0:
        ap.error('--trial-max-windows must be nonnegative')
    if a.trial_max_windows and (not a.model or Path(a.out).resolve() == (STORE / 'fc').resolve()):
        ap.error('bounded trial features require --model and a separate --out')
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    out = Path(a.out)
    if not SM and (PC.SPL / 'split_meta.json').exists():
        SM.update(json.loads((PC.SPL / 'split_meta.json').read_text(encoding='utf-8')))
    users = a.users.split(',') if a.users else SM.get('eval_users', [])
    n = failed = skipped_done = 0
    for variant in a.variants.split(','):
        for seed in [int(x) for x in a.seeds.split(',')]:
            f = out / variant / f'fed{seed}'
            f.mkdir(parents=True, exist_ok=True)
            for user in users:
                if (f / f'{user}.done.json').exists() and (f / f'{user}.npz').exists():
                    skipped_done += 1
                    continue
                mp = Path(a.model) if a.model else model_file(variant, seed, user)
                if not mp.exists():
                    failed += 1
                    print(f'Missing required model: {mp}', file=sys.stderr, flush=True)
                    C.atomic_json(out / 'failures' / f'{variant}_{seed}_{user}.json', dict(error=f'FileNotFoundError({str(mp)!r})', pid=os.getpid()))
                    continue
                if not IV.claim(f, user):
                    continue
                try:
                    arrays = run_one(mp, user, a.trial_max_windows)
                    tmp = f / f'{user}.tmp.npz'
                    np.savez(tmp, **arrays)
                    os.replace(tmp, f / f'{user}.npz')
                    C.atomic_json(f / f'{user}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), n_trans=len(SF.TRANS), model=str(mp), trial_max_windows=a.trial_max_windows, purpose='workflow validation only' if a.trial_max_windows else 'full feature extraction'))
                    n += 1
                except Exception as exc:
                    failed += 1
                    traceback.print_exc()
                    C.atomic_json(out / 'failures' / f'{variant}_{seed}_{user}.json', dict(error=repr(exc), pid=os.getpid()))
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
        C.atomic_json(_REPO / 'results/paaws/results' / f'feat_done_{a.tag}.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), done=n, pid=os.getpid()))
    return 1 if (failed or (n == 0 and skipped_done == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
