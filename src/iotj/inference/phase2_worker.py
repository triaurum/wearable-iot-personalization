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
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key, '4')
import numpy as np
import torch
HERE = _REPO / 'src/iotj/inference'
EXP = _REPO / 'results'
sys.path.insert(0, str(_REPO / 'src/iotj/model_variants'))
import e1_worker as W
EM, TB = (W.EM, W.TB)
OUT = Path(os.environ.get('P2_OUT', _iotj_path('IOTJ_phase2')))
BASE_SEED = 27
STARTS = {'fed0': dict(models=EXP / 'baselines/models/seed0', e1=EXP / 'model_variants/e1/fed0/seed27', light=EXP / 'model_variants/light/fed0/seed27'), 'fed1': dict(models=EXP / 'baselines/models/seed1', e1=EXP / 'model_variants/e1/fed1/seed27', light=EXP / 'model_variants/light/fed1/seed27'), 'fed2': dict(models=EXP / 'baselines/models/seed2', e1=EXP / 'model_variants/e1/fed2/seed27', light=None)}
RUN = [s for s in os.environ.get('P2_STARTS', 'fed0,fed1').split(',') if s]
VARIANTS = [('bias', (10, 0.005), 'bias', 'e1'), ('head', (10, 0.005), 'head', 'e1'), ('full', (10, 0.005), 'full', 'e1'), ('head_light', (1, 0.001), 'head', 'light'), ('full_light', (1, 0.001), 'full', 'light')]

def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)

@torch.no_grad()
def scores(model, X, R):
    Wn = X if R is None else (X @ R.T).astype(np.float32)
    Xin = TB.to_in(Wn)
    model.eval()
    out = []
    for i in range(0, len(Xin), 2048):
        z = model(torch.from_numpy(Xin[i:i + 2048]).to(EM.DEV)).float()
        if not torch.isfinite(z).all():
            raise FloatingPointError('nonfinite scores')
        out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

def confusion(y, pred, C):
    M = np.zeros((C, C), dtype=np.int64)
    np.add.at(M, (y, pred), 1)
    return M

def items():
    out = []
    for s in RUN:
        for name in W.DATASETS:
            ds = TB.DS(name, 0)
            out += [(s, name, u) for u in sorted(ds.users)]
    return out

def claim(folder, user):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f'{user}.done.json').exists():
        return False
    try:
        fd = os.open(folder / f'{user}.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.strftime('%H:%M:%S')}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False

def run_one(start, name, user, cache):
    key = (start, name)
    if key not in cache:
        cache.clear()
        ds = TB.DS(name, 0)
        sd = torch.load(STARTS[start]['models'] / name / 'G_sbn.pt', map_location='cpu', weights_only=False)
        cache[key] = (ds, EM._net(sd, ds.C))
    ds, S = cache[key]
    U = ds.user(user)
    X, y, t, P, C = (U['X'], U['y'], U['t'], U['P'], ds.C)
    tr = P['tr']
    Xtr, ytr = (TB.to_in(X[tr]), y[tr])
    seed = BASE_SEED * 1000003 + W.DATASETS.index(name) * 10007 + sorted(ds.users).index(user)
    models = {'S': S}
    for save, (ep, lr), part, _ in VARIANTS:
        EM.FT_EPOCHS, EM.FT_LR = (ep, lr)
        models[save] = W.train_variant(S, Xtr, ytr, part, seed)
    EM.FT_EPOCHS, EM.FT_LR = (10, 0.005)
    arrays = {'train_counts': np.bincount(ytr, minlength=C)}
    roles = [r for r, ids in P.items() if r != 'tr' and len(ids) and ('nat' not in r)]
    for role in roles:
        ids = P[role]
        arrays[f'idx__{role}'] = ids.astype(np.int32)
        arrays[f'y__{role}'] = y[ids].astype(np.int16)
        arrays[f't__{role}'] = t[ids].astype(np.float64)
        trans = W.TRANSFORMS if role in ('vis_src', 'sc_src') else W.TRANSFORMS[:1]
        for mname, m in models.items():
            for tkey, R in trans:
                arrays[f'{mname}__{role}__{tkey}'] = scores(m, X[ids], None if tkey == 'identity' else R)
    check = {}
    refs = {'e1': STARTS[start]['e1'] / name / user / 'mats.npz', 'light': STARTS[start]['light'] / name / user / 'mats.npz' if STARTS[start]['light'] else None}
    loaded = {k: np.load(p) if p is not None and p.exists() else None for k, p in refs.items()}
    for mname, part, src in [('S', 'S', 'e1')] + [(s, p, src) for s, _, p, src in VARIANTS]:
        z = loaded[src]
        if z is None:
            continue
        diff, tot = (0, 0)
        for role in roles:
            trans = W.TRANSFORMS if role in ('vis_src', 'sc_src') else W.TRANSFORMS[:1]
            for tkey, _ in trans:
                k = f'{part}__{role}__{tkey}'
                if k not in z.files:
                    continue
                M = confusion(arrays[f'y__{role}'].astype(int), arrays[f'{mname}__{role}__{tkey}'].argmax(1), C)
                diff += int(np.abs(M - z[k]).sum())
                tot += int(M.sum())
        check[mname] = round(diff / max(2 * tot, 1), 6)
    folder = OUT / start / name
    tmp = folder / f'{user}.tmp.npz'
    np.savez(tmp, **arrays)
    os.replace(tmp, folder / f'{user}.npz')
    atomic_json(folder / f'{user}.done.json', dict(start=start, dataset=name, user=user, seed=int(seed), roles=roles, mismatch=check, finished=time.strftime('%Y-%m-%d %H:%M:%S')))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    cache, n, failed = ({}, 0, [])
    for start, name, user in items():
        folder = OUT / start / name
        if not claim(folder, user):
            continue
        try:
            run_one(start, name, user, cache)
            n += 1
        except Exception as exc:
            failed.append(dict(start=start, dataset=name, user=user, error=repr(exc)))
            traceback.print_exc()
            atomic_json(OUT / f'failures_{os.getpid()}.json', failed)
        finally:
            try:
                os.remove(folder / f'{user}.lock')
            except OSError:
                pass
        torch.cuda.empty_cache()
        if a.limit and n >= a.limit:
            break
    print(json.dumps(dict(pid=os.getpid(), done=n, failed=len(failed))))
    return 1 if failed else 0
if __name__ == '__main__':
    raise SystemExit(main())
