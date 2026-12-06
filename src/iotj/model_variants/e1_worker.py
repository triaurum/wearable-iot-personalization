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
    os.environ.setdefault(key, '4')
import numpy as np
import torch
from torch import nn
HERE = _REPO / 'src/iotj/model_variants'
ROOT = _REPO / '.'
FORMAL = _REPO / 'src/iotj/testbed/evaluation'
COMMON = Path(os.environ.get('E1_COMMON', str(ROOT / 'results/testbed/models')))
COMMON_FILE = os.environ.get('E1_COMMON_FILE', 'G_common.pt')
sys.path.insert(0, str(FORMAL))
import eval_models as EM
import tb_eval as TB
DATASETS = ['CAPTURE-24', 'ExtraSensory', 'WISDM', 'HHAR', 'PAMAP2', 'REALDISP', 'RealWorld']
VARIANTS = ['bias', 'head', 'bn', 'body', 'full']
ANGLES = [15, 30, 60]
AXES = ['x', 'y', 'z']
SEEDS = [int(s) for s in os.environ.get('E1_SEEDS', '27,28,29').split(',')]
OUT = Path(os.environ.get('E1_OUT', str(_REPO / 'results/model_variants/e1_results')))

def rotation(axis, angle):
    t = np.deg2rad(angle)
    c, s = (np.cos(t), np.sin(t))
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
TRANSFORMS = [('identity', np.eye(3))] + [(a + str(g), rotation(a, g)) for g in ANGLES for a in AXES]

def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def train_variant(start, X, y, variant, seed):
    m = copy.deepcopy(start).to(EM.DEV)
    for p in m.parameters():
        p.requires_grad = False
    if variant == 'bn':
        bns = [mod for mod in m.modules() if isinstance(mod, nn.BatchNorm1d)]
        for mod in bns:
            mod.reset_running_stats()
            mod.momentum = None
        m.eval()
        for mod in bns:
            mod.train()
        Xt = torch.from_numpy(X).to(EM.DEV)
        with torch.no_grad():
            for i in range(0, len(Xt), EM.FT_BS):
                m(Xt[i:i + EM.FT_BS])
        return m.eval()
    head = m.head if hasattr(m, 'head') else m.fc
    body = m.base if hasattr(m, 'base') else m.body
    if variant == 'bias':
        params = [head.bias]
    elif variant == 'head':
        params = list(head.parameters())
    elif variant == 'body':
        params = list(body.parameters())
    else:
        params = list(m.parameters())
    for p in params:
        p.requires_grad = True
    opt = torch.optim.SGD(params, lr=EM.FT_LR)
    Xt, yt = (torch.from_numpy(X).to(EM.DEV), torch.from_numpy(y.astype(np.int64)).to(EM.DEV))
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    bn_trains = variant in ('body', 'full')
    for _ in range(EM.FT_EPOCHS):
        m.train() if bn_trains else m.eval()
        perm = torch.randperm(len(Xt), generator=g)
        for b in range(len(Xt) // EM.FT_BS):
            i = perm[b * EM.FT_BS:(b + 1) * EM.FT_BS].to(EM.DEV)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(Xt[i]), yt[i])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite loss in {variant}')
            loss.backward()
            opt.step()
    return m.eval()

def confusion(model, X, y, C, R):
    W = X if R is None else (X @ R.T).astype(np.float32)
    prob = EM.proba(model, TB.to_in(W), bs=2048)
    if len(prob) and (not np.isfinite(prob).all()):
        raise FloatingPointError('nonfinite probabilities')
    pred = prob.argmax(1) if len(prob) else np.zeros(0, int)
    M = np.zeros((C, C), dtype=np.int64)
    np.add.at(M, (y, pred), 1)
    return M

def items():
    out = []
    for seed in SEEDS:
        for name in DATASETS:
            ds = TB.DS(name, 0)
            out += [(seed, name, u) for u in sorted(ds.users)]
    return out

def write_status(worker, **kw):
    kw.update(worker=worker, pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'))
    for _ in range(5):
        try:
            atomic_json(OUT / '_status' / f'worker{worker}.json', kw)
            return
        except PermissionError:
            time.sleep(0.2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, required=True)
    ap.add_argument('--workers', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N assigned items')
    a = ap.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    EM.DEV = 'cuda'
    torch.backends.cudnn.benchmark = False
    mine = [it for i, it in enumerate(items()) if i % a.workers == a.worker]
    if a.limit:
        mine = mine[:a.limit]
    cache, done, failed, t0 = ({}, 0, [], time.time())
    for k, (base_seed, name, user) in enumerate(mine):
        folder = OUT / f'seed{base_seed}' / name / user
        if (folder / 'done.json').exists():
            done += 1
            continue
        write_status(a.worker, stage='running', seed=base_seed, dataset=name, user=user, done=done, assigned=len(mine), failed=len(failed), elapsed_s=round(time.time() - t0, 1))
        try:
            if name not in cache:
                ds = TB.DS(name, 0)
                sd = torch.load(COMMON / name / COMMON_FILE, map_location='cpu', weights_only=False)
                cache = {name: (ds, EM._net(sd, ds.C))}
            ds, S = cache[name]
            before = {k2: v.clone() for k2, v in S.state_dict().items()}
            U = ds.user(user)
            X, y, P, C = (U['X'], U['y'], U['P'], ds.C)
            tr = P['tr']
            Xtr, ytr = (TB.to_in(X[tr]), y[tr])
            models = {'S': S}
            seed = base_seed * 1000003 + DATASETS.index(name) * 10007 + sorted(ds.users).index(user)
            for v in VARIANTS:
                models[v] = train_variant(S, Xtr, ytr, v, seed)
            if any((not torch.equal(before[k2], v2) for k2, v2 in S.state_dict().items())):
                raise RuntimeError('S was modified')
            mats = {}
            for mname, m in models.items():
                for role, ids in P.items():
                    if role == 'tr' or not len(ids) or 'nat' in role:
                        continue
                    trans = TRANSFORMS if role in ('vis_src', 'sc_src') else TRANSFORMS[:1]
                    for tkey, R in trans:
                        mats[f'{mname}|{role}|{tkey}'] = confusion(m, X[ids], y[ids], C, None if tkey == 'identity' else R)
            F = EM.feats(S, Xtr)
            fsum = np.zeros((C, F.shape[1]))
            fsq = np.zeros(C)
            cnt = np.bincount(ytr, minlength=C)
            np.add.at(fsum, ytr, F)
            np.add.at(fsq, ytr, (F ** 2).sum(1))
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / 'mats.tmp.npz'
            np.savez_compressed(tmp, **{k2.replace('|', '__'): v2 for k2, v2 in mats.items()}, feat_sum=fsum, feat_sq=fsq, train_counts=cnt)
            os.replace(tmp, folder / 'mats.npz')
            atomic_json(folder / 'done.json', dict(dataset=name, user=user, train_windows=int(len(tr)), pools={r: int(len(i)) for r, i in P.items()}, seed=int(seed), finished=time.strftime('%Y-%m-%d %H:%M:%S')))
            done += 1
            del U, models, mats
            torch.cuda.empty_cache()
        except Exception as exc:
            failed.append(dict(seed=base_seed, dataset=name, user=user, error=repr(exc)))
            try:
                atomic_json(OUT / '_status' / f'worker{a.worker}_failures.json', failed)
            except PermissionError:
                pass
            traceback.print_exc()
    write_status(a.worker, stage='finished', done=done, assigned=len(mine), failed=len(failed), elapsed_s=round(time.time() - t0, 1))
    return 1 if failed else 0
if __name__ == '__main__':
    raise SystemExit(main())
