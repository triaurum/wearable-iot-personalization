from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import os
import sys
from pathlib import Path
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(key, '3')
import numpy as np
import torch
HERE = _REPO / 'src/iotj/candidates'
EXP = _REPO / 'src/iotj'
MAIN = _REPO / 'src/iotj/personalization'
SUP = _REPO / 'src/iotj/baselines'
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(_REPO / 'src/iotj/model_selection'))
sys.path.insert(0, str(_REPO / 'src/iotj/knn'))
sys.path.insert(0, str(_REPO / 'src/iotj/testbed/evaluation'))
import knn_worker as KW
IV, C, EM = (KW.IV, KW.C, KW.EM)
FINAL = Path(_iotj_path('derived/final'))
FC = FINAL / 'fc'
SCRIPTED = ['WISDM', 'HHAR', 'PAMAP2', 'RealWorld', 'REALDISP']
TB = {'CAPTURE-24': 'TB_C24v2', 'ExtraSensory': 'TB_ESv2', **{n: f'TB_{n}' for n in SCRIPTED}}
SEEDS = [0, 1, 2]
KEYS = ['identity', 'x60', 'y60', 'z60']
TRANS = dict(IV.TRANSFORMS)
INF_ES = lambda s: Path(_iotj_path('derived/infer/fedavg')) / f'fed{s}' / 'ExtraSensory'
INF_C24 = lambda s: Path(_iotj_path('derived/infer/fedavg')) / f'fed{s}' / 'CAPTURE-24'
INF_SC = lambda s, d: Path(_iotj_path('derived/infer/fedavg')) / f'fed{s}' / d

def ncl(ds):
    return json.loads((_DATA / 'clients' / TB[ds] / 'clients.json').read_text(encoding='utf-8'))['num_classes']

def users_of(ds):
    if ds in ('CAPTURE-24', 'ExtraSensory'):
        return sorted(C.read_json(C.SPL / ds / 'split_meta.json')['eval_users'])
    return sorted((p.stem for p in INF_SC(0, ds).glob('*.npz') if not p.name.endswith('.tmp.npz')))

def windows(ds, u):
    if ds in ('CAPTURE-24', 'ExtraSensory'):
        X, y, t, day, P = IV.load_user(ds, u)
        out = dict(tr=P['tr'], enr=P['enr'], vis=P['vis_src'], sc=P['sc_src'])
        if ds == 'ExtraSensory':
            out['w'] = P.get('sc_watch', np.array([], int))
        return (X, y, t, out)
    uni, spl = (_DATA / 'raw/extrasensory/unified' / ds, _DATA / 'raw/extrasensory/splits' / ds)
    z, sp = (np.load(uni / f'{u}.npz'), np.load(spl / f'{u}.npz'))
    X, t, yk, st, pt = (z['X'], z['t'], sp['yk'].astype(int), sp['stream'], sp['part'])
    Zi = np.load(INF_SC(0, ds) / f'{u}.npz')
    return (X, yk, t, dict(tr=np.where((st == 0) & (pt == 0) & (yk >= 0))[0], enr=Zi['idx__enr'].astype(int), vis=Zi['idx__vis_src'].astype(int), sc=Zi['idx__sc_src'].astype(int)))

def fedavg_ckpt(ds, seed):
    if ds == 'CAPTURE-24':
        return _REPO / 'results/calibration/units/F1/seg5/ckpt_r80.pt' if seed == 0 else _REPO / 'results/global_training/train' / f'seed{seed}' / 'seg5' / 'ckpt_r80.pt'
    root = Path(_iotj_path('derived/train_fedavg')) / TB[ds] / f'seed{seed}'
    segs = sorted(root.glob('seg*'), key=lambda p: int(p.name[3:]))
    cks = sorted(segs[-1].glob('ckpt_r*.pt'))
    if len(cks) != 1:
        raise FileNotFoundError(f'{segs[-1]} checkpoint count is not 1')
    return cks[0]

def model_state(ds, base, seed):
    if base == 'Sa':
        return torch.load(fedavg_ckpt(ds, seed), map_location='cpu', weights_only=False)['global_model']
    if base == 'S':
        f = _REPO / 'results/baselines' / ('models' if ds == 'ExtraSensory' else 'models_scripted') / f'seed{seed}' / ds / 'G_sbn.pt'
        return torch.load(f, map_location='cpu', weights_only=False)
    if base == 'Sc':
        if ds != 'ExtraSensory':
            raise ValueError(ds)
        if seed == 0:
            return torch.load(Path(_iotj_path('derived/central_es')) / 'last.pt', map_location='cpu', weights_only=False)['net']
        return torch.load(FINAL / 'central' / ds / f'seed{seed}' / 'G_sbn.pt', map_location='cpu', weights_only=False)
    if base == 'babu':
        ck = torch.load(FINAL / 'train' / 'FedBABU' / TB[ds] / 'lr0.05' / f'seed{seed}' / 'seg11' / 'ckpt_r40.pt', map_location='cpu', weights_only=False)
        return next(iter(ck['clients'].values()))['model']
    raise ValueError(base)

def fc_arrays(m, ds, u):
    X, y, t, P = windows(ds, u)
    head = m.head if hasattr(m, 'head') else m.fc
    a = dict(W=head.weight.detach().cpu().numpy(), b=head.bias.detach().cpu().numpy())
    Ftr, _ = KW.feats_logits(m, X[P['tr']])
    a.update(F_tr=Ftr.cpu().numpy(), y_tr=y[P['tr']].astype(np.int16), t_tr=t[P['tr']].astype(np.float64))
    Fe, _ = KW.feats_logits(m, X[P['enr']])
    a.update(F_enr=Fe.cpu().numpy(), y_enr=y[P['enr']].astype(np.int16), t_enr=t[P['enr']].astype(np.float64))
    zsc = None
    for r in ('vis', 'sc'):
        ids = P[r]
        a[f'y_{r}'], a[f't_{r}'] = (y[ids].astype(np.int16), t[ids].astype(np.float64))
        for k in KEYS:
            F, Z = KW.feats_logits(m, X[ids], None if k == 'identity' else TRANS[k])
            a[f'F_{r}_{k}'] = F.cpu().numpy()
            if r == 'sc' and k == 'identity':
                zsc = Z.cpu().numpy()
    if 'w' in P:
        ids = P['w']
        a['y_w'], a['t_w'] = (y[ids].astype(np.int16), t[ids].astype(np.float64))
        a['F_w'] = KW.feats_logits(m, X[ids])[0].cpu().numpy() if len(ids) else np.zeros((0, 64), np.float32)
    return (a, zsc)
