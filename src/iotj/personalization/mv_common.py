from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import sys
import time
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/personalization'
EXP = _REPO / 'src/iotj'
FIX = _REPO / 'src/iotj/calibration'
sys.path.insert(0, str(FIX))
sys.path.insert(0, str(_REPO / 'src/iotj/calibration/ccvr'))
import diag_common as D
G = D.G
STORE = Path(_iotj_path('derived/main'))
RES = _REPO / 'results/personalization/results'
F1_FINAL = _REPO / 'results/calibration/units/F1/seg5/ckpt_r80.pt'
SEEDS = [0, 1, 2]
NFOLD = 5

def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')

def write_json(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    G.atomic_json(p, data)

def read_json(p, default=None):
    return G.read_json(Path(p), default)

def eval_users():
    meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
    return sorted((c['user'] for c in meta['clients'] if c['eval']))

def folds():
    users = eval_users()
    perm = np.random.default_rng(20261102).permutation(len(users))
    return [[users[i] for i in chunk] for chunk in np.array_split(perm, NFOLD)]

def load_train_except(excl):
    meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
    xs, ys = ([], [])
    for c in meta['clients']:
        if c['user'] in excl:
            continue
        d = np.load(D.PFL_DS / 'train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()
        xs.append(d['x'])
        ys.append(d['y'])
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.int64))

def clients_except(excl=()):
    meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
    out = []
    for c in meta['clients']:
        if c['user'] in excl:
            continue
        d = np.load(D.PFL_DS / 'train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()
        out.append((d['x'].astype(np.float32), d['y'].astype(np.int64)))
    return out
