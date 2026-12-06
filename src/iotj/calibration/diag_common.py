from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/calibration'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/utilities'))
sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
import runtime_support as G
import common as C
DS = 'CAPTURE-24'
PFL_SYS = _REPO / 'vendor/pfllib/system'
PFL_DS = _DATA / 'clients/TB_C24v2'
INF = Path(_iotj_path('derived/infer/fedavg'))
CACHE = Path(_iotj_path('derived/diag_cache')) / 'vis_c24.npz'
UNITS = _REPO / 'results/calibration/units'
K = 6
_VIS = {}

def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')

def load_train():
    meta = json.loads((_DATA / 'clients/TB_C24v2/clients.json').read_text(encoding='utf-8'))
    xs, ys = ([], [])
    for c in meta['clients']:
        d = np.load(_DATA / 'clients/TB_C24v2/train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()
        xs.append(d['x'])
        ys.append(d['y'])
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.int64))

def build_vis_cache():
    if CACHE.exists():
        return CACHE
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    users = sorted(C.read_json(C.SPL / DS / 'split_meta.json')['eval_users'])
    X, Y, U, MAJ = ([], [], [], [])
    for i, u in enumerate(users):
        inf_file = INF / 'fed0' / DS / f'{u}.npz'
        if inf_file.exists():
            Z = np.load(inf_file)
            ip = Z['idx__vis_src']
            X.append(np.load(C.UNI / DS / f'{u}.npz')['X'][ip].transpose(0, 2, 1).astype(np.float32))
            Y.append(Z['y__vis_src'].astype(np.int64))
            U.append(np.full(len(ip), i))
            MAJ.append(int(Z['train_counts'].argmax()))
        else:
            sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
            import infer_v2 as IV
            Xa, y, _t, _day, P = IV.load_user(DS, u)
            ip = P['vis_src']
            X.append(Xa[ip].transpose(0, 2, 1).astype(np.float32))
            Y.append(y[ip].astype(np.int64))
            U.append(np.full(len(ip), i))
            MAJ.append(int(np.bincount(y[P['tr']], minlength=K).argmax()))
    tmp = CACHE.with_name('vis_c24.tmp.npz')
    np.savez(tmp, X=np.concatenate(X), y=np.concatenate(Y), user=np.concatenate(U), maj=np.array(MAJ), users=np.array(users))
    os.replace(tmp, CACHE)
    return CACHE

def vis():
    if not _VIS:
        d = np.load(build_vis_cache())
        _VIS.update({k: d[k] for k in ['X', 'y', 'user', 'maj', 'users']})
    return _VIS

def metrics(pred, y, user, maj):
    from sklearn.metrics import cohen_kappa_score
    n_u = len(maj)
    cnt = np.bincount(user, minlength=n_u).astype(float)
    pu = np.bincount(user, weights=(pred == y).astype(float), minlength=n_u) / cnt
    pm = np.bincount(user, weights=(y == maj[user]).astype(float), minlength=n_u) / cnt
    rec = [float((pred[y == c] == c).mean()) if (y == c).any() else float('nan') for c in range(K)]
    return dict(kappa=float(cohen_kappa_score(y, pred)), acc=100 * float((pred == y).mean()), bacc=100 * float(np.nanmean(rec)), s1_frac=float((pu > pm).mean()), s1_gain=100 * float((pu - pm).mean()), recall=[round(r, 4) for r in rec], share=[round(float((pred == c).mean()), 4) for c in range(K)])

def evaluate(model, dev):
    import torch
    v = vis()
    was = model.training
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(v['X']), 1024):
            out.append(model(torch.from_numpy(v['X'][i:i + 1024][:, :, None, :]).to(dev)).argmax(1).cpu().numpy())
    model.train(was)
    return metrics(np.concatenate(out), v['y'], v['user'], v['maj'])

def make_net(kind, ncl=K):
    import torch
    import torch.nn as nn
    sys.path.insert(0, str(PFL_SYS))
    from flcore.trainmodel.tb_models import TBResNet1D
    if kind == 'tb':
        return TBResNet1D(num_classes=ncl)

    class DBlock(nn.Module):

        def __init__(self, ci, co, d):
            super().__init__()
            self.f = nn.Sequential(nn.Conv1d(ci, co, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(co), nn.ReLU(), nn.Conv1d(co, co, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(co))
            self.skip = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

        def forward(self, x):
            return torch.relu(self.f(x) + self.skip(x))

    class WideDil(nn.Module):

        def __init__(self, ncl, w=128, dils=(1, 2, 4, 8)):
            super().__init__()
            layers, ci = ([], 3)
            for d in dils:
                layers.append(DBlock(ci, w, d))
                ci = w
            self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.fc = nn.Linear(w, ncl)

        def forward(self, x):
            return self.fc(self.body(x.squeeze(2)))
    return WideDil(ncl)

def proc_alive(pidfile):
    import ctypes
    pidfile = Path(pidfile)
    if not pidfile.exists():
        return False
    try:
        pid = int(pidfile.read_text() or 0)
    except ValueError:
        return False
    if not G.pid_alive(pid):
        return False
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(4096, False, pid)
    if not h:
        return False
    c, e, kt, ut = (ctypes.c_ulonglong() for _ in range(4))
    ok = k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut))
    k32.CloseHandle(h)
    if not ok:
        return False
    created = c.value / 10000000.0 - 11644473600
    return created <= pidfile.stat().st_mtime + 2

def write_json(path, data):
    G.atomic_json(Path(path), data)

def read_json(path, default=None):
    return G.read_json(Path(path), default)
