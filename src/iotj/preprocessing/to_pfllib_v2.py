from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import sys
import numpy as np
import common as C

def even(idx, t, cap):
    idx = idx[np.argsort(t[idx], kind='stable')]
    return idx if len(idx) <= cap else idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]

def convert(name):
    cfg = C.DS[name]
    sm = C.read_json(C.SPL / name / 'split_meta.json')
    out = C.PFLDS / cfg['tb']
    elig = set(sm['eval_users'])
    clients = []
    for u in sm['all_users']:
        z = np.load(C.UNI / name / f'{u}.npz')
        s = np.load(C.SPL / name / f'{u}.npz')
        X, t, yk = (z['X'], z['t'], s['yk'])
        src = s['stream'] == 0
        tr = np.where(src & (s['part'] == 0))[0]
        if len(tr) == 0:
            continue
        te = even(np.where(src & (s['part'] == 1))[0], t, 500) if u in elig else even(tr, t, 50)
        if len(te) == 0:
            te = even(tr, t, 50)
        to = lambda i: np.ascontiguousarray(X[i].transpose(0, 2, 1)[:, :, None, :]).astype(np.float32)
        cid = len(clients)
        for part, idx in (('train', tr), ('test', te)):
            (out / part).mkdir(parents=True, exist_ok=True)
            with open(out / part / f'{cid}.npz', 'wb') as f:
                np.savez(f, data={'x': to(idx), 'y': yk[idx].astype(np.int64)})
        clients.append(dict(cid=cid, user=u, eval=u in elig, n_train=int(len(tr)), n_test=int(len(te))))
    info = dict(dataset=name, num_classes=len(sm['classes']), classes=sm['classes'], num_clients=len(clients), clients=clients, win=cfg['win'], hz=cfg['hz'])
    C.atomic_json(out / 'clients.json', info)
    print(f"{cfg['tb']}: {len(clients)} clients, {len(sm['classes'])} classes, total training windows {sum((c['n_train'] for c in clients))}", flush=True)
if __name__ == '__main__':
    for n in sys.argv[1:] or list(C.DS):
        convert(n)
