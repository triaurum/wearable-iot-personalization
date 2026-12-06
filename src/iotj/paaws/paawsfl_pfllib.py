from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import sys
from pathlib import Path
HERE = _REPO / 'src/iotj/paaws'
sys.path.insert(0, str(HERE))
import numpy as np
import paawsfl_common as PC
PFLDS = _DATA / 'clients'

def even(idx, t, cap):
    idx = idx[np.argsort(t[idx], kind='stable')]
    return idx if len(idx) <= cap else idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]

def convert(name, users):
    out = PFLDS / name
    clients = []
    for u in users:
        z = np.load(PC.UNI / f'{u}.npz')
        s = np.load(PC.SPL / f'{u}.npz')
        X, t, yk = (z['X'], z['t'], s['yk'])
        tr = np.where(s['fed'] & (s['part'] == 0))[0]
        tr = tr[np.argsort(t[tr], kind='stable')]
        te = even(np.where(s['part'] == 1)[0], t, 500)
        to = lambda i: np.ascontiguousarray(X[i].transpose(0, 2, 1)[:, :, None, :]).astype(np.float32)
        cid = len(clients)
        for part, idx in (('train', tr), ('test', te)):
            (out / part).mkdir(parents=True, exist_ok=True)
            with open(out / part / f'{cid}.npz', 'wb') as f:
                np.savez(f, data={'x': to(idx), 'y': yk[idx].astype(np.int64)})
        clients.append(dict(cid=cid, user=u, eval=True, n_train=int(len(tr)), n_test=int(len(te))))
    info = dict(dataset='PAAWSFL', name=name, num_classes=PC.K, classes=PC.CLASSES, num_clients=len(clients), clients=clients, win=PC.WIN, hz=PC.HZ)
    (out / 'clients.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"{name}: {len(clients)} clients, total training windows {sum((c['n_train'] for c in clients))}", flush=True)

def main():
    sm = json.loads((PC.SPL / 'split_meta.json').read_text(encoding='utf-8'))
    users = sm['eval_users']
    convert('TB_PAAWSFL', users)
    for f, fold in enumerate(sm['folds']):
        convert(f'TB_PAAWSFL_f{f}', [u for u in users if u not in set(fold)])
    return 0
if __name__ == '__main__':
    sys.exit(main())
