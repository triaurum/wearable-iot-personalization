from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
HERE = _REPO / 'src/iotj/calibration/ccvr'
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import diag_common as D
import ccvr as CV
from fed_unit2 import load_global, set_stats
CK = {'F1': D.UNITS / 'F1' / 'seg5' / 'ckpt_r80.pt', 'F2': D.UNITS / 'F2' / 'seg5' / 'ckpt_r40.pt', 'F3': D.UNITS / 'F3' / 'seg5' / 'ckpt_r80.pt', 'F4': D.UNITS / 'F4' / 'seg5' / 'ckpt_r80.pt'}

def clients():
    meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
    out = []
    for c in meta['clients']:
        d = np.load(D.PFL_DS / 'train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()
        out.append((d['x'].astype(np.float32), d['y'].astype(np.int64)))
    return out

def recal(net, cl):
    stats = [CV.client_stats(net.base, x, y, D.K) for x, y in cl]
    net.head.load_state_dict(CV.refit_last(net.head, stats, seed=0).state_dict())
    return net

def main(name):
    t0 = time.time()
    ud = _REPO / 'results/calibration/ccvr/units' / name
    ud.mkdir(parents=True, exist_ok=True)
    cl = clients()
    st, net = load_global(CK[name])
    out = dict(name=name, ckpt=str(CK[name]))
    out['a'] = D.evaluate(net, 'cuda')
    out['f'] = D.evaluate(recal(copy.deepcopy(net), cl), 'cuda')
    set_stats(net, np.concatenate([x for x, _ in cl]))
    out['b'] = D.evaluate(net, 'cuda')
    out['e'] = D.evaluate(recal(net, cl), 'cuda')
    torch.save(dict(source=str(CK[name]), procedure='Merged BN statistics + CCVR classifier refit', global_model={k: v.detach().cpu().clone() for k, v in net.state_dict().items()}), ud / 'S_post.pt')
    out['seconds'] = round(time.time() - t0, 1)
    out['finished'] = D.now()
    D.write_json(ud / 'result.json', out)
    print(name, {k: round(out[k]['kappa'], 3) for k in 'abef'}, f"{out['seconds']} seconds", flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
