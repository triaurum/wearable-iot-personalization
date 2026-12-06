from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import subprocess
import sys
import time
from pathlib import Path
HERE = _REPO / 'src/iotj/calibration/ccvr'
sys.path.insert(0, str(HERE.parent))
import diag_common as D
UNITS = _REPO / 'results/calibration/ccvr/units'
F1_CKPT = D.UNITS / 'F1' / 'seg5' / 'ckpt_r80.pt'
CFG = {}
_TRAIN = {}

def train_all():
    if not _TRAIN:
        import json
        import numpy as np
        meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
        xs = [np.load(D.PFL_DS / 'train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()['x'].astype(np.float32) for c in meta['clients']]
        _TRAIN['X'] = np.concatenate(xs)
    return _TRAIN['X']

def set_stats(m, X, bs=2048):
    import torch
    import torch.nn as nn
    m.eval()
    dev = next(m.parameters()).device
    with torch.no_grad():
        for bn in [x for x in m.modules() if isinstance(x, nn.BatchNorm1d)]:
            acc = [0.0, 0.0, 0]

            def hook(mod, inp):
                x = inp[0].double()
                acc[0] = acc[0] + x.sum((0, 2))
                acc[1] = acc[1] + (x * x).sum((0, 2))
                acc[2] += x.shape[0] * x.shape[2]
            h = bn.register_forward_pre_hook(hook)
            for i in range(0, len(X), bs):
                m(torch.from_numpy(X[i:i + bs]).to(dev))
            h.remove()
            mu = acc[0] / acc[2]
            bn.running_mean.copy_(mu.float())
            bn.running_var.copy_((acc[1] / acc[2] - mu * mu).clamp_min(0).float())

def load_global(path):
    import torch
    sys.path.insert(0, str(D.EXP / 'testbed' / 'evaluation'))
    import eval_models as EM
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    st = torch.load(path, map_location='cpu', weights_only=False)
    return (st, EM._net(st['global_model'], D.K).to(dev))

def eval_ckpt(path):
    st, net = load_global(path)
    dev = next(net.parameters()).device
    a = D.evaluate(net, dev)
    set_stats(net, train_all())
    return (a, D.evaluate(net, dev))

def pooled_init(src, dst):
    import torch
    st, net = load_global(src)
    set_stats(net, train_all())
    st['global_model'] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    st['pooled_from'] = str(src)
    torch.save(st, dst)

def main(unit):
    cfg = CFG[unit]
    ud = UNITS / unit
    ud.mkdir(parents=True, exist_ok=True)
    if (ud / 'DONE').exists():
        return 0
    nseg = cfg['rounds'] // cfg['seg']
    off = cfg.get('offset', 0)
    init = cfg.get('init')
    if init and cfg.get('pool_init'):
        pinit = ud / 'init_pooled.pt'
        if not pinit.exists():
            pooled_init(init, pinit)
        init = str(pinit)
    mets = (D.read_json(ud / 'metrics.json', {}) or {}).get('metrics', [])
    for j in range(nseg):
        sd = ud / f'seg{j}'
        sd.mkdir(exist_ok=True)
        ck = sd / f"ckpt_r{cfg['seg']}.pt"
        pidf = sd / 'pid.txt'
        if not ck.exists() and D.proc_alive(pidf):
            while D.proc_alive(pidf) and (not ck.exists()):
                time.sleep(10)
            time.sleep(5)
        if not ck.exists():
            prev = ud / f'seg{j - 1}' / f"ckpt_r{cfg['seg']}.pt" if j > 0 else init
            prev_mom = ud / f'seg{j - 1}' / f"mom_r{cfg['seg']}.pt" if j > 0 else None
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(cfg['seg']), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(cfg['seed'] + 10000 * (j + off // cfg['seg'])), TB_INIT_CKPT=str(prev) if prev else '', TB_SERVER_MOM=str(cfg.get('mom', 0)), TB_INIT_MOM=str(prev_mom) if prev_mom and prev_mom.exists() else '', TB_FREEZE_BN='1' if cfg.get('freeze') else '0')
            cmd = [D.G.PYTHON, '-X', 'utf8', '-u', str(_REPO / 'src/iotj/calibration/ccvr/tb_resume2.py'), '-data', 'TB_C24v2', '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(D.K), '-nc', '151', '-jr', str(cfg.get('jr', 1.0)), '-gr', str(cfg['seg']), '-eg', str(cfg.get('eg', 20)), '-lbs', '64', '-lr', str(cfg['lr']), '-ls', str(cfg['ls']), '-go', f'fix_{unit}_seg{j}']
            with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                p = subprocess.Popen(cmd, env=env, cwd=str(HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=D.G.NOWIN)
                pidf.write_text(str(p.pid))
                p.wait()
            if not ck.exists():
                print(f'{unit} segment {j} segment did not produce checkpoint (exit code {p.returncode})', flush=True)
                return 1
        r = off + (j + 1) * cfg['seg']
        if not any((m.get('round') == r for m in mets)):
            a, b = eval_ckpt(ck)
            mets.append(dict(round=r, a=a, b=b))
            D.write_json(ud / 'metrics.json', dict(unit=unit, cfg=cfg, metrics=mets, updated=D.now()))
        D.write_json(ud / 'progress.json', dict(done=j + 1, total=nseg, updated=D.now()))
    (ud / 'DONE').write_text(D.now(), encoding='utf-8')
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
