from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/global_training'
FIX = _REPO / 'src/iotj/calibration'
sys.path.insert(0, str(FIX))
sys.path.insert(0, str(_REPO / 'src/iotj/calibration/ccvr'))
import diag_common as D
LR, LS, ROUNDS, SEG = (0.05, 1, 480, 80)
NSEG = ROUNDS // SEG

def final_ckpt(seed):
    root = _REPO / 'results/calibration/units/F1' if seed == 0 else _REPO / 'results/global_training/train' / f'seed{seed}'
    return root / f'seg{NSEG - 1}' / f'ckpt_r{SEG}.pt'

def gsbn(seed):
    return _REPO / 'results/global_training/models' / f'seed{seed}' / 'CAPTURE-24' / 'G_sbn.pt'

def train(seed):
    ud = _REPO / 'results/global_training/train' / f'seed{seed}'
    for j in range(NSEG):
        sd = ud / f'seg{j}'
        sd.mkdir(parents=True, exist_ok=True)
        ck, pidf = (sd / f'ckpt_r{SEG}.pt', sd / 'pid.txt')
        if not ck.exists() and D.proc_alive(pidf):
            while D.proc_alive(pidf) and (not ck.exists()):
                time.sleep(10)
            time.sleep(5)
        if not ck.exists():
            prev = ud / f'seg{j - 1}' / f'ckpt_r{SEG}.pt' if j > 0 else None
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(SEG), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '')
            cmd = [D.G.PYTHON, '-X', 'utf8', '-u', str(_REPO / 'src/iotj/calibration/tb_resume.py'), '-data', 'TB_C24v2', '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(D.K), '-nc', '151', '-gr', str(SEG), '-eg', '20', '-lbs', '64', '-lr', str(LR), '-ls', str(LS), '-go', f'v3_s{seed}_seg{j}']
            with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                p = subprocess.Popen(cmd, env=env, cwd=str(FIX), stdout=f, stderr=subprocess.STDOUT, creationflags=D.G.NOWIN)
                pidf.write_text(str(p.pid))
                p.wait()
            if not ck.exists():
                print(f'Seed {seed} segment {j} segment did not produce checkpoint (exit code {p.returncode})', flush=True)
                return False
        D.write_json(ud / 'progress.json', dict(done=j + 1, total=NSEG, updated=D.now()))
    return True

def post(seed):
    if gsbn(seed).exists():
        return True
    import torch
    import ccvr as CV
    from ccvr_unit import clients
    from fed_unit2 import load_global, set_stats
    cl = clients()
    _, net = load_global(final_ckpt(seed))
    out = dict(seed=seed, ckpt=str(final_ckpt(seed)), a=D.evaluate(net, 'cuda'))
    set_stats(net, np.concatenate([x for x, _ in cl]))
    out['b'] = D.evaluate(net, 'cuda')
    stats = [CV.client_stats(net.base, x, y, D.K) for x, y in cl]
    net.head.load_state_dict(CV.refit_last(net.head, stats, seed=seed).state_dict())
    out['e'] = D.evaluate(net, 'cuda')
    out['finished'] = D.now()
    gsbn(seed).parent.mkdir(parents=True, exist_ok=True)
    tmp = gsbn(seed).with_name('G_sbn.tmp')
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp)
    os.replace(tmp, gsbn(seed))
    D.write_json(_REPO / 'results/global_training/post' / f'seed{seed}.json', out)
    print(f"Seed {seed} exported kappa a {out['a']['kappa']:.3f} b {out['b']['kappa']:.3f} e {out['e']['kappa']:.3f}", flush=True)
    return True

def main(seed):
    if seed != 0 and (not train(seed)):
        return 1
    return 0 if post(seed) else 1
if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1])))
