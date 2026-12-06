from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import subprocess
import sys
import time
import numpy as np
import mv_common as M
from mv_common import D, G
SEG, ROUNDS, LR = (80, 480, 0.05)

def train(seed):
    ud = M.STORE / 'ra' / 'train' / f's{seed}'
    ud.mkdir(parents=True, exist_ok=True)
    prev = None
    nseg = ROUNDS // SEG
    for j in range(nseg):
        sd = ud / f'seg{j}'
        sd.mkdir(exist_ok=True)
        ck, pidf = (sd / f'ckpt_r{SEG}.pt', sd / 'pid.txt')
        if not ck.exists() and D.proc_alive(pidf):
            while D.proc_alive(pidf) and (not ck.exists()):
                time.sleep(10)
            time.sleep(5)
        if not ck.exists():
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(SEG), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '')
            cmd = [G.PYTHON, '-X', 'utf8', '-u', str(M.HERE / 'ra_wrap.py'), '-data', 'TB_C24v2', '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(D.K), '-nc', '151', '-gr', str(SEG), '-eg', '20', '-lbs', '64', '-lr', str(LR), '-ls', '1', '-go', f'mv_ra{seed}_seg{j}']
            with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                q = subprocess.Popen(cmd, env=env, cwd=str(M.HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=G.NOWIN)
                pidf.write_text(str(q.pid))
                q.wait()
            if q.returncode or not ck.is_file():
                print(f'Augmentation seed {seed} segment {j} segment did not produce checkpoint (exit code {q.returncode})', flush=True)
                return None
        prev = ck
        M.write_json(M.RES / 'ra' / f's{seed}.progress.json', dict(done=j + 1, total=nseg, updated=M.now()))
    return prev

def post(seed, ck):
    import torch
    import ccvr as CV
    from fed_unit2 import load_global, set_stats
    import ra_core as RA
    gen = torch.Generator(device='cpu').manual_seed(seed)
    cl = []
    for x, y in M.clients_except(()):
        xt = torch.from_numpy(x)
        cl.append((RA.rotate_in(xt, RA.random_rotations(len(xt), gen)).numpy().astype(np.float32), y))
    if len(cl) != 151:
        raise RuntimeError(f'Client count {len(cl)}')
    _, net = load_global(ck)
    r = dict(seed=seed, ckpt=str(ck), a=D.evaluate(net, 'cuda'))
    set_stats(net, np.concatenate([x for x, _ in cl]))
    r['b'] = D.evaluate(net, 'cuda')
    stats = [CV.client_stats(net.base, x, y, D.K) for x, y in cl]
    net.head.load_state_dict(CV.refit_last(net.head, stats, seed=seed).state_dict())
    r['e'] = D.evaluate(net, 'cuda')
    r['finished'] = M.now()
    out = M.STORE / 'ra' / 'models' / 'ra_v3' / f'seed{seed}' / 'G_sbn.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp)
    os.replace(tmp, out)
    return r

def main(seed):
    done = M.RES / 'ra' / f's{seed}.done.json'
    if done.exists() and (M.STORE / 'ra/models/ra_v3' / f'seed{seed}' / 'G_sbn.pt').is_file():
        return 0
    ck = train(seed)
    if ck is None:
        return 1
    M.write_json(done, post(seed, ck))
    return 0
if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1])))
