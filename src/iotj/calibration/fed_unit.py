from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import subprocess
import sys
import time
import diag_common as D
V2_CKPT = D.EXP / 'preprocessing' / 'train' / 'FedAvg' / 'TB_C24v2' / 'seed0' / 'ckpt_r480.pt'
CFG = {'F1': dict(lr=0.05, ls=1, rounds=480, seg=80, seed=0), 'F2': dict(lr=0.02, ls=2, rounds=240, seg=40, seed=0), 'F3': dict(lr=0.01, ls=1, rounds=480, seg=80, seed=0), 'F4': dict(lr=0.005, ls=1, rounds=480, seg=80, seed=0, init=str(V2_CKPT), offset=480)}

def eval_ckpt(path):
    import torch
    sys.path.insert(0, str(D.EXP / 'testbed' / 'evaluation'))
    import eval_models as EM
    st = torch.load(path, map_location='cpu', weights_only=False)
    net = EM._net(st['global_model'], D.K).to('cuda')
    return D.evaluate(net, 'cuda')

def main(unit):
    cfg = CFG[unit]
    ud = D.UNITS / unit
    ud.mkdir(parents=True, exist_ok=True)
    if (ud / 'DONE').exists():
        return 0
    nseg = cfg['rounds'] // cfg['seg']
    off = cfg.get('offset', 0)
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
            prev = ud / f'seg{j - 1}' / f"ckpt_r{cfg['seg']}.pt" if j > 0 else cfg.get('init')
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(cfg['seg']), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(cfg['seed'] + 10000 * (j + off // cfg['seg'])), TB_INIT_CKPT=str(prev) if prev else '')
            cmd = [D.G.PYTHON, '-X', 'utf8', '-u', str(D.HERE / 'tb_resume.py'), '-data', 'TB_C24v2', '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(D.K), '-nc', '151', '-gr', str(cfg['seg']), '-eg', '20', '-lbs', '64', '-lr', str(cfg['lr']), '-ls', str(cfg['ls']), '-go', f'diag_{unit}_seg{j}']
            with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                p = subprocess.Popen(cmd, env=env, cwd=str(D.HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=D.G.NOWIN)
                pidf.write_text(str(p.pid))
                p.wait()
            if not ck.exists():
                print(f'{unit} segment {j} segment did not produce checkpoint (exit code {p.returncode})', flush=True)
                return 1
        if not any((m.get('round') == off + (j + 1) * cfg['seg'] for m in mets)):
            mets.append(dict(round=off + (j + 1) * cfg['seg'], **eval_ckpt(ck)))
            D.write_json(ud / 'metrics.json', dict(unit=unit, cfg=cfg, metrics=mets, updated=D.now()))
        D.write_json(ud / 'progress.json', dict(done=j + 1, total=nseg, updated=D.now()))
    (ud / 'DONE').write_text(D.now(), encoding='utf-8')
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
