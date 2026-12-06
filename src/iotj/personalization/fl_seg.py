from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import subprocess
import time
from pathlib import Path
import mv_common as M
from mv_common import D, G
SEG, ROUNDS, LR = (80, 480, 0.05)

def train(data, ncl, nc, ud, tag, seed, prog):
    ud = Path(ud)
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
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(SEG), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '', TB_MOMENTUM='0', TB_MOM_INIT='', TB_LOCAL_LA='0')
            cmd = [G.PYTHON, '-X', 'utf8', '-u', str(M.HERE / 'tb_wrap.py'), '-data', data, '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(ncl), '-nc', str(nc), '-gr', str(SEG), '-eg', '20', '-lbs', '64', '-lr', str(LR), '-ls', '1', '-go', f'mv_{tag}_seg{j}']
            with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                q = subprocess.Popen(cmd, env=env, cwd=str(M.HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=G.NOWIN)
                pidf.write_text(str(q.pid))
                q.wait()
            if not ck.exists():
                print(f'{tag} segment {j} segment did not produce checkpoint (exit code {q.returncode})', flush=True)
                return None
        prev = ck
        M.write_json(prog, dict(done=j + 1, total=nseg, updated=M.now()))
    return prev
