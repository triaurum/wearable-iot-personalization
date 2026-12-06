from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import subprocess
import sys
import time
import mv_common as M
from mv_common import D, G
SEG, ROUNDS, LR = (80, 480, 0.05)

def main(seed):
    done = M.RES / 'bn' / f's{seed}.done.json'
    if done.exists() and (M.STORE / 'bn/train' / f's{seed}' / 'seg5/ckpt_r80.pt').is_file():
        return 0
    ud = M.STORE / 'bn' / 'train' / f's{seed}'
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
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(SEG), TB_CKPT_CLIENTS=str(SEG), PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '')
            cmd = [G.PYTHON, '-X', 'utf8', '-u', str(M.HERE / 'bn_wrap.py'), '-data', 'TB_C24v2', '-m', 'TBResNet1DBN', '-algo', 'FedBN', '-ncl', str(D.K), '-nc', '151', '-gr', str(SEG), '-eg', '20', '-lbs', '64', '-lr', str(LR), '-ls', '1', '-go', f'mv_bn{seed}_seg{j}']
            with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                q = subprocess.Popen(cmd, env=env, cwd=str(M.HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=G.NOWIN)
                pidf.write_text(str(q.pid))
                q.wait()
            if q.returncode or not ck.is_file():
                print(f'FedBN Seed {seed} segment {j} segment did not produce checkpoint (exit code {q.returncode})', flush=True)
                return 1
        prev = ck
        M.write_json(M.RES / 'bn' / f's{seed}.progress.json', dict(done=j + 1, total=nseg, updated=M.now()))
    M.write_json(done, dict(seed=seed, ckpt=str(prev), finished=M.now()))
    return 0
if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1])))
