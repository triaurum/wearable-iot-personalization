from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
import subprocess
import sys
import time
from pathlib import Path
HERE = _REPO / 'src/iotj/extrasensory'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/baselines'))
sys.path.insert(0, str(_REPO / 'src/iotj/personalization'))
import mv_common as M
import train_unit as TU
TB = 'TB_ESsp'
TU.TB['ESsp'] = TB
TU.NSEG['ESsp'] = 6
STORE = Path(_iotj_path('derived/essp'))
RES = _REPO / 'results/extrasensory/results/units'
WRAPPER = TU.FIX / 'tb_resume.py'

def model_path(seed):
    return STORE / 'models' / f'seed{seed}' / 'G_sbn.pt'

def main(seed):
    done = RES / f'essp_s{seed}.done.json'
    if done.exists():
        return 0
    R, ncl, nc, n, seg, eg = TU.seg_plan('ESsp')
    assert (R, ncl, n, seg, eg) == (480, 4, 6, 80, 40), (R, ncl, n, seg, eg)
    root = STORE / 'train' / f'seed{seed}'
    t0 = time.time()
    prev = None
    for j in range(n):
        sd = root / f'seg{j}'
        sd.mkdir(parents=True, exist_ok=True)
        ck, pidf, sdone = (sd / f'ckpt_r{seg}.pt', sd / 'pid.txt', sd / 'seg_done.json')
        if sdone.exists():
            prev = ck
            continue
        if not ck.exists() and M.D.proc_alive(pidf):
            while M.D.proc_alive(pidf) and (not ck.exists()):
                time.sleep(10)
            time.sleep(5)
        if not ck.exists():
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(seg), TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            cmd = [M.G.PYTHON, '-X', 'utf8', '-u', str(WRAPPER), '-data', TB, '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(ncl), '-nc', str(nc), '-gr', str(seg), '-eg', str(eg), '-lbs', str(TU.BS), '-lr', str(TU.LR), '-ls', str(TU.LS), '-go', f'essp_s{seed}_seg{j}']
            for attempt in range(3):
                with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                    f.write(f"\n==== {M.now()} launching {' '.join(cmd[3:])}\n")
                    f.flush()
                    p = subprocess.Popen(cmd, env=env, cwd=str(WRAPPER.parent), stdout=f, stderr=subprocess.STDOUT, creationflags=M.G.NOWIN)
                    pidf.write_text(str(p.pid))
                    p.wait()
                if ck.exists():
                    break
                print(f'{M.now()} Seed {seed} segment {j} attempt {attempt + 1} did not produce checkpoint (exit code {p.returncode})', flush=True)
                time.sleep(60)
            if not ck.exists():
                return 1
        M.write_json(sdone, dict(seg=j, finished=M.now()))
        prev = ck
        M.write_json(RES / f'essp_s{seed}.progress.json', dict(done=j + 1, total=n + 1, updated=M.now()))
    dst = model_path(seed)
    if not dst.exists():
        TU.post('ESsp', seed, prev, dst)
    M.write_json(RES / f'essp_s{seed}.progress.json', dict(done=n + 1, total=n + 1, updated=M.now()))
    M.write_json(done, dict(seed=seed, ckpt=str(prev), model=str(dst), seconds=round(time.time() - t0), finished=M.now()))
    return 0
if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1])))
