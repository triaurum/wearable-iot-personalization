from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
import subprocess
import sys
import time
from pathlib import Path
HERE = _REPO / 'src/iotj/candidates'
MAIN = _REPO / 'src/iotj/personalization'
sys.path.insert(0, str(MAIN))
import mv_common as M
from mv_common import D, G
TB = {'CAPTURE-24': ('TB_C24v2', 6, 151), 'ExtraSensory': ('TB_ESv2', 4, 60)}
SMOKE = os.environ.get('BL_SMOKE') == '1'
STORE = Path(_iotj_path('derived/final')) / ('_smoke' if SMOKE else 'train')
EXTRA = {'FedBABU': ['-fte', '0'], 'Ditto': ['-mu', '1']}

def tag(algo, ds, seed, lr):
    return f"bl_{algo.replace('-', '')}_{('C24' if ds == 'CAPTURE-24' else 'ES')}_s{seed}" + ('' if lr == 0.05 else f'_lr{lr}')

def root(algo, ds, seed, lr):
    return STORE / algo / TB[ds][0] / f'lr{lr}' / f'seed{seed}'

def main(algo, ds, seed, lr=0.05, total=480):
    seg, eg = (2, 2) if SMOKE else (40, 40)
    total = 4 if SMOKE else total
    name = tag(algo, ds, seed, lr)
    rd = _REPO / 'results/candidates/results' / ('bl_smoke' if SMOKE else 'bl')
    done = rd / f'{name}.done.json'
    if done.exists() and (not SMOKE):
        return 0
    wrapper = M.EXP / 'baselines' / 'pfl_resume.py' if algo in ('Ditto', 'FedROD', 'FedALA') else _REPO / 'src/iotj/candidates/bl_wrap.py'
    ud = root(algo, ds, seed, lr)
    ud.mkdir(parents=True, exist_ok=True)
    tb, ncl, nc = TB[ds]
    nseg = total // seg
    prev = None
    t0 = time.time()
    for j in range(nseg):
        sd = ud / f'seg{j}'
        sd.mkdir(exist_ok=True)
        ck, pidf, sdone = (sd / f'ckpt_r{seg}.pt', sd / 'pid.txt', sd / 'seg_done.json')
        if sdone.exists():
            prev = ck
            continue
        if not ck.exists() and D.proc_alive(pidf):
            while D.proc_alive(pidf) and (not ck.exists()):
                time.sleep(10)
            time.sleep(5)
        if not ck.exists():
            env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(seg), TB_CKPT_CLIENTS=str(seg), TB_FP16='0', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '')
            cmd = [G.PYTHON, '-X', 'utf8', '-u', str(wrapper), '-data', tb, '-m', 'TBResNet1D', '-algo', algo, '-ncl', str(ncl), '-nc', str(nc), '-gr', str(seg), '-eg', str(eg), '-lbs', '64', '-lr', str(lr), '-ls', '1', '-go', f'fin_{name}_seg{j}'] + EXTRA.get(algo, [])
            for attempt in range(3):
                with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
                    f.write(f"\n==== {M.now()} launching {' '.join(cmd[3:])}\n")
                    f.flush()
                    q = subprocess.Popen(cmd, env=env, cwd=str(HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=G.NOWIN)
                    pidf.write_text(str(q.pid))
                    q.wait()
                if ck.exists():
                    break
                print(f'{M.now()} {name} segment {j} attempt {attempt + 1} did not produce checkpoint (exit code {q.returncode})', flush=True)
                time.sleep(60)
            if not ck.exists():
                return 1
        M.write_json(sdone, dict(seg=j, finished=M.now()))
        if prev is not None and prev.exists() and (not SMOKE):
            prev.unlink()
        prev = ck
        M.write_json(rd / f'{name}.progress.json', dict(done=j + 1, total=nseg, updated=M.now()))
    M.write_json(done, dict(algo=algo, dataset=ds, seed=seed, lr=lr, rounds=total, ckpt=str(prev), seconds=round(time.time() - t0), finished=M.now()))
    return 0
if __name__ == '__main__':
    a = sys.argv[1:]
    sys.exit(main(a[0], a[1], int(a[2]), float(a[3]) if len(a) > 3 else 0.05, int(a[4]) if len(a) > 4 else 480))
