from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/testbed/evaluation'
SYS = _REPO / 'vendor/pfllib/system'
DSET = _DATA / 'clients'
OUT = _REPO / 'src/iotj/testbed/results/training'
BUDGET, R_MAX, EG, BS = (9000, 2000, 10, 64)
DATASETS = ['TB_CAPTURE24', 'TB_ExtraSensory', 'TB_WISDM', 'TB_RealWorld', 'TB_HHAR', 'TB_PAMAP2', 'TB_REALDISP']
GPU_SETS = {'TB_CAPTURE24', 'TB_ExtraSensory', 'TB_WISDM'}
ALGOS = ['FedAvg', 'FedPer', 'FedRep', 'FedBABU', 'FedROD', 'Ditto', 'APFL', 'FedALA', 'Local', 'FedBN', 'FedAMP']
MODEL = {'FedBN': 'TBResNet1DBN'}
EXTRA = {'Ditto': ['-mu', '1'], 'APFL': ['-al', '0.5']}
SEEDS = [0, 1, 2]

def rounds(ds):
    c = json.loads((DSET / ds / 'clients.json').read_text(encoding='utf-8'))
    med = float(np.median([x['n_train'] // BS for x in c['clients']]))
    r = min(R_MAX, math.ceil(BUDGET / max(med, 1)))
    return (int(math.ceil(r / EG) * EG), c['num_classes'], c['num_clients'])

def jobs():
    out = []
    for ds in DATASETS:
        R, ncl, nc = rounds(ds)
        ck = sorted({int(round(k * R / 10 / EG)) * EG for k in range(11)})
        ckc = sorted({int(round(k * R / 10 / EG)) * EG for k in range(5, 11)})
        for seed in SEEDS:
            for a in ALGOS:
                d = OUT / ds / a / f'seed{seed}'
                cmd = [sys.executable, '-X', 'utf8', 'tb_main.py', '-data', ds, '-m', MODEL.get(a, 'TBResNet1D'), '-algo', a, '-ncl', str(ncl), '-nc', str(nc), '-gr', str(R), '-eg', str(EG), '-lbs', str(BS), '-go', f'seed{seed}'] + EXTRA.get(a, [])
                env = dict(os.environ, TB_OUT=str(d), TB_CKPT=','.join(map(str, ck)), TB_CKPT_CLIENTS=','.join(map(str, ckc)), TB_FP16='1', TB_SEED=str(seed), PYTHONIOENCODING='utf-8')
                out.append(dict(name=f'{ds}/{a}/seed{seed}', dir=d, cmd=cmd, env=env, last=R, pool='gpu' if ds in GPU_SETS else 'cpu'))
    return out

def done(j):
    log = j['dir'] / 'log.txt'
    return log.is_file() and 'All done' in log.read_text(encoding='utf-8', errors='ignore') and (j['dir'] / f"ckpt_r{j['last']}.pt").is_file()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=2)
    ap.add_argument('--cpu', type=int, default=6)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--only', default='')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    J = [j for j in jobs() if not a.only or j['name'].split('/')[0] in a.only.split(',')]
    todo = [j for j in J if not done(j)]
    print(f"Total:  {len(J)} training jobs, completed {len(J) - len(todo)}, pending {len(todo)} (GPU pool {sum((j['pool'] == 'gpu' for j in todo))}, CPU pool {sum((j['pool'] == 'cpu' for j in todo))})", flush=True)
    for j in todo:
        if j['pool'] == 'cpu':
            j['cmd'] += ['-dev', 'cpu']
            j['env'].update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), CUDA_VISIBLE_DEVICES='')
    if a.dry:
        for j in todo[:3] + [j for j in todo if j['pool'] == 'cpu'][:2]:
            print(j['pool'], j['name'], ' '.join(j['cmd'][3:]), j['env']['TB_CKPT'], '|', j['env']['TB_CKPT_CLIENTS'])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    prog = _REPO / 'results/testbed/results/training/summary.csv'
    new = not prog.is_file()
    f = prog.open('a', newline='', encoding='utf-8-sig')
    w = csv.writer(f)
    if new:
        w.writerow(['name', 'pool', 'start', 'end', 'seconds', 'status'])
    limit = {'gpu': a.gpu, 'cpu': a.cpu}
    running = []
    while todo or running:
        for pool in ('gpu', 'cpu'):
            while sum((r['pool'] == pool for r in running)) < limit[pool]:
                nxt = next((j for j in todo if j['pool'] == pool), None)
                if nxt is None:
                    break
                todo.remove(nxt)
                j = nxt
                j['dir'].mkdir(parents=True, exist_ok=True)
                j['log'] = open(j['dir'] / 'log.txt', 'w', encoding='utf-8')
                j['p'] = subprocess.Popen(j['cmd'], cwd=SYS, env=j['env'], stdout=j['log'], stderr=subprocess.STDOUT)
                j['t0'] = time.time()
                running.append(j)
                print(f"{time.strftime('%H:%M:%S')} started [{pool}] {j['name']}", flush=True)
        time.sleep(5)
        for j in [j for j in running if j['p'].poll() is not None]:
            running.remove(j)
            j['log'].close()
            st = 'ok' if j['p'].returncode == 0 and done(j) else f"failed (exit {j['p'].returncode})"
            dt = time.time() - j['t0']
            w.writerow([j['name'], j['pool'], time.strftime('%m-%d %H:%M:%S', time.localtime(j['t0'])), time.strftime('%m-%d %H:%M:%S'), round(dt), st])
            f.flush()
            print(f"{time.strftime('%H:%M:%S')} finished [{j['pool']}] {j['name']}  {dt / 60:.1f} min  {st}", flush=True)
    f.close()
if __name__ == '__main__':
    main()
