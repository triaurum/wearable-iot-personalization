from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/baselines'
EXP = _REPO / 'src/iotj'
FIX = _REPO / 'src/iotj/calibration'
sys.path.insert(0, str(_REPO / 'src/iotj/utilities'))
sys.path.insert(0, str(_REPO / 'src/iotj/testbed/evaluation'))
import runtime_support as G
import run_training as RT
PFL_DS = _DATA / 'clients'
STORE = Path(_iotj_path('derived'))
LR, LS, BS = (0.05, 1, 64)
SCRIPTED = ['WISDM', 'HHAR', 'PAMAP2', 'RealWorld', 'REALDISP']
TB = {'CAPTURE-24': 'TB_C24v2', 'ExtraSensory': 'TB_ESv2', **{n: f'TB_{n}' for n in SCRIPTED}}
NSEG = {'CAPTURE-24': 6, 'ExtraSensory': 6, **{n: 10 for n in SCRIPTED}}
EXTRA = {'Ditto': ['-mu', '1']}

def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')

def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    os.replace(tmp, p)

def safe(unit):
    return unit.replace(':', '_')

def seg_plan(name):
    R, ncl, nc = RT.rounds(TB[name])
    n = NSEG[name]
    assert R % n == 0, (name, R, n)
    seg = R // n
    eg = 40 if seg % 40 == 0 else seg
    return (R, ncl, nc, n, seg, eg)

def run_segments(unit, algo, name, seed, root, wrapper):
    R, ncl, nc, n, seg, eg = seg_plan(name)
    for j in range(n):
        sd = root / f'seg{j}'
        sd.mkdir(parents=True, exist_ok=True)
        if (sd / 'seg_done.json').exists() and (sd / f'ckpt_r{seg}.pt').is_file():
            continue
        prev = root / f'seg{j - 1}' / f'ckpt_r{seg}.pt' if j > 0 else None
        env = dict(os.environ, TB_OUT=str(sd), TB_CKPT=str(seg), TB_SEED=str(seed + 10000 * j), TB_INIT_CKPT=str(prev) if prev else '', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        if algo != 'FedAvg':
            env.update(TB_CKPT_CLIENTS=str(seg), TB_FP16='0')
        cmd = [G.PYTHON, '-X', 'utf8', '-u', str(wrapper), '-data', TB[name], '-m', 'TBResNet1D', '-algo', algo, '-ncl', str(ncl), '-nc', str(nc), '-gr', str(seg), '-eg', str(eg), '-lbs', str(BS), '-lr', str(LR), '-ls', str(LS), '-go', f'sv_{safe(unit)}_seg{j}'] + EXTRA.get(algo, [])
        t0 = time.time()
        with open(sd / 'log.txt', 'a', encoding='utf-8') as f:
            f.write(f"\n==== {now()} launching {' '.join(cmd[3:])}\n")
            f.flush()
            p = subprocess.Popen(cmd, env=env, cwd=str(wrapper.parent), stdout=f, stderr=subprocess.STDOUT, creationflags=G.NOWIN)
            (sd / 'pid.txt').write_text(str(p.pid))
            rc = p.wait()
        need = [sd / f'ckpt_r{seg}.pt'] + ([sd / f'ckpt_r{seg}_ala.pt'] if algo == 'FedALA' else [])
        if rc != 0 or not all((x.is_file() for x in need)):
            print(f'{unit} segment {j} segment failed (exit code {rc})', flush=True)
            return None
        write_json(sd / 'seg_done.json', dict(unit=unit, seg=j, rounds=seg, seconds=round(time.time() - t0), finished=now()))
        write_json(_REPO / 'results/baselines/units' / f'{safe(unit)}.progress.json', dict(done=j + 1, total=n, updated=now()))
    return root / f'seg{n - 1}' / f'ckpt_r{seg}.pt'

def client_data(name):
    meta = json.loads((PFL_DS / TB[name] / 'clients.json').read_text(encoding='utf-8'))
    out = []
    for c in meta['clients']:
        d = np.load(PFL_DS / TB[name] / 'train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()
        out.append((np.ascontiguousarray(d['x']).astype(np.float32), np.asarray(d['y']).astype(np.int64)))
    return out

def post(name, seed, ck, dst):
    import torch
    sys.path.insert(0, str(FIX))
    sys.path.insert(0, str(_REPO / 'src/iotj/calibration/ccvr'))
    import ccvr as CV
    from fed_unit2 import set_stats
    import eval_models as EM
    _, ncl, *_ = seg_plan(name)
    st = torch.load(ck, map_location='cpu', weights_only=False)
    net = EM._net(st['global_model'], ncl).to('cuda')
    cl = client_data(name)
    set_stats(net, np.concatenate([x for x, _ in cl]))
    stats = [CV.client_stats(net.base, x, y, ncl) for x, y in cl]
    net.head.load_state_dict(CV.refit_last(net.head, stats, seed=seed).state_dict())
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name('G_sbn.tmp')
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp)
    os.replace(tmp, dst)

def gsbn_path(name, seed):
    base = _REPO / 'results/baselines' / ('models' if name in ('CAPTURE-24', 'ExtraSensory') else 'models_scripted')
    return base / f'seed{seed}' / name / 'G_sbn.pt'

def es_vis():
    sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
    import common as C
    import infer_v2 as IV
    users = sorted(C.read_json(C.SPL / 'ExtraSensory' / 'split_meta.json')['eval_users'])
    X, Y, U, MAJ = ([], [], [], [])
    for i, u in enumerate(users):
        Xa, y, t, day, P = IV.load_user('ExtraSensory', u)
        ids = P['vis_src']
        X.append(IV.to_in(Xa[ids]))
        Y.append(y[ids])
        U.append(np.full(len(ids), i))
        MAJ.append(int(np.bincount(y[P['tr']], minlength=4).argmax()))
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(U), np.array(MAJ))

def metrics(pred, y, user, maj, k=4):
    from sklearn.metrics import cohen_kappa_score
    n_u = len(maj)
    cnt = np.bincount(user, minlength=n_u).astype(float)
    ok = cnt > 0
    pu = np.bincount(user, weights=(pred == y).astype(float), minlength=n_u)[ok] / cnt[ok]
    pm = np.bincount(user, weights=(y == maj[user]).astype(float), minlength=n_u)[ok] / cnt[ok]
    rec = [float((pred[y == c] == c).mean()) for c in range(k) if (y == c).any()]
    return dict(kappa=float(cohen_kappa_score(y, pred)), acc=100 * float((pred == y).mean()), bacc=100 * float(np.mean(rec)), s1_frac=float((pu > pm).mean()), s1_gain=100 * float((pu - pm).mean()), n_users=int(ok.sum()))

def central_es(unit):
    import torch
    import torch.nn as nn
    sys.path.insert(0, str(_REPO / 'vendor/pfllib/system'))
    from flcore.trainmodel.tb_models import TBResNet1D
    ud = STORE / 'central_es'
    ud.mkdir(parents=True, exist_ok=True)
    cl = client_data('ExtraSensory')
    X = np.concatenate([x for x, _ in cl])
    Y = np.concatenate([y for _, y in cl])
    vx, vy, vu, vmaj = es_vis()
    torch.manual_seed(0)
    net = TBResNet1D(num_classes=4).to('cuda')
    opt = torch.optim.SGD(net.parameters(), lr=0.005)
    lossf = nn.CrossEntropyLoss()
    ck, hist = (ud / 'last.pt', [])
    ep0 = 0
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        net.load_state_dict(st['net'])
        ep0, hist = (st['epoch'], st['hist'])
    Xg, Yg = (torch.from_numpy(X).to('cuda'), torch.from_numpy(Y).to('cuda'))

    def evaluate():
        net.eval()
        with torch.no_grad():
            pr = np.concatenate([net(torch.from_numpy(vx[i:i + 2048]).to('cuda')).argmax(1).cpu().numpy() for i in range(0, len(vx), 2048)])
        net.train()
        return metrics(pr, vy, vu, vmaj)
    for ep in range(ep0, 40):
        perm = np.random.default_rng(1000 + ep).permutation(len(X))
        net.train()
        for i in range(0, len(perm), BS):
            b = torch.from_numpy(perm[i:i + BS]).to('cuda')
            opt.zero_grad()
            lossf(net(Xg[b]), Yg[b]).backward()
            opt.step()
        if (ep + 1) % 5 == 0:
            hist.append(dict(epoch=ep + 1, **evaluate()))
        tmp = ud / 'last.tmp'
        torch.save(dict(net=net.state_dict(), epoch=ep + 1, hist=hist), tmp)
        os.replace(tmp, ck)
        write_json(_REPO / 'results/baselines/units' / f'{safe(unit)}.progress.json', dict(done=ep + 1, total=40, updated=now()))
    write_json(_REPO / 'results/baselines/results/central_es.json', dict(hist=hist, final=hist[-1], finished=now()))
    return True

def main(unit):
    done = _REPO / 'results/baselines/units' / f'{safe(unit)}.done.json'
    kind, *rest = unit.split(':')
    if kind == 'pfl':
        expected = STORE / 'train_algos' / rest[0] / TB['CAPTURE-24'] / f'seed{rest[1]}' / 'ckpt_r480.pt'
    elif kind == 'fed':
        expected = gsbn_path(rest[0], int(rest[1]))
    elif kind == 'central':
        expected = STORE / 'central_es/last.pt'
    else:
        raise ValueError(unit)
    if done.exists() and expected.is_file():
        return 0
    t0 = time.time()
    if kind == 'central':
        ok = central_es(unit)
    elif kind == 'pfl':
        algo, seed = (rest[0], int(rest[1]))
        root = STORE / 'train_algos' / algo / TB['CAPTURE-24'] / f'seed{seed}'
        last = run_segments(unit, algo, 'CAPTURE-24', seed, root, _REPO / 'src/iotj/baselines/pfl_resume.py')
        ok = last is not None
        if ok:
            final = root / f"ckpt_r{RT.rounds(TB['CAPTURE-24'])[0]}.pt"
            if not final.exists():
                tmp = final.with_suffix('.tmp')
                shutil.copyfile(last, tmp)
                os.replace(tmp, final)
    elif kind == 'fed':
        name, seed = (rest[0], int(rest[1]))
        root = STORE / 'train_fedavg' / TB[name] / f'seed{seed}'
        last = run_segments(unit, 'FedAvg', name, seed, root, _REPO / 'src/iotj/calibration/tb_resume.py')
        ok = last is not None
        if ok and (not gsbn_path(name, seed).exists()):
            post(name, seed, last, gsbn_path(name, seed))
    else:
        raise ValueError(unit)
    if not ok or not expected.is_file():
        return 1
    write_json(done, dict(unit=unit, seconds=round(time.time() - t0), finished=now()))
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
