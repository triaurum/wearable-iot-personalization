from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
HERE = _REPO / 'src/iotj/paaws'
EXP = _REPO / 'src/iotj'
sys.path.insert(0, str(_REPO / 'src/iotj/personalization'))
sys.path.insert(0, str(HERE))
import numpy as np
import mv_common as M
import fl_seg as FS
import paawsfl_common as PC
STORE = Path(_iotj_path('derived/paawsfl'))

def names(variant, seed, fold):
    tag = f'{variant}_s{seed}' + (f'_f{fold}' if fold is not None else '')
    data = 'TB_PAAWSFL' if fold is None else f'TB_PAAWSFL_f{fold}'
    sub = Path(variant) / f'seed{seed}' / (f'fold{fold}' if fold is not None else '')
    return (tag, data, sub)

def vis_pool(users, cap=0):
    Xs, Ys, Us, maj = ([], [], [], [])
    for i, u in enumerate(users):
        z, s = (np.load(PC.UNI / f'{u}.npz'), np.load(PC.SPL / f'{u}.npz'))
        v = np.where(s['part'] == 2)[0]
        if cap and len(v) > cap:
            v = v[np.linspace(0, len(v) - 1, cap).round().astype(int)]
        Xs.append(np.ascontiguousarray(z['X'][v].transpose(0, 2, 1)[:, :, None, :]).astype(np.float32))
        Ys.append(s['yk'][v].astype(np.int64))
        Us.append(np.full(len(v), i))
        maj.append(int(np.bincount(s['yk'][s['part'] == 0], minlength=PC.K).argmax()))
    return (np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Us), np.array(maj))

def metrics(pred, y, user, maj):
    from sklearn.metrics import cohen_kappa_score
    n_u = len(maj)
    cnt = np.bincount(user, minlength=n_u).astype(float)
    pu = np.bincount(user, weights=(pred == y).astype(float), minlength=n_u) / cnt
    pm = np.bincount(user, weights=(y == maj[user]).astype(float), minlength=n_u) / cnt
    rec = [float((pred[y == c] == c).mean()) if (y == c).any() else float('nan') for c in range(PC.K)]
    return dict(kappa=float(cohen_kappa_score(y, pred)), acc=100 * float((pred == y).mean()), bacc=100 * float(np.nanmean(rec)), acc_person=100 * float(pu.mean()), s1_frac=float((pu > pm).mean()), s1_gain=100 * float((pu - pm).mean()), recall=[round(r, 4) for r in rec], share=[round(float((pred == c).mean()), 4) for c in range(PC.K)])

def post(ck, data, users_eval, export, out_json, seed, device='cuda', trial_options=None):
    import torch
    import ccvr as CV
    from fed_unit2 import set_stats
    sys.path.insert(0, str(_REPO / 'src/iotj/testbed/evaluation'))
    import eval_models as EM
    meta = json.loads((_DATA / 'clients' / data / 'clients.json').read_text(encoding='utf-8'))
    cl = []
    for c in meta['clients']:
        d = np.load(_DATA / 'clients' / data / 'train' / f"{c['cid']}.npz", allow_pickle=True)['data'].tolist()
        cl.append((d['x'].astype(np.float32), d['y'].astype(np.int64)))
    trial_options = trial_options or {}
    Xv, yv, uv, maj = vis_pool(users_eval, trial_options.get('max_samples', 0))
    EM.DEV = device

    def ev(net):
        net.eval()
        p = []
        with torch.no_grad():
            for i in range(0, len(Xv), 2048):
                p.append(net(torch.from_numpy(Xv[i:i + 2048]).to(device)).argmax(1).cpu().numpy())
        return metrics(np.concatenate(p), yv, uv, maj)
    st = torch.load(ck, map_location='cpu', weights_only=False)
    net = EM._net(st['global_model'], PC.K).to(device)
    r = dict(ckpt=str(ck), data=data, users_eval=list(users_eval), n_vis=int(len(yv)))
    r.update(device=device, trial_options=trial_options)
    r['a'] = ev(net)
    set_stats(net, np.concatenate([x for x, _ in cl]))
    r['b'] = ev(net)
    stats = [CV.client_stats(net.base, x, y, PC.K, dev=device) for x, y in cl]
    old_nvirt = CV.N_VIRT
    try:
        CV.N_VIRT = trial_options.get('virtual_samples', old_nvirt)
        net.head.load_state_dict(CV.refit_last(net.head, stats, seed=seed, dev=device).state_dict())
    finally:
        CV.N_VIRT = old_nvirt
    r['e'] = ev(net)
    r['finished'] = M.now()
    export = Path(export)
    export.parent.mkdir(parents=True, exist_ok=True)
    tmp = export.with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp)
    os.replace(tmp, export)
    M.write_json(out_json, r)
    return r

def trial_data(data, cap):
    """Create a separately named bounded client dataset; preserve source arrays."""
    src = _DATA / 'clients' / data
    target = data + f'_trial_cap{cap}'
    out = _DATA / 'clients' / target
    meta = json.loads((src / 'clients.json').read_text(encoding='utf-8'))
    for client in meta['clients']:
        for part in ('train', 'test'):
            z = np.load(src / part / f"{client['cid']}.npz", allow_pickle=True)['data'].tolist()
            ids = np.arange(len(z['y']))
            if len(ids) > cap:
                ids = ids[np.linspace(0, len(ids) - 1, cap).round().astype(int)]
            (out / part).mkdir(parents=True, exist_ok=True)
            np.savez(out / part / f"{client['cid']}.npz", data={k: v[ids] for k, v in z.items()})
            client[f'n_{part}'] = int(len(ids))
    meta.update(name=target, trial=True, source_dataset=data, max_samples_per_client=cap, purpose='workflow validation only')
    M.write_json(out / 'clients.json', meta)
    return target


def train_trial(data, nc, ud, seed, device='cuda'):
    ud.mkdir(parents=True, exist_ok=True)
    ck = ud / 'ckpt_r2.pt'
    if ck.exists():
        return ck
    env = dict(os.environ, TB_OUT=str(ud), TB_CKPT='2', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', TB_SEED=str(seed), TB_INIT_CKPT='', TB_MOMENTUM='0', TB_MOM_INIT='', TB_LOCAL_LA='0')
    cmd = [M.G.PYTHON, '-X', 'utf8', '-u', str(M.HERE / 'tb_wrap.py'), '-data', data, '-m', 'TBResNet1D', '-algo', 'FedAvg', '-ncl', str(PC.K), '-nc', str(nc), '-gr', '2', '-eg', '1', '-lbs', '64', '-lr', str(FS.LR), '-ls', '1', '-dev', device, '-go', 'paawsfl_trial']
    t0 = time.time()
    with open(ud / 'log.txt', 'a', encoding='utf-8') as f:
        q = subprocess.Popen(cmd, env=env, cwd=str(M.HERE), stdout=f, stderr=subprocess.STDOUT, creationflags=M.G.NOWIN)
        q.wait()
    (ud / 'seconds.txt').write_text(f'{time.time() - t0:.1f}', encoding='utf-8')
    return ck if q.returncode == 0 and ck.exists() else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=('fl', 'ffl'))
    ap.add_argument('seed', type=int)
    ap.add_argument('fold', type=int, nargs='?')
    ap.add_argument('--trial', action='store_true', help='two-round workflow validation, saved separately from full training')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--trial-max-samples', type=int, default=0, help='cap each client and visible pool in trial mode only')
    ap.add_argument('--trial-virtual-samples', type=int, default=200000, help='CCVR virtual sample count in trial mode only')
    a = ap.parse_args()
    if a.variant == 'ffl' and a.fold is None:
        ap.error('ffl requires a fold')
    if not a.trial and (a.trial_max_samples or a.trial_virtual_samples != 200000 or a.device != 'cuda'):
        ap.error('CPU and bounded sample options require --trial')
    if a.trial_max_samples and a.trial_max_samples < 64:
        ap.error('--trial-max-samples must be at least 64')
    if a.trial_virtual_samples < PC.K * 2:
        ap.error('--trial-virtual-samples must be at least twice the class count')
    variant, seed, fold = a.variant, a.seed, a.fold if a.variant == 'ffl' else None
    sm = json.loads((PC.SPL / 'split_meta.json').read_text(encoding='utf-8'))
    tag, data, sub = names(variant, seed, fold)
    if a.trial and a.trial_max_samples:
        data = trial_data(data, a.trial_max_samples)
    if a.trial:
        tag += f'_cap{a.trial_max_samples}_virt{a.trial_virtual_samples}_{a.device}'
    users_eval = sm['eval_users'] if fold is None else sm['folds'][fold]
    nc = len(json.loads((_DATA / 'clients' / data / 'clients.json').read_text(encoding='utf-8'))['clients'])
    res_dir = _REPO / 'results/paaws/trial/train' if a.trial else _REPO / 'results/paaws/results/train'
    done = res_dir / f'{tag}.done.json'
    if done.exists():
        return 0
    if a.trial:
        ck = train_trial(data, nc, STORE / 'trial' / tag, seed, a.device)
    else:
        ck = FS.train(data, PC.K, nc, STORE / 'train' / sub, f'paawsfl_{tag}', seed, res_dir / f'{tag}.progress.json')
    if ck is None:
        print(f'{tag} training did not produce checkpoint', flush=True)
        return 1
    export = STORE / 'trial' / tag / 'G_sbn.pt' if a.trial else STORE / 'models' / sub / 'G_sbn.pt'
    out_json = res_dir / f'{tag}.json'
    if not (out_json.exists() and export.exists()):
        options = dict(rounds=2, local_steps=1, max_samples=a.trial_max_samples, virtual_samples=a.trial_virtual_samples, purpose='workflow validation only') if a.trial else None
        post(ck, data, users_eval, export, out_json, seed, a.device, options)
    r = M.read_json(out_json)
    M.write_json(done, dict(tag=tag, variant=variant, seed=seed, fold=fold, trial=a.trial, trial_options=r.get('trial_options', {}), export=str(export), finished=M.now(), e={k: r['e'][k] for k in ('kappa', 'acc', 'bacc', 's1_frac', 's1_gain', 'acc_person')}))
    print(f'{tag} Completed', flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
