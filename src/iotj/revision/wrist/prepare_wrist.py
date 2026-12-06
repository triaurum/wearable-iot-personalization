"""Extract wrist features for the three seeds and five held-out folds."""
from __future__ import annotations
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import time
from pathlib import Path
from iotj_paths import REPO_ROOT as ROOT, DATA_ROOT
sys.path.insert(0, str(ROOT / "src/iotj/revision"))
from reference_checks import ReferenceChecks
import numpy as np
from existing import EXP, PRIOR_JSON, read, save

STORE = DATA_ROOT / 'derived/paawsfl'
UNI = DATA_ROOT / 'processed/unified/PAAWSFL'
SPL = DATA_ROOT / 'processed/split/PAAWSFL'
SM = read(SPL / 'split_meta.json')
USERS: list[str] = SM['eval_users']


def write_npz(path: Path, **values) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp.npz')
    with temp.open('wb') as out:
        np.savez(out, **values)
    last_err: PermissionError | None = None
    for _ in range(30):
        try:
            os.replace(temp, path)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.1)
    try:
        if temp.exists():
            temp.unlink()
    except OSError:
        pass
    assert last_err is not None
    raise last_err


def npz_has_sig(path: Path, sig: str) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            return 'fingerprint' in z.files and str(z['fingerprint']) == sig
    except Exception:
        return False


def prior_record(group: str, fold: int) -> dict:
    grp = 0 if group == 'fl' else fold
    recs = [r for r in read(PRIOR_JSON) if r['dataset'] == 'PAAWSFL' and r['base'] == group and r['group'] == grp]
    assert len(recs) == 1, (group, fold)
    return recs[0]


def stage_unit(args: tuple[str, int, int, str, str]) -> dict:
    group, seed, fold, folder_str, sig = args
    folder = Path(folder_str)
    folder.mkdir(parents=True, exist_ok=True)

    meta_file = folder / 'stage_meta.json'
    if meta_file.exists():
        cached_meta = read(meta_file)
        if (
            cached_meta.get('fingerprint') == sig
            and npz_has_sig(folder / 'heads.npz', sig)
            and all(npz_has_sig(folder / f'{u}.npz', sig) for u in USERS)
        ):
            return cached_meta

    import torch
    sys.path.insert(0, str(EXP / 'testbed/evaluation'))
    sys.path.insert(0, str(EXP / 'calibration/ccvr'))
    import eval_models as em
    import ccvr

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    em.DEV = 'cuda'

    rel = Path(group) / f'seed{seed}'
    if group == 'ffl':
        rel /= f'fold{fold}'
    saved = torch.load(STORE / 'models' / rel / 'G_sbn.pt', map_location='cpu', weights_only=True)
    raw = torch.load(STORE / 'train' / rel / 'seg5' / 'ckpt_r80.pt', map_location='cpu', weights_only=False)['global_model']
    assert set(saved.keys()) == set(raw.keys()), (group, seed, fold)
    for k in saved:
        if not k.startswith('head.') and not k.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            assert torch.equal(saved[k], raw[k]), k

    model = em._net(saved, 6)
    rawhead = em._net(raw, 6).head
    trainhome = DATA_ROOT / 'clients' / ('TB_PAAWSFL' if group == 'fl' else f'TB_PAAWSFL_f{fold}')
    clients = read(trainhome / 'clients.json')['clients']
    dev = [c['user'] for c in clients]
    test = USERS if group == 'fl' else SM['folds'][fold]
    assert len(set(dev)) == len(dev)
    assert set(dev) == (set(USERS) if group == 'fl' else set(USERS) - set(test))

    heads_path = folder / 'heads.npz'
    if not npz_has_sig(heads_path, sig):
        stats = []
        for c in clients:
            with np.load(trainhome / 'train' / f'{c["cid"]}.npz', allow_pickle=True) as data:
                d = data['data'].tolist()
                stats.append(ccvr.client_stats(model.base, d['x'].astype('float32'), d['y'].astype('int64'), 6, dev='cuda'))
        full = ccvr.refit_last(rawhead, stats, seed=seed, dev='cuda')
        n = sum(v[0] for v in stats)
        s = sum(v[1] for v in stats)
        q = sum(v[2] for v in stats)
        # Retain exact pooled diagonal second moments and make off-diagonal sample covariance bitwise zero.
        mu = s / n.clamp_min(1.0)[:, None]
        cross = n[:, None, None] * (mu[:, :, None] * mu[:, None, :])
        idx = torch.arange(s.shape[1], device=s.device)
        cross[:, idx, idx] = q[:, idx, idx]
        diag = ccvr.refit_last(rawhead, [(n, s, cross)], seed=seed, dev='cuda')

        n_cpu = n.detach().cpu().numpy().astype(np.float64)
        m_c = np.floor(ccvr.N_VIRT * (n_cpu / n_cpu.sum())).astype(int)
        pr = prior_record(group, fold)
        reference_checks = ReferenceChecks()
        reference_checks.check('CCVR_virtual_counts', m_c, pr['virtual_counts'], atol=0)
        q_virt = m_c.astype(np.float64) / float(m_c.sum())
        reference_checks.check('CCVR_effective_prior', q_virt, pr['effective_sampling_prior'], atol=1e-15)
        reference_checks.write(folder / 'reference_comparisons.json')
        q_emp = n_cpu / float(n_cpu.sum())

        heads = dict(
            fingerprint=np.array(sig),
            qA=q_virt,
            qB=q_emp,
            qC=q_virt,
            train_class_counts=n_cpu,
            virtual_counts=m_c,
        )
        for k, head in [('A', model.head), ('B', rawhead), ('C', diag), ('replay', full)]:
            heads[k + 'W'] = head.weight.detach().cpu().numpy()
            heads[k + 'b'] = head.bias.detach().cpu().numpy()
        write_npz(heads_path, **heads)

    @torch.no_grad()
    def features(x: np.ndarray) -> np.ndarray:
        result = []
        for i in range(0, len(x), 2048):
            windows = np.ascontiguousarray(x[i:i + 2048].transpose(0, 2, 1)[:, :, None, :], dtype=np.float32)
            result.append(model.base(torch.from_numpy(windows).to('cuda')).float().cpu().numpy())
        out = np.concatenate(result)
        assert np.isfinite(out).all() and out.shape == (len(x), 64)
        return out

    checked_first_eval = False
    max_f_tr_err = 0.0
    for u in USERS:
        dest = folder / f'{u}.npz'
        if npz_has_sig(dest, sig):
            continue
        with np.load(SPL / f'{u}.npz') as split:
            part, y = split['part'], split['yk'].astype(int)
        if u in test:
            with np.load(STORE / 'fc' / group / f'fed{seed}' / f'{u}.npz') as fc, np.load(UNI / f'{u}.npz') as orig:
                mask = fc['ok_sc'][:, 0].astype(bool)
                ids = np.where(part == 3)[0][mask]
                assert np.array_equal(np.flatnonzero((part == 3) & orig['ok'][:, 0].astype(bool)), ids)
                assert np.array_equal(fc['t_sc'][mask], orig['t'][ids]) and np.array_equal(y[ids], fc['y_sc'][mask])
                assert np.array_equal(fc['W'], saved['head.weight'].numpy()) and np.array_equal(fc['b'], saved['head.bias'].numpy())
                if not checked_first_eval:
                    f_check = features(orig['X'][part == 0])
                    max_f_tr_err = float(np.abs(f_check - fc['F_tr']).max())
                    assert max_f_tr_err <= 1e-5, (group, seed, fold, u, max_f_tr_err)
                    checked_first_eval = True
                rw = np.load(UNI / 'targets' / f'{u}_RightWrist.npy', mmap_mode='r')[ids]
                mirror_in = np.ascontiguousarray(rw * np.array([-1.0, 1.0, 1.0], dtype=np.float32)[None, None, :])
                arrays = dict(
                    fingerprint=np.array(sig),
                    train=fc['F_tr'],
                    yt=fc['y_tr'].astype(int),
                    score_y=y[ids].astype(int),
                    left=fc['F_sc_identity'][mask],
                    right=fc['F_sc_RightWrist'][mask],
                    mirror=features(mirror_in),
                )
                assert np.array_equal(arrays['yt'], y[part == 0])
                if group == 'fl':
                    arrays.update(val=fc['F_enr'], yv=fc['y_enr'].astype(int))
                    assert np.array_equal(arrays['yv'], y[part == 1])
        else:
            with np.load(UNI / f'{u}.npz') as orig:
                x = orig['X']
                arrays = dict(
                    fingerprint=np.array(sig),
                    train=features(x[part == 0]),
                    yt=y[part == 0],
                    val=features(x[part == 1]),
                    yv=y[part == 1],
                )
        write_npz(dest, **arrays)

    torch.cuda.empty_cache()
    meta = dict(fingerprint=sig, unit=f'{group}_{seed}_{fold}', n_dev=len(dev), n_test=len(test), max_f_tr_err=max_f_tr_err)
    save(meta_file, meta)
    return meta
