"""Evaluate personal and global models on identical rotated windows."""
from __future__ import annotations
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import csv
import io
from pathlib import Path
from iotj_paths import REPO_ROOT as ROOT, DATA_ROOT
sys.path.insert(0, str(ROOT / "src/iotj/revision"))
from reference_checks import ReferenceChecks
import numpy as np
from existing import BOOT_SEED_NEW, BOOT_SEED_ORIG, EXP, HERE, ROTATION_CSV, interval, read, save

UNI_C24 = DATA_ROOT / 'processed/unified/CAPTURE-24'
SPL_C24 = DATA_ROOT / 'processed/split/CAPTURE-24'
TRAIN_ALGOS = DATA_ROOT / 'derived/train_algos'
INFER_ALGOS = DATA_ROOT / 'derived/infer'
ROT_KEYS = ('x60', 'y60', 'z60')


def load_submission_rotation_csv() -> dict[tuple[str, int], dict[str, float]]:
    raw = ROTATION_CSV.read_text(encoding='utf-8-sig')
    out = {}
    for r in csv.DictReader(io.StringIO(raw)):
        out[(r['method'], int(r['seed']))] = {
            'benefit_before': float(r['benefit_before']),
            'benefit_after': float(r['benefit_after']),
            'drop': float(r['drop']),
            'ci_lower': float(r['ci_lower']),
            'ci_upper': float(r['ci_upper']),
        }
    return out


def bal_acc(pred: np.ndarray, y: np.ndarray, k: int = 6) -> float:
    cm = np.bincount(k * y.astype(int) + pred.astype(int), minlength=k * k).reshape(k, k).astype(float)
    ny = cm.sum(1)
    ok = ny > 0
    return 100.0 * float((np.diag(cm)[ok] / ny[ok]).mean())


def summarize_three_seeds(per_seed_g_before, per_seed_g_after, per_seed_p_before, per_seed_p_after) -> dict:
    """Summarize 3 seeds x 150 users in both Table VI format (3-seed mean + seed min-max + seed-specific CIs)
    and 3-seed user-averaged paired bootstrap CI."""
    gb = np.asarray(per_seed_g_before, dtype=float)
    ga = np.asarray(per_seed_g_after, dtype=float)
    pb = np.asarray(per_seed_p_before, dtype=float)
    pa = np.asarray(per_seed_p_after, dtype=float)
    assert gb.shape == ga.shape == pb.shape == pa.shape == (3, 150)

    ben_b = pb - gb
    ben_a = pa - ga
    drop = ben_b - ben_a

    seed_rows = []
    for s in range(3):
        ci_drop = interval(drop[s], BOOT_SEED_NEW)
        ci_b = interval(ben_b[s], BOOT_SEED_NEW)
        ci_a = interval(ben_a[s], BOOT_SEED_NEW)
        seed_rows.append(dict(
            seed=s,
            global_before=float(gb[s].mean()),
            global_after=float(ga[s].mean()),
            pers_before=float(pb[s].mean()),
            pers_after=float(pa[s].mean()),
            benefit_before=ci_b[0],
            benefit_before_ci=ci_b[1:],
            benefit_after=ci_a[0],
            benefit_after_ci=ci_a[1:],
            paired_drop=ci_drop[0],
            paired_drop_ci=ci_drop[1:],
        ))

    sb = [r['benefit_before'] for r in seed_rows]
    sa = [r['benefit_after'] for r in seed_rows]
    sd = [r['paired_drop'] for r in seed_rows]
    sgb = [r['global_before'] for r in seed_rows]
    sga = [r['global_after'] for r in seed_rows]

    user_gb = gb.mean(axis=0)
    user_ga = ga.mean(axis=0)
    user_pb = pb.mean(axis=0)
    user_pa = pa.mean(axis=0)
    user_ben_b = ben_b.mean(axis=0)
    user_ben_a = ben_a.mean(axis=0)
    user_drop = drop.mean(axis=0)

    return dict(
        n_users=150,
        global_before_mean=float(np.mean(sgb)),
        global_before_seed_minmax=[float(min(sgb)), float(max(sgb))],
        global_after_mean=float(np.mean(sga)),
        global_after_seed_minmax=[float(min(sga)), float(max(sga))],
        pers_before_mean=float(user_pb.mean()),
        pers_after_mean=float(user_pa.mean()),
        benefit_before_mean=float(np.mean(sb)),
        benefit_before_seed_minmax=[float(min(sb)), float(max(sb))],
        benefit_before_user_ci_20261202=interval(user_ben_b, BOOT_SEED_NEW),
        benefit_after_mean=float(np.mean(sa)),
        benefit_after_seed_minmax=[float(min(sa)), float(max(sa))],
        benefit_after_user_ci_20261202=interval(user_ben_a, BOOT_SEED_NEW),
        paired_drop_mean=float(np.mean(sd)),
        paired_drop_seed_minmax=[float(min(sd)), float(max(sd))],
        paired_drop_user_ci_20261202=interval(user_drop, BOOT_SEED_NEW),
        paired_drop_user_ci_20261109=interval(user_drop, BOOT_SEED_ORIG),
        all_3_seed_cis_above_zero=bool(all(r['paired_drop_ci'][0] > 0 for r in seed_rows)),
        seeds=seed_rows,
    )


def infer_algo_seed(args: tuple[str, int, str]) -> dict:
    """GPU worker for one (algo, seed) where algo in ('Ditto', 'FedROD')."""
    algo, seed, sig = args
    out_path = HERE / 'r23_units' / f'{algo}_seed{seed}.json'
    if out_path.exists():
        cached = read(out_path)
        if cached.get('fingerprint') == sig:
            ReferenceChecks().enforce(cached.get('reference_comparisons', []))
            return cached

    import torch
    sys.path.insert(0, str(EXP / 'preprocessing'))
    sys.path.insert(0, str(EXP / 'testbed/evaluation'))
    import common as C0
    import eval_models as EM

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    EM.DEV = 'cuda'

    clients_meta = read(DATA_ROOT / 'clients' / 'TB_C24v2' / 'clients.json')['clients']
    cid_map = {c['user']: c['cid'] for c in clients_meta}
    users = sorted(c['user'] for c in clients_meta if c['eval'])
    assert len(users) == 150

    seed_dir = TRAIN_ALGOS / algo / 'TB_C24v2' / f'seed{seed}'
    seg5_done = read(seed_dir / 'seg5' / 'seg_done.json')
    seg5_args = read(seed_dir / 'seg5' / 'args.json')
    assert int(seg5_done['seg']) == 5 and int(seg5_done['rounds']) == 80, (algo, seed, seg5_done)
    assert int(seg5_args['seed']) == 50000 + seed, (algo, seed, seg5_args['seed'])
    argv = seg5_args['argv']
    assert argv[argv.index('-gr') + 1] == '80', (algo, seed, argv)

    ck = torch.load(seed_dir / 'ckpt_r480.pt', map_location='cpu', weights_only=False)
    assert int(ck['round']) == 80 and ck['algorithm'] == algo and ck['dataset'] == 'TB_C24v2' and int(ck['seed']) == 50000 + seed, (
        algo, seed, ck.get('round'), ck.get('algorithm'), ck.get('dataset'), ck.get('seed')
    )
    gm = ck['global_model']
    for c_state in ck['clients'].values():
        cm = c_state['model']
        for k in gm:
            if not k.endswith('num_batches_tracked'):
                assert torch.equal(gm[k], cm[k]), (algo, seed, k)

    gnet = EM._net(gm, 6)
    trans = dict(C0.transforms())

    @torch.no_grad()
    def forward_logits(model, x_win: np.ndarray, key: str) -> np.ndarray:
        w = x_win if key == 'identity' else (x_win @ trans[key].T).astype(np.float32)
        xin = np.ascontiguousarray(w.transpose(0, 2, 1)[:, :, None, :], dtype=np.float32)
        parts = []
        for i in range(0, len(xin), 2048):
            z = model(torch.from_numpy(xin[i:i + 2048]).to('cuda')).float()
            assert torch.isfinite(z).all()
            parts.append(z.cpu().numpy())
        return np.concatenate(parts, axis=0)

    g_before, g_after, p_before, p_after = [], [], [], []
    g_before_bal, g_after_bal, p_before_bal, p_after_bal = [], [], [], []
    s_common_before, s_common_after = [], []
    max_p001_logit_diff = 0.0

    for u in users:
        with np.load(INFER_ALGOS / algo / f'fed{seed}' / 'CAPTURE-24' / f'{u}.npz') as inf, \
             np.load(INFER_ALGOS / 'fedavg' / f'fed{seed}' / 'CAPTURE-24' / f'{u}.npz') as fa, \
             np.load(UNI_C24 / f'{u}.npz') as uni, \
             np.load(SPL_C24 / f'{u}.npz') as spl:
            ids = inf['idx__sc_src'].astype(int)
            y = inf['y__sc_src'].astype(int)
            assert np.array_equal(spl['yk'][ids].astype(int), y)
            assert np.array_equal(uni['t'][ids], inf['t__sc_src'])
            assert np.array_equal(fa['idx__sc_src'].astype(int), ids)
            assert np.array_equal(fa['y__sc_src'].astype(int), y)
            assert np.array_equal(fa['t__sc_src'], inf['t__sc_src'])

            x_sc = uni['X'][ids]
            if u == 'P001':
                pm = EM.personal_module(algo, ck, cid_map[u], 6)
                for k in ('identity',) + ROT_KEYS:
                    zp = forward_logits(pm, x_sc, k)
                    diff = float(np.abs(zp - inf[f'pers__sc_src__{k}']).max())
                    max_p001_logit_diff = max(max_p001_logit_diff, diff)
                    assert diff < 1e-4 and int(np.sum(zp.argmax(1) != inf[f'pers__sc_src__{k}'].argmax(1))) == 0

            acc_fn = lambda logits: 100.0 * float(np.mean(logits.argmax(1) == y))
            bacc_fn = lambda logits: bal_acc(logits.argmax(1), y, 6)

            zg_id = forward_logits(gnet, x_sc, 'identity')
            zg_rot = [forward_logits(gnet, x_sc, k) for k in ROT_KEYS]
            g_before.append(acc_fn(zg_id))
            g_after.append(float(np.mean([acc_fn(z) for z in zg_rot])))
            g_before_bal.append(bacc_fn(zg_id))
            g_after_bal.append(float(np.mean([bacc_fn(z) for z in zg_rot])))

            zp_id = inf['pers__sc_src__identity']
            zp_rot = [inf[f'pers__sc_src__{k}'] for k in ROT_KEYS]
            p_before.append(acc_fn(zp_id))
            p_after.append(float(np.mean([acc_fn(z) for z in zp_rot])))
            p_before_bal.append(bacc_fn(zp_id))
            p_after_bal.append(float(np.mean([bacc_fn(z) for z in zp_rot])))

            s_common_before.append(acc_fn(fa['S__sc_src__identity']))
            s_common_after.append(float(np.mean([acc_fn(fa[f'S__sc_src__{k}']) for k in ROT_KEYS])))

    sub_csv = load_submission_rotation_csv()
    ref = sub_csv[(algo, seed)]
    vs_common_b = float(np.mean(np.array(p_before) - np.array(s_common_before)))
    vs_common_a = float(np.mean(np.array(p_after) - np.array(s_common_after)))
    reference_checks = ReferenceChecks()
    reference_checks.check('benefit_before', vs_common_b, ref['benefit_before'])
    reference_checks.check('benefit_after', vs_common_a, ref['benefit_after'])
    reference_checks.write(HERE / 'reference_comparisons' / f'{algo}_seed{seed}.json')

    torch.cuda.empty_cache()
    payload = dict(
        fingerprint=sig,
        algo=algo,
        seed=seed,
        reference_comparisons=reference_checks.records,
        users=users,
        ckpt_meta=dict(round=int(ck['round']), seed=int(ck['seed']), seg=int(seg5_done['seg']), total_rounds=480),
        max_p001_personal_logit_diff=max_p001_logit_diff,
        g_before=g_before,
        g_after=g_after,
        p_before=p_before,
        p_after=p_after,
        g_before_bal=g_before_bal,
        g_after_bal=g_after_bal,
        p_before_bal=p_before_bal,
        p_after_bal=p_after_bal,
        s_common_before=s_common_before,
        s_common_after=s_common_after,
    )
    save(out_path, payload)
    return payload


def summarize_r23(sig: str) -> dict:
    method_results = read(ROOT / 'results/table_vi/summary.json')['methods']

    # 1. Native FedAvg only (S_a) + Head-only FT from archive a1 results
    sa_gb, sa_ga, sa_pb, sa_pa = [], [], [], []
    a1_dir = ROOT / 'results/candidates/results/a1'
    sa_users_ref = None
    for s in range(3):
        meta = read(a1_dir / f'CAPTURE-24__Sa__{s}.json')
        cells = meta['cells']
        i_s, i_p = cells.index('S'), cells.index('P')
        with np.load(a1_dir / f'CAPTURE-24__Sa__{s}.npz') as z:
            cur_users = z['users'].tolist()
            if sa_users_ref is None:
                sa_users_ref = cur_users
            assert cur_users == sa_users_ref, (s, 'user order mismatch in CAPTURE-24__Sa__')
            sa_gb.append(z['orig__m'][:, i_s, 0, 0].tolist())
            sa_pb.append(z['orig__m'][:, i_p, 0, 0].tolist())
            sa_ga.append(z['rot60__m'][:, i_s, 0, 0].tolist())
            sa_pa.append(z['rot60__m'][:, i_p, 0, 0].tolist())
    sa_summary = summarize_three_seeds(sa_gb, sa_ga, sa_pb, sa_pa)
    reference_checks = ReferenceChecks()
    reference_checks.check('Sa.global_before', sa_summary['global_before_mean'], 63.8, decimals=1)
    reference_checks.check('Sa.benefit_before', sa_summary['benefit_before_mean'], 8.9, decimals=1)
    reference_checks.check('Sa.benefit_before_seed_range', sa_summary['benefit_before_seed_minmax'], [8.5, 9.1], decimals=1)
    reference_checks.check('Sa.benefit_after', sa_summary['benefit_after_mean'], 2.9, decimals=1)
    reference_checks.check('Sa.benefit_after_seed_range', sa_summary['benefit_after_seed_minmax'], [2.4, 3.4], decimals=1)
    reference_checks.write(HERE / 'reference_comparisons' / 'Sa_summary.json')

    # 2. Common calibrated S methods (their own global model IS S)
    common_s_methods = {}
    for method, label in [('head', 'Head-only FT (main, own global = S)'),
                          ('knn', 'kNN-Per (own global = S)'),
                          ('full', 'Full FT (own global = S)')]:
        recs = method_results[method]['seeds']
        assert [row['seed'] for row in recs] == [0, 1, 2]
        b_vals = [r['benefit_before'] for r in recs]
        a_vals = [r['benefit_after'] for r in recs]
        d_vals = [r['decrease'] for r in recs]
        common_s_methods[label] = dict(
            benefit_before_mean=float(np.mean(b_vals)),
            benefit_before_seed_minmax=[float(min(b_vals)), float(max(b_vals))],
            benefit_after_mean=float(np.mean(a_vals)),
            benefit_after_seed_minmax=[float(min(a_vals)), float(max(a_vals))],
            paired_drop_mean=float(np.mean(d_vals)),
            paired_drop_seed_minmax=[float(min(d_vals)), float(max(d_vals))],
            all_3_seed_cis_above_zero=bool(all(r['ci_lower'] > 0 for r in recs)),
            seeds=recs,
        )

    # 3. Ditto and FedRoD relative to their own round-480 global models (accuracy + balanced accuracy + common S)
    algo_summaries = {}
    for algo in ('Ditto', 'FedROD'):
        units = [read(HERE / 'r23_units' / f'{algo}_seed{s}.json') for s in range(3)]
        assert all(u['fingerprint'] == sig for u in units)
        own = summarize_three_seeds(
            [u['g_before'] for u in units],
            [u['g_after'] for u in units],
            [u['p_before'] for u in units],
            [u['p_after'] for u in units],
        )
        own_bal = summarize_three_seeds(
            [u['g_before_bal'] for u in units],
            [u['g_after_bal'] for u in units],
            [u['p_before_bal'] for u in units],
            [u['p_after_bal'] for u in units],
        )
        vs_common = summarize_three_seeds(
            [u['s_common_before'] for u in units],
            [u['s_common_after'] for u in units],
            [u['p_before'] for u in units],
            [u['p_after'] for u in units],
        )
        entry = dict(
            own_global_baseline=own,
            own_global_balanced_accuracy=own_bal,
            common_calibrated_S_baseline=vs_common,
            max_p001_personal_logit_diff=max(u['max_p001_personal_logit_diff'] for u in units),
        )
        if algo == 'FedROD':
            entry['structural_note'] = (
                'FedRoD trains its generic G-head with Balanced Softmax (class-balanced loss) while its '
                'personalized P-head optimizes empirical cross-entropy; thus overall accuracy pers - S_own '
                'combines class-prior adjustment with appearance adaptation, so balanced accuracy is reported alongside.'
            )
        algo_summaries[algo] = entry

    out = dict(
        fingerprint=sig,
        common_S_own_global_methods=common_s_methods,
        common_S_methods_source='results/table_vi/summary.json',
        reference_comparisons=reference_checks.records,
        FedAvg_Sa_head_ft=sa_summary,
        Ditto=algo_summaries['Ditto'],
        FedROD=algo_summaries['FedROD'],
        structural_no_standalone_global=[
            'FedBABU, head FT (frozen random head during federated body training)',
            'FedBABU, full FT (frozen random head during federated body training)',
            'FedBN (local BatchNorm statistics kept strictly client-local)',
            'FedALA (server average serves only as adaptive local mixing source, not deployed standalone)',
            'FedPer (classifier head never aggregated on server)',
            'FedRep (classifier head never aggregated on server)',
            'LG-FedAvg (representation layers kept strictly local)',
            'Local only (no federated server model)',
        ],
    )
    save(HERE / 'r23_results.json', out)
    return out
