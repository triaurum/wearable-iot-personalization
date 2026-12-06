from __future__ import annotations
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import json
import time
from pathlib import Path
from iotj_paths import REPO_ROOT as ROOT, DATA_ROOT
sys.path.insert(0, str(ROOT / "src/iotj/revision"))
from reference_checks import ReferenceChecks
import numpy as np

HERE = ROOT / 'results/revision/wrist'
EXP = ROOT / 'src/iotj'
FIX = ROOT / 'results/decomposition'
MIR = ROOT / 'results/paired_evaluation' / 'mirror_results'
GAP_SUMMARY = ROOT / 'results/paired_evaluation' / 'gap_summary.json'
PRIOR_JSON = ROOT / 'configs/reference_priors.json'
ROTATION_CSV = ROOT / 'assets/published/personalization_rotation_losses.csv'

BOOT_SEED_NEW = 20261202
BOOT_SEED_ORIG = 20261109
N_BOOT = 2000


def read(p: Path):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save(p: Path, value) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f'{p.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    last_err: PermissionError | None = None
    for _ in range(30):
        try:
            os.replace(tmp, p)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.1)
    try:
        if tmp.exists():
            tmp.unlink()
    except OSError:
        pass
    assert last_err is not None
    raise last_err


def interval(values, seed: int = BOOT_SEED_NEW, n_boot: int = N_BOOT) -> list[float]:
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5]).tolist()
    return [float(x.mean()), float(lo), float(hi)]


def dist_summary(values, ids: list[str] | None = None, keep_participants: bool = True) -> dict:
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    q25, q50, q75 = np.percentile(x, [25, 50, 75]).tolist()
    ci = interval(x, BOOT_SEED_NEW)
    ci_orig = interval(x, BOOT_SEED_ORIG)
    out = dict(
        n=int(len(x)),
        mean=ci[0],
        ci_20261202=ci[1:],
        ci_20261109=ci_orig[1:],
        min=float(x.min()),
        q25=float(q25),
        median=float(q50),
        q75=float(q75),
        iqr=float(q75 - q25),
        max=float(x.max()),
        decrease=int(np.sum(x > 1e-10)),
        tie=int(np.sum(np.abs(x) <= 1e-10)),
        increase=int(np.sum(x < -1e-10)),
    )
    if keep_participants and ids is not None:
        out['participants'] = {u: float(v) for u, v in zip(ids, x.tolist())}
    return out


def unit(ds: str, group: str, seed: int, phase: str = 'all'):
    return np.load(FIX / 'units' / f'{ds}__{group}__{seed}__{phase}.npz')


def gain(z, condition: str) -> dict[str, float]:
    names = z['names'].tolist()
    cells = z['cells'].tolist()
    pair = z['m'][:, names.index(condition), :, 0]
    return dict(zip(z['users'].tolist(), (pair[:, cells.index('P')] - pair[:, cells.index('S')]).tolist()))


def run_existing(sig: str) -> dict:
    out_file = HERE / 'existing_results.json'
    if out_file.exists():
        cached = read(out_file)
        if cached.get('fingerprint') == sig:
            ReferenceChecks().enforce(cached.get('reference_comparisons', []))
            return cached

    reference_checks = ReferenceChecks()

    # 1. R2.5: CAPTURE-24 held-out same-day replay activity coverage & outcome-independent threshold sensitivity
    rows: dict[str, list[list[float]]] = {}
    people = None
    for seed in range(3):
        with unit('C24', 'ffy', seed, 'cut') as cut:
            users = cut['users'].tolist()
            cut_gain = gain(cut, 'identity')
        assert len(set(users)) == len(users) == 149
        if people is None:
            people = set(users)
        assert set(users) == people
        for u in users:
            d = read(ROOT / 'results/standardization/results' / f'CF_CAPTURE-24_ffy_{seed}_{u}.json')
            assert d['task'][2:5] == ['ffy', seed, u]
            assert np.isclose(float(d['obs']), cut_gain[u], rtol=0, atol=1e-10), (seed, u, d['obs'], cut_gain[u])
            item = d['thresholds']['5']
            test, train = np.array(d['class_counts']), np.array(d['train_class_counts'])
            take = (test >= 5) & (train > 0)
            assert np.array_equal(np.flatnonzero(take), item['selected_classes'])
            assert np.isclose(test[take].sum() / test.sum(), item['test_coverage'], rtol=0, atol=1e-12)
            assert np.isclose(train[take].sum() / train.sum(), item['train_coverage'], rtol=0, atol=1e-12)
            rows.setdefault(u, []).append([
                float(item['test_coverage']),
                float(item['train_coverage']),
                float(d['obs']),
                float(item['seen']),
                float(item['std']),
            ])

    ordered_users = sorted(rows)
    stack = np.array([rows[u] for u in ordered_users], dtype=float)  # (149, 3, 5)
    assert np.allclose(stack[:, :, :2], stack[:, :1, :2], atol=1e-12, rtol=0)
    mean = stack.mean(axis=1)
    pct_grid = [0, 5, 10, 25, 50, 75, 90, 100]
    test_cov_pct = 100.0 * mean[:, 0]
    train_cov_pct = 100.0 * mean[:, 1]
    reference_checks.check('mean_test_coverage', float(test_cov_pct.mean()), 90.8, decimals=1)
    reference_checks.check('mean_train_coverage', float(train_cov_pct.mean()), 89.1, decimals=1)
    reference_checks.check('minimum_test_coverage', float(test_cov_pct.min()), 3.9, decimals=1)

    coverage = {
        'n_total': int(len(ordered_users)),
        'percentile_keys': ['min', 'p5', 'p10', 'q25', 'median', 'q75', 'p90', 'max'],
        'test_coverage_pct_quantiles': np.percentile(test_cov_pct, pct_grid).tolist(),
        'train_coverage_pct_quantiles': np.percentile(train_cov_pct, pct_grid).tolist(),
        'test_coverage_mean_pct': float(test_cov_pct.mean()),
        'train_coverage_mean_pct': float(train_cov_pct.mean()),
        'count_below_50pct_test': int(np.sum(mean[:, 0] < 0.5)),
        'count_below_80pct_test': int(np.sum(mean[:, 0] < 0.8)),
        'groups': {},
    }
    for threshold in (0.0, 0.5, 0.8):
        mask = stack[:, 0, 0] >= threshold
        subset = mean[mask]
        obs, seen, std = subset[:, 2:].T
        per_seed = []
        for s in range(3):
            s_sub = stack[mask, s, 2:]
            s_obs, s_seen, s_std = s_sub.T
            per_seed.append(dict(
                seed=s,
                obs=interval(s_obs, BOOT_SEED_NEW),
                seen=interval(s_seen, BOOT_SEED_NEW),
                standardized=interval(s_std, BOOT_SEED_NEW),
                restrict=interval(s_seen - s_obs, BOOT_SEED_NEW),
                reweight=interval(s_std - s_seen, BOOT_SEED_NEW),
                orig_seed_20261109=dict(
                    obs=interval(s_obs, BOOT_SEED_ORIG),
                    seen=interval(s_seen, BOOT_SEED_ORIG),
                    standardized=interval(s_std, BOOT_SEED_ORIG),
                    restrict=interval(s_seen - s_obs, BOOT_SEED_ORIG),
                    reweight=interval(s_std - s_seen, BOOT_SEED_ORIG),
                ),
            ))
        coverage['groups'][str(threshold)] = dict(
            n=int(len(obs)),
            excluded=int(len(mean) - len(obs)),
            obs=interval(obs, BOOT_SEED_NEW),
            seen=interval(seen, BOOT_SEED_NEW),
            standardized=interval(std, BOOT_SEED_NEW),
            restrict=interval(seen - obs, BOOT_SEED_NEW),
            reweight=interval(std - seen, BOOT_SEED_NEW),
            all_3_seed_restrict_ci_above_zero=bool(all(r['restrict'][1] > 0.0 for r in per_seed)),
            all_3_seed_reweight_ci_above_zero=bool(all(r['reweight'][1] > 0.0 for r in per_seed)),
            per_seed=per_seed,
            orig_seed_20261109=dict(
                obs=interval(obs, BOOT_SEED_ORIG),
                seen=interval(seen, BOOT_SEED_ORIG),
                standardized=interval(std, BOOT_SEED_ORIG),
                restrict=interval(seen - obs, BOOT_SEED_ORIG),
                reweight=interval(std - seen, BOOT_SEED_ORIG),
            ),
        )
    reference_checks.check('coverage_standardization_steps', [coverage['groups']['0.0'][k][0] for k in ('obs', 'seen', 'standardized')], [-2.3, 2.1, 4.7], decimals=1)

    # 2. R2.6: Participant-level benefit decrease distributions (participating vs held-out)
    dist = {}
    specs = (
        [('PA', g, 'RightWrist_0', a) for g in ('fl', 'ffl') for a in ('RightWrist_1', 'mirror')]
        + [('C24', g, 'identity', 'rot60') for g in ('v3', 'ffy')]
        + [('C24', 'ffy', 'identity_late', 'early')]
    )
    for ds, g, before, after in specs:
        by_seed = []
        prev_ids = None
        for seed in range(3):
            with unit(ds, g, seed) as z:
                z_users = z['users'].tolist()
                a = gain(z, before)
                if after == 'mirror':
                    b = {}
                    p_idx, s_idx = [z['cells'].tolist().index(c) for c in ('P', 'S')]
                    for u in a:
                        with np.load(MIR / f'{g}_{seed}_{u}.npz') as mr:
                            b[u] = float(mr['m'][p_idx, 0] - mr['m'][s_idx, 0])
                elif after == 'early':
                    with unit(ds, g, seed, 'cut') as cut:
                        b = gain(cut, 'identity')
                else:
                    b = gain(z, after)
            ids = list(z_users) if ds == 'PA' else sorted(b)
            assert set(ids) == set(b)
            if prev_ids is not None:
                assert ids == prev_ids
            prev_ids = ids
            by_seed.append([a[u] - b[u] for u in ids])
        x = np.mean(by_seed, axis=0)
        expected_n = 19 if ds == 'PA' else (149 if after == 'early' else 150)
        assert len(x) == expected_n and np.isfinite(x).all()
        dist[f'{ds}_{g}_{after}'] = dist_summary(x, prev_ids, keep_participants=(ds == 'PA'))

    # Verify R2.2 metadata count across all 3 seeds (112/149 users with late training windows in time-excluded reference)
    gap_meta = read(GAP_SUMMARY)
    r22_per_seed = {}
    for s in range(3):
        sm = [m for m in gap_meta['metadata'] if m['seed'] == s]
        late_cnt = sum(1 for m in sm if m['late_train'] > 0)
        assert len(sm) == len(people), (s, len(sm), len(people))
        reference_checks.check(f'seed{s}.late_fit_users', late_cnt, 112, atol=0)
        r22_per_seed[str(s)] = dict(eligible_users=len(sm), users_with_post_scoring_start_fit_windows=int(late_cnt))
    r22_audit = dict(
        time_excluded_eligible_users=len(people),
        users_with_post_scoring_start_fit_windows=r22_per_seed['0']['users_with_post_scoring_start_fit_windows'],
        all_3_seeds_verified=True,
        per_seed=r22_per_seed,
    )

    reference_checks.write(HERE / 'reference_comparisons' / 'coverage_and_time_excluded.json')
    result = dict(fingerprint=sig, coverage=coverage, distribution=dist, r22_retrospective_audit=r22_audit, reference_comparisons=reference_checks.records)
    save(out_file, result)
    return result
