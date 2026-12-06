"""Paired wrist calibration, own-global rotation contrasts and coverage analyses."""
from __future__ import annotations
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

from collections import deque
import hashlib
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from iotj_paths import REPO_ROOT as ROOT, DATA_ROOT
sys.path.insert(0, str(ROOT / "src/iotj/revision"))
from reference_checks import ReferenceChecks
import numpy as np

from existing import (
    BOOT_SEED_NEW,
    BOOT_SEED_ORIG,
    EXP,
    FIX,
    GAP_SUMMARY,
    HERE,
    MIR,
    PRIOR_JSON,
    ROTATION_CSV,
    dist_summary,
    interval,
    read,
    run_existing,
    save,
    unit,
)
from prepare_wrist import SM, SPL, STORE, UNI, USERS, stage_unit
from r23_global import INFER_ALGOS, ROT_KEYS, SPL_C24, TRAIN_ALGOS, UNI_C24, infer_algo_seed, summarize_r23

sys.path.insert(0, str(EXP / 'candidates'))
import fin_core as C  # noqa: E402

ARMS = ('A', 'B', 'C')
FFL_NEW_ARMS = ('A_selected', 'B_selected', 'B_fixed', 'C_selected', 'C_fixed')
WRIST_UNITS = [('ffl', s, f) for s in range(3) for f in range(5)] + [('fl', s, -1) for s in range(3)]
R23_GPU_UNITS = [(algo, s) for algo in ('Ditto', 'FedROD') for s in range(3)]
SIGNATURE_FILES = ('existing.py', 'prepare_wrist.py', 'r23_global.py', 'run.py')

GPU_WORKERS = 3
CPU_WORKERS = 28


def home(g: str, s: int, f: int) -> Path:
    return HERE / 'units' / f'{g}_{s}_{f}'


def signature() -> str:
    h = hashlib.sha256()
    for name in SIGNATURE_FILES:
        h.update(name.encode('utf-8'))
        h.update(b'\0')
        h.update((Path(__file__).with_name(name)).read_bytes())
        h.update(b'\0')
    h.update((ROOT / "src/iotj/revision/reference_checks.py").read_bytes())
    return h.hexdigest()


def load_mirror_decomposition() -> dict:
    return read(ROOT / 'assets/published/mirror_decomposition.json')


def score(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: np.ndarray, off: np.ndarray | None = None) -> float:
    logits = x @ w.T + b
    if off is not None:
        logits = logits + off
    return float(100.0 * np.mean(logits.argmax(1) == y))


def cpu_work(args: tuple[str, str, int, str, dict, str]) -> dict:
    folder_str, u, i, mode, params, sig = args
    folder = Path(folder_str)
    output = folder / f'{u}_{mode}.json'
    if output.exists():
        cached = read(output)
        if cached.get('fingerprint') == sig and (mode != 'test' or cached.get('params') == params):
            return cached

    with np.load(folder / f'{u}.npz') as z, np.load(folder / 'heads.npz') as heads:
        assert str(z['fingerprint']) == sig and str(heads['fingerprint']) == sig, (folder_str, u, mode)
        x, y = z['train'], z['yt'].astype(int)
        tc = np.bincount(y, minlength=6).astype(np.float64)
        pi_u = C.prior_u(tc)
        ans: dict = {'fingerprint': sig}

        if mode == 'grid':
            xv, yv = z['val'], z['yv'].astype(int)
            for arm in ARMS:
                scores = {}
                for lr in C.LRS:
                    fits = C.train_linear(x, y, heads[arm + 'W'], heads[arm + 'b'], None, C.lseed(i), lr, C.SNAPS)
                    for ep, (w, b) in fits.items():
                        scores[f'{ep}|{lr}'] = score(xv, yv, w, b)
                ans[arm] = scores
        else:
            conds = ('left', 'right', 'mirror')
            tests = [z[k] for k in conds]
            ys = z['score_y'].astype(int)
            if mode == 'base':
                orig = read(FIX / 'selected.json')[params['groupkey']]['P']
                ep, lr = int(orig[0]), float(orig[1])
                w, b = C.train_linear(x, y, heads['AW'], heads['Ab'], None, C.lseed(i), lr, (ep,))[ep]
                adj_a = pi_u - np.log(heads['qA'])  # keep float64 matching 20261108 reference
                g, s = params['group'], params['seed']
                with unit('PA', g, s) as old, np.load(MIR / f'{g}_{s}_{u}.npz') as mirrored:
                    uid = old['users'].tolist().index(u)
                    assert uid == i
                    names = old['names'].tolist()
                    old_cells = old['cells'].tolist()
                    refs = [old['cf'][uid, names.index(k)] for k in ('RightWrist_0', 'RightWrist_1')] + [mirrored['cf']]
                    for cond, xx, ref in zip(conds, tests, refs):
                        values = []
                        for cell, pw, pb, off in [
                            ('S', heads['AW'], heads['Ab'], None),
                            ('G', heads['AW'], heads['Ab'], adj_a),
                            ('P', w, b, None),
                        ]:
                            logits = xx @ pw.T + pb
                            if off is not None:
                                logits = logits + off
                            cf = C.conf(logits.argmax(1), ys, 6)
                            assert np.array_equal(cf, ref[old_cells.index(cell)]), (g, s, u, cond, cell)
                            values.append(100.0 * float(np.trace(cf)) / float(cf.sum()))
                        ans[cond] = values  # [S, G, P]
                ans['refit_disagreements'] = [
                    int(np.sum((xx @ heads['AW'].T + heads['Ab']).argmax(1) != (xx @ heads['replayW'].T + heads['replayb']).argmax(1)))
                    for xx in tests
                ]
                ans['refit_max_logit_abs_diff'] = float(max(
                    np.abs((xx @ heads['AW'].T + heads['Ab']) - (xx @ heads['replayW'].T + heads['replayb'])).max()
                    for xx in tests
                ))
                ans['n'] = int(len(ys))
            else:
                ans['params'] = params
                for arm in ARMS:
                    w0, b0 = heads[arm + 'W'], heads[arm + 'b']
                    adj = pi_u - np.log(heads['q' + arm])  # float64
                    for policy, setting in [('selected', params[arm]), ('fixed', (30, 0.05))]:
                        ep, lr = int(setting[0]), float(setting[1])
                        w, b = C.train_linear(x, y, w0, b0, None, C.lseed(i), lr, (ep,))[ep]
                        # Store [S, G, P] per condition so indices 0=S, 1=G, 2=P match base
                        ans[f'{arm}_{policy}'] = [
                            [score(xx, ys, w0, b0), score(xx, ys, w0, b0, adj), score(xx, ys, w, b)]
                            for xx in tests
                        ]
    save(output, ans)
    return ans


def evaluate_criteria(row: dict) -> dict:
    """Pre-locked P2.2 criteria from the predefined sensitivity analysis:
    1. Global recovery: mirror S minus left S 95% CI contains 0 OR |mean| <= 1.0 percentage point.
    2. Personal benefit not recovered: (left gain - mirror gain) 95% CI lower bound > 0."""
    m_s, lo_s, hi_s = row['global_mirror_minus_left']['seed_20261202']
    m_d, lo_d, hi_d = row['mirror_drop']['seed_20261202']
    ci_zero = bool(lo_s <= 0.0 <= hi_s)
    abs_le_1 = bool(abs(m_s) <= 1.0)
    c1 = bool(ci_zero or abs_le_1)
    c2 = bool(lo_d > 0.0)
    return dict(
        criterion1_global_recovery=c1,
        ci_contains_zero=ci_zero,
        abs_mean_le_1=abs_le_1,
        criterion2_residual_benefit_loss=c2,
        both_hold=bool(c1 and c2),
        global_mirror_minus_left_mean_ci=[m_s, lo_s, hi_s],
        benefit_loss_left_minus_mirror_mean_ci=[m_d, lo_d, hi_d],
    )


def dual_ci(values: np.ndarray) -> dict:
    c_new = interval(values, BOOT_SEED_NEW)
    c_orig = interval(values, BOOT_SEED_ORIG)
    return dict(mean=c_new[0], seed_20261202=c_new, seed_20261109=c_orig)


def summarize_one_arm(g: str, arm: str, sig: str) -> tuple[dict, np.ndarray, np.ndarray]:
    people = []
    for u in USERS:
        fold = -1 if g == 'fl' else next(idx for idx, grp in enumerate(SM['folds']) if u in grp)
        matrices = []
        for seed in range(3):
            folder = home(g, seed, fold)
            if arm == 'original':
                base = read(folder / f'{u}_base.json')
                assert base.get('fingerprint') == sig
                matrices.append([base[c] for c in ('left', 'right', 'mirror')])
            else:
                test_rec = read(folder / f'{u}_test.json')
                assert test_rec.get('fingerprint') == sig
                matrices.append(test_rec[arm])
        people.append(np.mean(matrices, axis=0))
    v = np.array(people, dtype=float)  # (19, 3_conds, 3_models=[S,G,P])
    s_acc, g_acc, p_acc = v[:, :, 0], v[:, :, 1], v[:, :, 2]
    gain = p_acc - s_acc
    habit = g_acc - s_acc
    appear = p_acc - g_acc

    row: dict = {}
    for i_c, cname in enumerate(('left', 'right', 'mirror')):
        row[cname] = dict(
            S=dual_ci(s_acc[:, i_c]),
            G=dual_ci(g_acc[:, i_c]),
            P=dual_ci(p_acc[:, i_c]),
            gain=dual_ci(gain[:, i_c]),
            habit_G_minus_S=dual_ci(habit[:, i_c]),
            appearance_P_minus_G=dual_ci(appear[:, i_c]),
        )
    raw_drop_vec = gain[:, 0] - gain[:, 1]
    mir_drop_vec = gain[:, 0] - gain[:, 2]
    row.update(
        raw_drop=dual_ci(raw_drop_vec),
        mirror_drop=dual_ci(mir_drop_vec),
        mirror_minus_left_gain=dual_ci(-mir_drop_vec),
        global_mirror_minus_left=dual_ci(s_acc[:, 2] - s_acc[:, 0]),
        mirror_P_minus_raw_G=dual_ci(p_acc[:, 2] - g_acc[:, 1]),
        mirror_P_minus_mirror_G=dual_ci(p_acc[:, 2] - g_acc[:, 2]),
        raw_G_minus_raw_P=dual_ci(g_acc[:, 1] - p_acc[:, 1]),
    )
    row['criteria_check'] = evaluate_criteria(row)
    return row, raw_drop_vec, mir_drop_vec


def verify_original_baseline_gate(sig: str) -> dict[str, dict]:
    """Validate current baseline inputs and report differences from the published results."""
    reference_checks = ReferenceChecks()
    fl0, _, _ = summarize_one_arm('fl', 'original', sig)
    ffl0, _, _ = summarize_one_arm('ffl', 'original', sig)

    ref_doc = load_mirror_decomposition()
    for g, ref_key, row in [('fl', 'participating', fl0), ('ffl', 'new', ffl0)]:
        ref = ref_doc[ref_key]
        with unit('PA', g, 0) as reference_unit:
            assert reference_unit['users'].tolist() == USERS
        reference_checks.check(f'{g}.n_users', len(USERS), ref['n'], atol=0)
        for cond in ('left', 'right', 'mirror'):
            for cell in ('S', 'G', 'P'):
                reference_checks.check(f'{g}.{cond}.{cell}', row[cond][cell]['mean'], ref['means'][cond][cell])
        checks = [
            ('left_benefit', row['left']['gain']['seed_20261109']),
            ('mirror_benefit', row['mirror']['gain']['seed_20261109']),
            ('mirror_minus_left_benefit', row['mirror_minus_left_gain']['seed_20261109']),
            ('mirror_S_minus_left_S', row['global_mirror_minus_left']['seed_20261109']),
            ('mirror_P_minus_mirror_G', row['mirror_P_minus_mirror_G']['seed_20261109']),
            ('mirror_P_minus_raw_G', row['mirror_P_minus_raw_G']['seed_20261109']),
        ]
        for cname, actual in checks:
            rc = ref['contrasts'][cname]
            expected = [rc['mean'], rc['ci'][0], rc['ci'][1]]
            reference_checks.check(f'{g}.{cname}', actual, expected)

    reference_checks.write(HERE / 'reference_comparisons' / 'wrist_baseline.json')
    return {'fl_original': fl0, 'ffl_original': ffl0}


def summarize_wrist(sig: str, refit_stats: dict, original_arms: dict[str, dict]) -> dict:
    out: dict = {
        'fingerprint': sig,
        'selection_scope_notes': {
            'ffl': (
                'Federation-held-out evaluation users; `selected` uses strictly disjoint in-fold development '
                'training clients (15 or 16 users) under that fold global model (reflecting pre-deployment '
                'tuning on existing participating clients), paired with fixed `(30, 0.05)` controls.'
            ),
            'fl': (
                'Participating users (all 19 users in federated training); no separate training-only users '
                'exist, so `selected` uses 19-client pooled selection and serves only for calibration '
                'sensitivity comparison.'
            ),
        },
        'refit_audit': refit_stats,
        'arms': dict(original_arms),
        'dev_selected_participant_distributions': {},
    }

    new_arm_names = [f'{a}_{p}' for a in ARMS for p in ('selected', 'fixed')]
    for g in ('fl', 'ffl'):
        for arm in new_arm_names:
            row, raw_drop_vec, mir_drop_vec = summarize_one_arm(g, arm, sig)
            out['arms'][f'{g}_{arm}'] = row
            if g == 'ffl' and arm == 'A_selected':
                out['dev_selected_participant_distributions']['PA_ffl_dev_RightWrist_1'] = dist_summary(raw_drop_vec, USERS)
                out['dev_selected_participant_distributions']['PA_ffl_dev_mirror'] = dist_summary(mir_drop_vec, USERS)

    # Matching pooled and fixed settings is a reported property of the original run.
    reference_checks = ReferenceChecks()
    reference_checks.check(
        'fixed_vs_pooled_mirror_drop',
        out['arms']['ffl_A_fixed']['mirror_drop']['seed_20261202'],
        out['arms']['ffl_original']['mirror_drop']['seed_20261202'],
    )
    out['reference_comparisons'] = reference_checks.records
    reference_checks.write(HERE / 'reference_comparisons' / 'wrist_selection.json')

    selections = {}
    for g, s, f in WRIST_UNITS:
        sel = read(home(g, s, f) / 'selection.json')
        assert sel.get('fingerprint') == sig
        selections[f'{g}_{s}_{f}'] = sel
    out['selections'] = selections

    save(HERE / 'wrist_summary.json', out)
    return out


def dry_check() -> int:
    """Validate required input files and their schemas."""
    must_exist = [
        FIX / 'selected.json',
        GAP_SUMMARY,
        PRIOR_JSON,
        ROTATION_CSV,
        ROOT / 'results/table_vi/summary.json',
        SPL / 'split_meta.json',
        DATA_ROOT / 'clients' / 'TB_C24v2' / 'clients.json',
    ]
    for g, s, f in WRIST_UNITS:
        rel = Path(g) / f'seed{s}' / (f'fold{f}' if g == 'ffl' else '')
        trainhome = DATA_ROOT / 'clients' / ('TB_PAAWSFL' if g == 'fl' else f'TB_PAAWSFL_f{f}')
        must_exist += [
            STORE / 'models' / rel / 'G_sbn.pt',
            STORE / 'train' / rel / 'seg5' / 'ckpt_r80.pt',
            trainhome / 'clients.json',
        ]
        if s == 0:
            for c in read(trainhome / 'clients.json')['clients']:
                must_exist.append(trainhome / 'train' / f'{c["cid"]}.npz')
    for u in USERS:
        must_exist += [SPL / f'{u}.npz', UNI / f'{u}.npz', UNI / 'targets' / f'{u}_RightWrist.npy']
        for g in ('fl', 'ffl'):
            for s in range(3):
                must_exist += [STORE / 'fc' / g / f'fed{s}' / f'{u}.npz', MIR / f'{g}_{s}_{u}.npz']
    for ds, g, ph in [('PA', 'fl', 'all'), ('PA', 'ffl', 'all'), ('C24', 'v3', 'all'), ('C24', 'ffy', 'all'), ('C24', 'ffy', 'cut')]:
        for s in range(3):
            must_exist.append(FIX / 'units' / f'{ds}__{g}__{s}__{ph}.npz')
    for s in range(3):
        must_exist += [
            ROOT / 'results/candidates/results/a1' / f'CAPTURE-24__Sa__{s}.json',
            ROOT / 'results/candidates/results/a1' / f'CAPTURE-24__Sa__{s}.npz',
        ]

    c24_meta = read(DATA_ROOT / 'clients' / 'TB_C24v2' / 'clients.json')['clients']
    c24_users = sorted(c['user'] for c in c24_meta if c['eval'])
    assert len(c24_users) == 150
    for u in c24_users:
        must_exist += [UNI_C24 / f'{u}.npz', SPL_C24 / f'{u}.npz']
        for s in range(3):
            must_exist.append(INFER_ALGOS / 'fedavg' / f'fed{s}' / 'CAPTURE-24' / f'{u}.npz')
            for algo in ('Ditto', 'FedROD'):
                must_exist.append(INFER_ALGOS / algo / f'fed{s}' / 'CAPTURE-24' / f'{u}.npz')
    for algo, s in R23_GPU_UNITS:
        sd = TRAIN_ALGOS / algo / 'TB_C24v2' / f'seed{s}'
        must_exist += [sd / 'ckpt_r480.pt', sd / 'seg5' / 'args.json', sd / 'seg5' / 'seg_done.json']
    for s in range(3):
        with unit('C24', 'ffy', s, 'cut') as cut:
            cut_users = cut['users'].tolist()
        assert len(cut_users) == 149
        for u in cut_users:
            must_exist.append(ROOT / 'results/standardization/results' / f'CF_CAPTURE-24_ffy_{s}_{u}.json')

    missing = [str(p) for p in must_exist if not p.exists()]
    assert not missing, f'Missing input files ({len(missing)}): {missing[:5]}'

    # Schema checks on representative inputs (zero new computation)
    assert ROTATION_CSV.is_file()
    assert (ROOT / 'assets/published/mirror_decomposition.json').is_file()
    with np.load(INFER_ALGOS / 'fedavg' / 'fed0' / 'CAPTURE-24' / 'P001.npz') as fa:
        for k in ('idx__sc_src', 'y__sc_src', 't__sc_src', 'S__sc_src__identity') + tuple(f'S__sc_src__{r}' for r in ROT_KEYS):
            assert k in fa.files, f'Missing key {k} in infer/fedavg'
    for algo in ('Ditto', 'FedROD'):
        with np.load(INFER_ALGOS / algo / 'fed0' / 'CAPTURE-24' / 'P001.npz') as inf:
            for k in ('idx__sc_src', 'y__sc_src', 't__sc_src', 'pers__sc_src__identity') + tuple(f'pers__sc_src__{r}' for r in ROT_KEYS):
                assert k in inf.files, f'Missing key {k} in infer/{algo}'
        sd = TRAIN_ALGOS / algo / 'TB_C24v2' / 'seed0'
        s_done = read(sd / 'seg5' / 'seg_done.json')
        s_args = read(sd / 'seg5' / 'args.json')
        assert int(s_done['seg']) == 5 and int(s_done['rounds']) == 80
        assert int(s_args['seed']) == 50000
    import torch
    for algo in ('Ditto', 'FedROD'):
        ck = torch.load(TRAIN_ALGOS / algo / 'TB_C24v2' / 'seed0' / 'ckpt_r480.pt', map_location='cpu', weights_only=False)
        assert int(ck['round']) == 80 and ck['algorithm'] == algo and ck['dataset'] == 'TB_C24v2' and int(ck['seed']) == 50000
        del ck

    with unit('PA', 'ffl', 0) as u_ref:
        assert USERS == u_ref['users'].tolist()
    for f in range(5):
        clients = [c['user'] for c in read(DATA_ROOT / 'clients' / f'TB_PAAWSFL_f{f}' / 'clients.json')['clients']]
        test = SM['folds'][f]
        assert len(set(clients)) == len(clients) and set(clients) == set(USERS) - set(test)

    print(
        f'DRY_CHECK_OK signature={signature()} checked_paths={len(must_exist)} '
        f'wrist_units={len(WRIST_UNITS)} r23_units={len(R23_GPU_UNITS)}',
        flush=True,
    )
    return 0


def main() -> int:
    if '--dry-check' in sys.argv[1:]:
        return dry_check()

    sig = signature()

    t0 = time.time()
    unit_defs = (
        [('01_existing', 'Coverage and participant-level distributions')]
        + [(f'r23_{algo}_{s}', f'Round-480 {algo}, seed {s}')
           for idx, (algo, s) in enumerate(R23_GPU_UNITS, start=2)]
        + [(f'wrist_{g}_{s}_{f}', f'PAAWS {g}, seed {s}, fold {f}')
           for idx, (g, s, f) in enumerate(WRIST_UNITS, start=8)]
        + [('99_summary', 'Baseline checks and summary')]
    )
    unit_map = {
        k: dict(key=k, name=nm, state='waiting', status='waiting', done=0, total=1, start_ts=None, end_ts=None)
        for k, nm in unit_defs
    }
    events: list[str] = []

    def push_status(stage_label: str, event_msg: str | None = None, summary_msg: str | None = None) -> None:
        if event_msg:
            events.append(f'{time.strftime("%H:%M:%S")} {event_msg}')
        done_cnt = sum(1 for u in unit_map.values() if u['state'] == 'done')
        save(HERE / 'status.json', dict(
            title='Wrist and rotation experiments',
            stage=stage_label,
            updated_at=time.time(),
            units=list(unit_map.values()),
            events=events[-60:],
            summary=summary_msg or f'{done_cnt}/{len(unit_map)} units complete',
        ))

    def mark(key: str, state: str, done: int | None = None, total: int | None = None) -> None:
        u = unit_map[key]
        now = time.time()
        if state == 'running' and u['start_ts'] is None:
            u['start_ts'] = now
        if state == 'done':
            u['end_ts'] = now
            u['done'] = u['total'] if done is None else done
        elif done is not None:
            u['done'] = done
        if total is not None:
            u['total'] = total
        u['state'] = state
        u['status'] = state

    # Step 1: R2.5 + R2.6 existing participant-level analyses
    mark('01_existing', 'running')
    push_status('Coverage and distributions', 'Coverage and distributions')
    ex_res = run_existing(sig)
    mark('01_existing', 'done')
    push_status('Extract model features', 'Extract model features')

    # Step 2: Phase 1 GPU rolling pool (max 3 in-flight workers so progress window reflects live concurrency)
    gpu_queue = deque(
        [('r23', f'r23_{algo}_{s}', infer_algo_seed, (algo, s, sig)) for algo, s in R23_GPU_UNITS]
        + [('wrist_stage', f'wrist_{g}_{s}_{f}', stage_unit, (g, s, f, str(home(g, s, f)), sig)) for g, s, f in WRIST_UNITS]
    )
    with ProcessPoolExecutor(max_workers=GPU_WORKERS) as gpu_pool:
        in_flight: dict = {}

        def refill_gpu() -> None:
            while len(in_flight) < GPU_WORKERS and gpu_queue:
                kind, ukey, fn, fargs = gpu_queue.popleft()
                if kind == 'r23':
                    mark(ukey, 'running', done=0, total=1)
                else:
                    mark(ukey, 'running', done=0, total=2)
                in_flight[gpu_pool.submit(fn, fargs)] = (kind, ukey)

        refill_gpu()
        push_status('Extract model features')

        while in_flight:
            done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                kind, ukey = in_flight.pop(fut)
                res = fut.result()
                if kind == 'r23':
                    mark(ukey, 'done', done=1, total=1)
                    refill_gpu()
                    push_status('Round-480 reference inference', f'Round-480 reference inference')
                else:
                    mark(ukey, 'running', done=1, total=2)
                    refill_gpu()
                    push_status('Wrist calibration and evaluation', f'Wrist calibration and evaluation')

    # Step 3: Phase 2 pure-NumPy CPU pool (28 workers across 32 logical cores)
    # Check the current baseline before fitting additional calibration arms.
    push_status('Reproduce reference contrasts', 'Reproduce reference contrasts')
    refit_stats = {}
    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as cpu_pool:
        base_futs = {}
        for g, s, f in WRIST_UNITS:
            folder = home(g, s, f)
            test = USERS if g == 'fl' else SM['folds'][f]
            for u in test:
                base_futs[cpu_pool.submit(
                    cpu_work,
                    (str(folder), u, USERS.index(u), 'base', dict(groupkey=f'PA__{g}__{s}__all', group=g, seed=s), sig),
                )] = (g, s, f, u)

        base_by_unit: dict[tuple[str, int, int], dict[str, dict]] = {}
        for fut in as_completed(base_futs):
            g, s, f, u = base_futs[fut]
            base_by_unit.setdefault((g, s, f), {})[u] = fut.result()

        for g, s, f in WRIST_UNITS:
            unit_base = base_by_unit[(g, s, f)]
            disagreements = int(sum(sum(r['refit_disagreements']) for r in unit_base.values()))
            total_preds = int(sum(3 * r['n'] for r in unit_base.values()))
            max_diff = float(max(r['refit_max_logit_abs_diff'] for r in unit_base.values()))
            refit_stats[f'{g}_{s}_{f}'] = dict(disagreements=disagreements, total_predictions=total_preds, max_logit_abs_diff=max_diff)

        original_arms = verify_original_baseline_gate(sig)
        push_status('Select settings on development clients', 'Select settings on development clients')

        # Step 3b: Dev grid searches -> strictly dev-only selection -> test evaluations
        grid_futs = {}
        for g, s, f in WRIST_UNITS:
            folder = home(g, s, f)
            test = USERS if g == 'fl' else SM['folds'][f]
            dev = USERS if g == 'fl' else [u for u in USERS if u not in test]
            if g == 'ffl':
                assert len(set(dev) & set(test)) == 0 and set(dev) | set(test) == set(USERS)
            for u in dev:
                grid_futs[cpu_pool.submit(cpu_work, (str(folder), u, USERS.index(u), 'grid', {}, sig))] = (g, s, f, u)

        grid_by_unit: dict[tuple[str, int, int], dict[str, dict]] = {}
        for fut in as_completed(grid_futs):
            g, s, f, u = grid_futs[fut]
            grid_by_unit.setdefault((g, s, f), {})[u] = fut.result()

        test_futs = {}
        unit_test_counts = {}
        for g, s, f in WRIST_UNITS:
            folder = home(g, s, f)
            test = USERS if g == 'fl' else SM['folds'][f]
            dev = USERS if g == 'fl' else [u for u in USERS if u not in test]
            if g == 'ffl':
                assert len(set(dev) & set(test)) == 0 and set(dev) | set(test) == set(USERS)
            grids = grid_by_unit[(g, s, f)]
            selected = {}
            grid_means = {}
            for arm in ARMS:
                keys = list(grids[dev[0]][arm].keys())
                means = {k: float(np.mean([grids[u][arm][k] for u in dev])) for k in keys}
                best = min(keys, key=lambda k: (-round(means[k], 10), int(k.split('|')[0]), float(k.split('|')[1])))
                ep, lr = best.split('|')
                selected[arm] = [int(ep), float(lr)]
                grid_means[arm] = means
            save(folder / 'selection.json', dict(
                fingerprint=sig,
                group=g,
                seed=s,
                fold=f,
                development=dev,
                evaluation=test,
                dev_disjoint_from_eval=bool(len(set(dev) & set(test)) == 0),
                settings=selected,
                dev_grid_means=grid_means,
            ))
            unit_test_counts[(g, s, f)] = len(test)
            for u in test:
                test_futs[cpu_pool.submit(cpu_work, (str(folder), u, USERS.index(u), 'test', selected, sig))] = (g, s, f, u)

        done_test_counts: dict[tuple[str, int, int], int] = {}
        for fut in as_completed(test_futs):
            g, s, f, u = test_futs[fut]
            fut.result()
            done_test_counts[(g, s, f)] = done_test_counts.get((g, s, f), 0) + 1
            if done_test_counts[(g, s, f)] == unit_test_counts[(g, s, f)]:
                mark(f'wrist_{g}_{s}_{f}', 'done', done=2, total=2)
                push_status('Evaluate wrist settings', f'Evaluate wrist settings')

    # Step 4: Final summaries (existing_results.json stays untouched; combined views go to summary.json)
    mark('99_summary', 'running')
    push_status('Summarize paired outcomes', 'Summarize paired outcomes')
    r23_res = summarize_r23(sig)
    wrist_res = summarize_wrist(sig, refit_stats, original_arms)

    all_r26_distributions = dict(ex_res['distribution'])
    all_r26_distributions.update(wrist_res['dev_selected_participant_distributions'])

    ffl_checks = {
        k: wrist_res['arms'][f'ffl_{k}']['criteria_check']['both_hold']
        for k in FFL_NEW_ARMS
    }
    ffl_ref_controls = {
        'A_fixed': dict(
            note='Fixed (30, 0.05) control; its difference from the pooled baseline is recorded in reference_comparisons.',
            criteria_check=wrist_res['arms']['ffl_A_fixed']['criteria_check'],
        )
    }
    master_summary = dict(
        fingerprint=sig,
        elapsed_seconds=round(time.time() - t0, 2),
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        gpu_workers=GPU_WORKERS,
        cpu_workers=CPU_WORKERS,
        ffl_new_arm_criteria_both_hold=ffl_checks,
        ffl_reference_controls=ffl_ref_controls,
        ffl_headline={
            k: dict(
                left_gain=wrist_res['arms'][f'ffl_{k}']['left']['gain']['seed_20261202'],
                right_gain=wrist_res['arms'][f'ffl_{k}']['right']['gain']['seed_20261202'],
                mirror_gain=wrist_res['arms'][f'ffl_{k}']['mirror']['gain']['seed_20261202'],
                raw_drop=wrist_res['arms'][f'ffl_{k}']['raw_drop']['seed_20261202'],
                mirror_drop=wrist_res['arms'][f'ffl_{k}']['mirror_drop']['seed_20261202'],
                global_mirror_minus_left=wrist_res['arms'][f'ffl_{k}']['global_mirror_minus_left']['seed_20261202'],
                criteria_check=wrist_res['arms'][f'ffl_{k}']['criteria_check'],
            )
            for k in ('original', 'A_selected', 'A_fixed', 'B_selected', 'B_fixed', 'C_selected', 'C_fixed')
        },
        fl_headline={
            k: dict(
                left_gain=wrist_res['arms'][f'fl_{k}']['left']['gain']['seed_20261202'],
                right_gain=wrist_res['arms'][f'fl_{k}']['right']['gain']['seed_20261202'],
                mirror_gain=wrist_res['arms'][f'fl_{k}']['mirror']['gain']['seed_20261202'],
                raw_drop=wrist_res['arms'][f'fl_{k}']['raw_drop']['seed_20261202'],
                mirror_drop=wrist_res['arms'][f'fl_{k}']['mirror_drop']['seed_20261202'],
                global_mirror_minus_left=wrist_res['arms'][f'fl_{k}']['global_mirror_minus_left']['seed_20261202'],
                criteria_check=wrist_res['arms'][f'fl_{k}']['criteria_check'],
            )
            for k in ('original', 'A_selected', 'A_fixed', 'B_selected', 'B_fixed', 'C_selected', 'C_fixed')
        },
        r23_headline=dict(
            FedAvg_Sa_head_ft={m: r23_res['FedAvg_Sa_head_ft'][m] for m in ('global_before_mean', 'benefit_before_mean', 'benefit_after_mean', 'paired_drop_mean', 'paired_drop_seed_minmax', 'paired_drop_user_ci_20261202')},
            Ditto_own_global={m: r23_res['Ditto']['own_global_baseline'][m] for m in ('global_before_mean', 'benefit_before_mean', 'benefit_after_mean', 'paired_drop_mean', 'paired_drop_seed_minmax', 'paired_drop_user_ci_20261202')},
            Ditto_own_global_balanced_acc={m: r23_res['Ditto']['own_global_balanced_accuracy'][m] for m in ('global_before_mean', 'benefit_before_mean', 'benefit_after_mean', 'paired_drop_mean', 'paired_drop_seed_minmax', 'paired_drop_user_ci_20261202')},
            FedROD_own_global={m: r23_res['FedROD']['own_global_baseline'][m] for m in ('global_before_mean', 'benefit_before_mean', 'benefit_after_mean', 'paired_drop_mean', 'paired_drop_seed_minmax', 'paired_drop_user_ci_20261202')},
            FedROD_own_global_balanced_acc={m: r23_res['FedROD']['own_global_balanced_accuracy'][m] for m in ('global_before_mean', 'benefit_before_mean', 'benefit_after_mean', 'paired_drop_mean', 'paired_drop_seed_minmax', 'paired_drop_user_ci_20261202')},
        ),
        r25_coverage_groups=ex_res['coverage']['groups'],
        r25_quantiles=dict(
            keys=ex_res['coverage']['percentile_keys'],
            test_pct=ex_res['coverage']['test_coverage_pct_quantiles'],
            train_pct=ex_res['coverage']['train_coverage_pct_quantiles'],
            test_mean_pct=ex_res['coverage']['test_coverage_mean_pct'],
            train_mean_pct=ex_res['coverage']['train_coverage_mean_pct'],
            below_50_test=ex_res['coverage']['count_below_50pct_test'],
            below_80_test=ex_res['coverage']['count_below_80pct_test'],
        ),
        r26_all_distributions=all_r26_distributions,
        r22_retrospective_audit=ex_res['r22_retrospective_audit'],
    )
    save(HERE / 'summary.json', master_summary)
    mark('99_summary', 'done')
    final_msg = f'Completed in {time.time() - t0:.1f} s'
    push_status('Complete', final_msg, summary_msg=final_msg)
    (HERE / 'DONE').write_text(sig + '\n', encoding='utf-8')
    print(final_msg, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
