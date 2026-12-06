"""FedALA rotation contrasts under server and client batch normalization."""
from __future__ import annotations
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import csv
import hashlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from iotj_paths import REPO_ROOT as ROOT, DATA_ROOT
sys.path.insert(0, str(ROOT / "src/iotj/revision"))
from reference_checks import ReferenceChecks
import numpy as np

HERE = ROOT / 'results/revision/fedala'
EXP = ROOT / 'src/iotj'
ROTATION_CSV = ROOT / 'assets/published/personalization_rotation_losses.csv'
UNI_C24 = DATA_ROOT / 'processed/unified/CAPTURE-24'
SPL_C24 = DATA_ROOT / 'processed/split/CAPTURE-24'
TRAIN_ALGOS = DATA_ROOT / 'derived/train_algos'
INFER_ALGOS = DATA_ROOT / 'derived/infer'
ROT_KEYS = ('x60', 'y60', 'z60')
BOOT_SEED_NEW = 20261202
BOOT_SEED_ORIG = 20261109
N_BOOT = 2000
SIGNATURE_FILES = ('run_fedala.py',)


def read(p: Path):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def atomic_write_text(p: Path, text: str) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f'{p.name}.{os.getpid()}.tmp')
    tmp.write_text(text, encoding='utf-8')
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


def save(p: Path, value) -> None:
    atomic_write_text(p, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def signature() -> str:
    h = hashlib.sha256()
    for name in SIGNATURE_FILES:
        h.update(name.encode('utf-8'))
        h.update(b'\0')
        h.update((Path(__file__).with_name(name)).read_bytes())
        h.update(b'\0')
    h.update((ROOT / "src/iotj/revision/reference_checks.py").read_bytes())
    return h.hexdigest()


def interval(values, seed: int = BOOT_SEED_NEW, n_boot: int = N_BOOT) -> list[float]:
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5]).tolist()
    return [float(x.mean()), float(lo), float(hi)]


def bal_acc(pred: np.ndarray, y: np.ndarray, k: int = 6) -> float:
    cm = np.bincount(k * y.astype(int) + pred.astype(int), minlength=k * k).reshape(k, k).astype(float)
    ny = cm.sum(1)
    ok = ny > 0
    return 100.0 * float((np.diag(cm)[ok] / ny[ok]).mean())


def load_submission_fedala_csv() -> dict[int, dict[str, float]]:
    raw = ROTATION_CSV.read_text(encoding='utf-8-sig')
    out = {}
    for r in csv.DictReader(io.StringIO(raw)):
        if r['method'] == 'FedALA':
            out[int(r['seed'])] = {
                'benefit_before': float(r['benefit_before']),
                'benefit_after': float(r['benefit_after']),
                'drop': float(r['drop']),
                'ci_lower': float(r['ci_lower']),
                'ci_upper': float(r['ci_upper']),
            }
    assert set(out.keys()) == {0, 1, 2}
    return out


def summarize_three_seeds(per_seed_g_before, per_seed_g_after, per_seed_p_before, per_seed_p_after) -> dict:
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


def infer_fedala_seed(args: tuple[int, str]) -> dict:
    seed, sig = args
    out_path = HERE / 'units' / f'FedALA_seed{seed}.json'
    if out_path.exists():
        cached = read(out_path)
        if cached.get('fingerprint') == sig:
            ReferenceChecks().enforce(cached.get('reference_comparisons', []))
            return cached

    import torch
    assert torch.cuda.is_available(), 'CUDA required for FedALA GPU worker'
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

    seed_dir = TRAIN_ALGOS / 'FedALA' / 'TB_C24v2' / f'seed{seed}'
    seg5_done = read(seed_dir / 'seg5' / 'seg_done.json')
    seg5_args = read(seed_dir / 'seg5' / 'args.json')
    assert seg5_done['unit'] == f'pfl:FedALA:{seed}' and int(seg5_done['seg']) == 5 and int(seg5_done['rounds']) == 80
    assert int(seg5_args['seed']) == 50000 + seed
    argv = seg5_args['argv']
    assert argv[argv.index('-algo') + 1] == 'FedALA' and argv[argv.index('-gr') + 1] == '80'

    ck = torch.load(seed_dir / 'ckpt_r480.pt', map_location='cpu', weights_only=False)
    assert int(ck['round']) == 80 and ck['algorithm'] == 'FedALA' and ck['dataset'] == 'TB_C24v2' and int(ck['seed']) == 50000 + seed

    # Verify FedALA checkpoint structural invariants (MAJOR-2):
    # - server BN running_mean/running_var finite and running_var > 0;
    # - non-fc trainable parameters equal global_model across all 150 eval clients (layer_idx=2);
    # - client BN buffers genuinely differ from server BN buffers.
    gm = ck['global_model']
    bn_stat_keys = [k for k in gm if k.endswith(('running_mean', 'running_var'))]
    assert len(bn_stat_keys) > 0
    for k in bn_stat_keys:
        t = gm[k].float()
        assert torch.isfinite(t).all(), (seed, k)
        if k.endswith('running_var'):
            assert (t > 0).all(), (seed, k)
    non_fc_param_keys = [
        k for k in gm
        if not k.startswith('fc.') and not k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))
    ]
    bn_diff_clients = 0
    for u in users:
        cm = ck['clients'][cid_map[u]]['model']
        assert set(cm.keys()) == set(gm.keys()), (seed, u)
        for k in non_fc_param_keys:
            assert torch.equal(gm[k], cm[k]), (seed, u, k)
        if any(not torch.equal(gm[k], cm[k]) for k in bn_stat_keys):
            bn_diff_clients += 1
    assert bn_diff_clients == len(users), (seed, bn_diff_clients)

    gnet_srv = EM._net(gm, 6)
    assert gnet_srv is not None
    trans = dict(C0.transforms())

    @torch.no_grad()
    def forward_logits(model, x_win: np.ndarray, key: str) -> np.ndarray:
        assert not model.training and len(x_win) > 0
        w = x_win if key == 'identity' else (x_win @ trans[key].T).astype(np.float32)
        xin = np.ascontiguousarray(w.transpose(0, 2, 1)[:, :, None, :], dtype=np.float32)
        parts = []
        for i in range(0, len(xin), 2048):
            z = model(torch.from_numpy(xin[i:i + 2048]).to('cuda')).float()
            assert torch.isfinite(z).all()
            parts.append(z.cpu().numpy())
        return np.concatenate(parts, axis=0)

    gs_b, gs_a, gs_b_bal, gs_a_bal = [], [], [], []
    gc_b, gc_a, gc_b_bal, gc_a_bal = [], [], [], []
    p_b, p_a, p_b_bal, p_a_bal = [], [], [], []
    s_comm_b, s_comm_a = [], []
    ref_check_users = {'P001', 'P151'}
    checked_ref_users: set[str] = set()
    max_ref_diff = 0.0

    for u in users:
        with np.load(INFER_ALGOS / 'FedALA' / f'fed{seed}' / 'CAPTURE-24' / f'{u}.npz') as inf, \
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
            cid = cid_map[u]
            if u in ref_check_users:
                pm = EM.personal_module('FedALA', ck, cid, 6)
                for k in ('identity',) + ROT_KEYS:
                    zp = forward_logits(pm, x_sc, k)
                    diff = float(np.abs(zp - inf[f'pers__sc_src__{k}']).max())
                    max_ref_diff = max(max_ref_diff, diff)
                    assert diff < 1e-4 and int(np.sum(zp.argmax(1) != inf[f'pers__sc_src__{k}'].argmax(1))) == 0
                del pm
                checked_ref_users.add(u)

            acc_fn = lambda logits: 100.0 * float(np.mean(logits.argmax(1) == y))
            bacc_fn = lambda logits: bal_acc(logits.argmax(1), y, 6)

            # 1. Server global_model with server-aggregated BN
            z_srv_id = forward_logits(gnet_srv, x_sc, 'identity')
            z_srv_rot = [forward_logits(gnet_srv, x_sc, k) for k in ROT_KEYS]
            gs_b.append(acc_fn(z_srv_id))
            gs_a.append(float(np.mean([acc_fn(z) for z in z_srv_rot])))
            gs_b_bal.append(bacc_fn(z_srv_id))
            gs_a_bal.append(float(np.mean([bacc_fn(z) for z in z_srv_rot])))

            # 2. Archive global_module: server weights + client-local BN buffers
            gnet_cli = EM.global_module('FedALA', ck, 6, cid)
            assert gnet_cli is not None
            z_cli_id = forward_logits(gnet_cli, x_sc, 'identity')
            z_cli_rot = [forward_logits(gnet_cli, x_sc, k) for k in ROT_KEYS]
            del gnet_cli
            gc_b.append(acc_fn(z_cli_id))
            gc_a.append(float(np.mean([acc_fn(z) for z in z_cli_rot])))
            gc_b_bal.append(bacc_fn(z_cli_id))
            gc_a_bal.append(float(np.mean([bacc_fn(z) for z in z_cli_rot])))

            # 3. Cached personal predictions & common calibrated S
            zp_id = inf['pers__sc_src__identity']
            zp_rot = [inf[f'pers__sc_src__{k}'] for k in ROT_KEYS]
            p_b.append(acc_fn(zp_id))
            p_a.append(float(np.mean([acc_fn(z) for z in zp_rot])))
            p_b_bal.append(bacc_fn(zp_id))
            p_a_bal.append(float(np.mean([bacc_fn(z) for z in zp_rot])))

            s_comm_b.append(acc_fn(fa['S__sc_src__identity']))
            s_comm_a.append(float(np.mean([acc_fn(fa[f'S__sc_src__{k}']) for k in ROT_KEYS])))

    assert checked_ref_users == ref_check_users, (seed, checked_ref_users)

    ref = load_submission_fedala_csv()[seed]
    vs_comm_b = float(np.mean(np.array(p_b) - np.array(s_comm_b)))
    vs_comm_a = float(np.mean(np.array(p_a) - np.array(s_comm_a)))
    reference_checks = ReferenceChecks()
    reference_checks.check('benefit_before', vs_comm_b, ref['benefit_before'])
    reference_checks.check('benefit_after', vs_comm_a, ref['benefit_after'])
    reference_checks.check('paired_drop', vs_comm_b - vs_comm_a, ref['drop'])
    reference_checks.write(HERE / 'reference_comparisons' / f'FedALA_seed{seed}.json')

    del gnet_srv, ck
    torch.cuda.empty_cache()
    payload = dict(
        fingerprint=sig,
        algo='FedALA',
        seed=seed,
        reference_comparisons=reference_checks.records,
        users=users,
        ckpt_meta=dict(round=80, seed=50000 + seed, seg=5, total_rounds=480, bn_diff_clients=bn_diff_clients),
        checked_ref_users=sorted(checked_ref_users),
        max_ref_personal_logit_diff=max_ref_diff,
        g_srv_before=gs_b,
        g_srv_after=gs_a,
        g_srv_before_bal=gs_b_bal,
        g_srv_after_bal=gs_a_bal,
        g_cli_before=gc_b,
        g_cli_after=gc_a,
        g_cli_before_bal=gc_b_bal,
        g_cli_after_bal=gc_a_bal,
        p_before=p_b,
        p_after=p_a,
        p_before_bal=p_b_bal,
        p_after_bal=p_a_bal,
        s_common_before=s_comm_b,
        s_common_after=s_comm_a,
    )
    save(out_path, payload)
    return payload


def dry_check() -> int:
    """Validate required input files and their schemas."""
    clients_meta = read(DATA_ROOT / 'clients' / 'TB_C24v2' / 'clients.json')['clients']
    users = sorted(c['user'] for c in clients_meta if c['eval'])
    assert len(users) == 150 and 'P001' in users and 'P151' in users

    must_exist = [ROTATION_CSV, DATA_ROOT / 'clients' / 'TB_C24v2' / 'clients.json']
    for s in range(3):
        sd = TRAIN_ALGOS / 'FedALA' / 'TB_C24v2' / f'seed{s}'
        must_exist += [sd / 'ckpt_r480.pt', sd / 'seg5' / 'args.json', sd / 'seg5' / 'seg_done.json']
        for u in users:
            must_exist += [
                INFER_ALGOS / 'FedALA' / f'fed{s}' / 'CAPTURE-24' / f'{u}.npz',
                INFER_ALGOS / 'fedavg' / f'fed{s}' / 'CAPTURE-24' / f'{u}.npz',
            ]
    for u in users:
        must_exist += [UNI_C24 / f'{u}.npz', SPL_C24 / f'{u}.npz']

    missing = [str(p) for p in must_exist if not p.exists()]
    assert not missing, f'Missing {len(missing)}: {missing[:5]}'

    _ = load_submission_fedala_csv()
    with np.load(INFER_ALGOS / 'FedALA' / 'fed0' / 'CAPTURE-24' / 'P001.npz') as inf:
        for k in ('idx__sc_src', 'y__sc_src', 't__sc_src', 'pers__sc_src__identity') + tuple(f'pers__sc_src__{r}' for r in ROT_KEYS):
            assert k in inf.files
    with np.load(INFER_ALGOS / 'fedavg' / 'fed0' / 'CAPTURE-24' / 'P001.npz') as fa:
        for k in ('idx__sc_src', 'y__sc_src', 't__sc_src', 'S__sc_src__identity') + tuple(f'S__sc_src__{r}' for r in ROT_KEYS):
            assert k in fa.files
    with np.load(UNI_C24 / 'P001.npz') as uni, np.load(SPL_C24 / 'P001.npz') as spl:
        assert 'X' in uni.files and 't' in uni.files and 'yk' in spl.files

    import torch
    assert torch.cuda.is_available(), 'CUDA required'
    for s in range(3):
        sd = TRAIN_ALGOS / 'FedALA' / 'TB_C24v2' / f'seed{s}'
        s_done = read(sd / 'seg5' / 'seg_done.json')
        s_args = read(sd / 'seg5' / 'args.json')
        assert s_done['unit'] == f'pfl:FedALA:{s}' and int(s_done['seg']) == 5 and int(s_done['rounds']) == 80
        assert int(s_args['seed']) == 50000 + s and s_args['argv'][s_args['argv'].index('-algo') + 1] == 'FedALA'
        ck = torch.load(sd / 'ckpt_r480.pt', map_location='cpu', weights_only=False)
        assert int(ck['round']) == 80 and ck['algorithm'] == 'FedALA' and ck['dataset'] == 'TB_C24v2' and int(ck['seed']) == 50000 + s
        del ck

    print(f'DRY_CHECK_OK signature={signature()} checked_paths={len(must_exist)}', flush=True)
    return 0


def main() -> int:
    if '--dry-check' in sys.argv[1:]:
        return dry_check()

    sig = signature()

    t0 = time.time()
    unit_defs = [
        ('fedala_seed0', 'Round-480 seed 0'),
        ('fedala_seed1', 'Round-480 seed 1'),
        ('fedala_seed2', 'Round-480 seed 2'),
        ('summary', 'Compare both BN references'),
    ]
    unit_map = {k: dict(key=k, name=nm, state='waiting', status='waiting', done=0, total=1, start_ts=None, end_ts=None) for k, nm in unit_defs}
    events: list[str] = []

    def push(stage: str, msg: str | None = None, summ: str | None = None):
        if msg:
            events.append(f'{time.strftime("%H:%M:%S")} {msg}')
        dc = sum(1 for u in unit_map.values() if u['state'] == 'done')
        save(HERE / 'status.json', dict(
            title='FedALA reference models',
            stage=stage,
            updated_at=time.time(),
            units=list(unit_map.values()),
            events=events[-40:],
            summary=summ or f'{dc}/{len(unit_map)} complete',
        ))

    def mark(key: str, state: str):
        u = unit_map[key]
        now = time.time()
        if state == 'running' and u['start_ts'] is None:
            u['start_ts'] = now
        if state == 'done':
            u['end_ts'] = now
            u['done'] = u['total']
        u['state'] = state
        u['status'] = state

    for s in range(3):
        mark(f'fedala_seed{s}', 'running')
    push('Evaluate FedALA checkpoints', 'Evaluate FedALA checkpoints')

    with ProcessPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(infer_fedala_seed, (s, sig)): s for s in range(3)}
        for fut in as_completed(futs):
            s = futs[fut]
            res = fut.result()
            mark(f'fedala_seed{s}', 'done')
            push('Evaluate FedALA checkpoints', f'Evaluate FedALA checkpoints')

    mark('summary', 'running')
    push('Summarize both BN references', 'Summarize both BN references')
    units = [read(HERE / 'units' / f'FedALA_seed{s}.json') for s in range(3)]
    assert all(u['fingerprint'] == sig for u in units)
    assert [u['seed'] for u in units] == [0, 1, 2]
    assert len(units[0]['users']) == 150 and all(u['users'] == units[0]['users'] for u in units)

    out = dict(
        fingerprint=sig,
        algo='FedALA',
        elapsed_seconds=round(time.time() - t0, 2),
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        checked_ref_users=units[0]['checked_ref_users'],
        max_ref_personal_logit_diff=max(u['max_ref_personal_logit_diff'] for u in units),
        structural_note=(
            'In PFLlib, FedALA.send_models (serverala.py:70-74) overrides Server.send_models and invokes '
            'ALA.adaptive_local_aggregation (layer_idx=2), bypassing tb_main_sbn.py shared-BN broadcast: '
            'all non-fc trainable weights equal global_model bit-for-bit across all 150 eval clients, '
            'while each client keeps its own BN running buffers and adapts only fc.weight/fc.bias. '
            'Consequently: (1) own_global_server (_net(ck["global_model"])) is client-agnostic but combines '
            'ALA head adaptation with client-vs-server BN shift (and global weights were never trained under '
            'server-averaged BN); (2) own_global_client_bn (eval_models.global_module) isolates pure fc-head '
            'ALA adaptation because body weights and BN buffers match the personal model bit-for-bit, '
            'but relies on client-local BN statistics rather than a standalone server-only classifier.'
        ),
        own_global_server_acc=summarize_three_seeds(
            [u['g_srv_before'] for u in units],
            [u['g_srv_after'] for u in units],
            [u['p_before'] for u in units],
            [u['p_after'] for u in units],
        ),
        own_global_server_bal=summarize_three_seeds(
            [u['g_srv_before_bal'] for u in units],
            [u['g_srv_after_bal'] for u in units],
            [u['p_before_bal'] for u in units],
            [u['p_after_bal'] for u in units],
        ),
        own_global_client_bn_acc=summarize_three_seeds(
            [u['g_cli_before'] for u in units],
            [u['g_cli_after'] for u in units],
            [u['p_before'] for u in units],
            [u['p_after'] for u in units],
        ),
        own_global_client_bn_bal=summarize_three_seeds(
            [u['g_cli_before_bal'] for u in units],
            [u['g_cli_after_bal'] for u in units],
            [u['p_before_bal'] for u in units],
            [u['p_after_bal'] for u in units],
        ),
        common_calibrated_S_baseline=summarize_three_seeds(
            [u['s_common_before'] for u in units],
            [u['s_common_after'] for u in units],
            [u['p_before'] for u in units],
            [u['p_after'] for u in units],
        ),
    )
    save(HERE / 'fedala_r23_results.json', out)
    mark('summary', 'done')
    final_msg = f'Completed in {time.time() - t0:.1f} s'
    push('Complete', final_msg, summ=final_msg)
    atomic_write_text(HERE / 'DONE', sig + '\n')
    print(final_msg, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
