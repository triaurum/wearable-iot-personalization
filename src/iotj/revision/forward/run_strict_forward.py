"""CAPTURE-24 replay with strictly early adaptation and setting selection."""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'

import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from iotj_paths import REPO_ROOT as ROOT, DATA_ROOT
sys.path.insert(0, str(ROOT / "src/iotj/revision"))
from reference_checks import ReferenceChecks
import numpy as np

HERE = ROOT / 'results/revision/forward'
EXP = ROOT / 'src/iotj'
FIX = ROOT / 'results/decomposition'
CF_DIR = ROOT / 'results/standardization/results'
PRIOR_JSON = ROOT / 'results/calibration/reference_priors.json'

UNI = DATA_ROOT / 'processed/unified/CAPTURE-24'
SPL = DATA_ROOT / 'processed/split/CAPTURE-24'
MODELS = DATA_ROOT / 'derived/main/ff/models'
FCACHE = DATA_ROOT / 'derived/main/fcache/ffy'
SENS_FC = DATA_ROOT / 'derived/sensor/fc/ffy'

sys.path.insert(0, str(EXP / 'candidates'))
import fin_core as C  # noqa: E402
import a1_main as A  # noqa: E402

BOOT_SEED_NEW = 20261202
BOOT_SEED_ORIG = 20261109
N_BOOT = 2000
GPU_WORKERS = 3
CPU_WORKERS = 28
GRID = [(ep, lr) for lr in C.LRS for ep in C.SNAPS]
SIGNATURE_FILES = ('run_strict_forward.py',)
TRAIN_CAP = 2000
CAP_ENR = 600
WIN_SEC = 10.0


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def save_json(p: Path, value) -> None:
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


def write_npz(p: Path, **values) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f'{p.name}.{os.getpid()}.tmp.npz')
    with tmp.open('wb') as f:
        np.savez(f, **values)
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


def npz_has_sig(p: Path, sig: str) -> bool:
    if not p.exists():
        return False
    try:
        with np.load(p) as z:
            return 'fingerprint' in z.files and str(z['fingerprint']) == sig
    except Exception:
        return False


def signature() -> str:
    h = hashlib.sha256()
    for name in SIGNATURE_FILES:
        h.update(name.encode('utf-8'))
        h.update(b'\0')
        h.update((Path(__file__).with_name(name)).read_bytes())
        h.update(b'\0')
    h.update((ROOT / "src/iotj/revision/reference_checks.py").read_bytes())
    return h.hexdigest()


def model_file(seed: int, fold: int) -> Path:
    return MODELS / f'fold{fold}' / 'G_sbn.pt' if seed == 0 else MODELS / f'seed{seed}' / f'fold{fold}' / 'G_sbn.pt'


def load_kmap() -> np.ndarray:
    meta = read_json(UNI / 'meta.json')
    sm = read_json(SPL / 'split_meta.json')
    labels = meta['labels']
    keep = [labels.index(c) for c in sm['classes']]
    kmap = np.full(len(labels), -1, dtype=np.int16)
    kmap[keep] = np.arange(len(keep), dtype=np.int16)
    return kmap


def q_for_fold(fold: int) -> np.ndarray:
    recs = [r for r in read_json(PRIOR_JSON) if r['dataset'] == 'CAPTURE-24' and r['base'] == 'ffy' and r['group'] == fold]
    assert len(recs) == 1, fold
    vc = np.array(recs[0]['virtual_counts'], dtype=np.float64)
    q = vc / vc.sum()
    assert np.all(q > 0) and np.allclose(q, recs[0]['effective_sampling_prior'], rtol=0, atol=1e-15)
    return q


def split_contiguous(idx: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = idx[np.argsort(t[idx], kind='stable')]
    n = len(o)
    ntr = int(round(0.35 * n))
    nen = int(round(0.25 * n))
    part = np.full(n, 2, dtype=np.int8)
    part[:ntr] = 0
    part[ntr:ntr + nen] = 1
    return o, part


def cap_train(idx: np.ndarray, t: np.ndarray, cap: int = TRAIN_CAP) -> np.ndarray:
    idx = idx[np.argsort(t[idx], kind='stable')]
    if len(idx) <= cap:
        return idx
    k = math.ceil(len(idx) / cap)
    return idx[::k]


def even_cap(idx: np.ndarray, t: np.ndarray, cap: int = CAP_ENR) -> np.ndarray:
    idx = idx[np.argsort(t[idx], kind='stable')]
    if len(idx) <= cap:
        return idx
    return idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]


def build_early_pools(t: np.ndarray, yk: np.ndarray, mode: str, freeze_cut: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (tr_early_idx, enr_early_idx, cut) for one user."""
    s_idx = np.where(yk >= 0)[0]
    assert len(s_idx) > 0
    t0 = float(t[s_idx].min())
    cut = (t0 + 3.0 * 14400.0) if freeze_cut is None else float(freeze_cut)
    cut11 = cut - 3600.0

    if mode == 'production_full_cap':
        part = np.full(len(t), -1, dtype=np.int8)
        per = np.floor((t[s_idx] - t0) / 14400.0).astype(int)
        for pk in np.unique(per):
            sub = s_idx[per == pk]
            o, p = split_contiguous(sub, t)
            part[o] = p
        tr_all = cap_train(np.where(part == 0)[0], t, TRAIN_CAP)
        enr_all = even_cap(np.where(part == 1)[0], t, CAP_ENR)
        return tr_all[t[tr_all] < cut11], enr_all[t[enr_all] < cut11], cut

    if mode == 'strict_pre11':
        early = s_idx[t[s_idx] + WIN_SEC <= cut11]
        part = np.full(len(t), -1, dtype=np.int8)
        if len(early) > 0:
            per = np.floor((t[early] - t0) / 14400.0).astype(int)
            for pk in np.unique(per):
                sub = early[per == pk]
                o, p = split_contiguous(sub, t)
                part[o] = p
        tr_e = cap_train(np.where(part == 0)[0], t, TRAIN_CAP)
        enr_e = even_cap(np.where(part == 1)[0], t, CAP_ENR)
        return tr_e, enr_e, cut

    if mode == 'pre12_early_cap':
        pre12 = s_idx[t[s_idx] + WIN_SEC <= cut]
        part = np.full(len(t), -1, dtype=np.int8)
        if len(pre12) > 0:
            per = np.floor((t[pre12] - t0) / 14400.0).astype(int)
            for pk in np.unique(per):
                sub = pre12[per == pk]
                o, p = split_contiguous(sub, t)
                part[o] = p
        tr_e = cap_train(np.where((part == 0) & (t + WIN_SEC <= cut11))[0], t, TRAIN_CAP)
        enr_e = even_cap(np.where((part == 1) & (t + WIN_SEC <= cut11))[0], t, CAP_ENR)
        return tr_e, enr_e, cut

    raise ValueError(mode)


def interval(values, seed: int = BOOT_SEED_NEW, n_boot: int = N_BOOT) -> list[float]:
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5]).tolist()
    return [float(x.mean()), float(lo), float(hi)]


def dual_ci(values) -> dict:
    c_new = interval(values, BOOT_SEED_NEW)
    c_orig = interval(values, BOOT_SEED_ORIG)
    return dict(mean=c_new[0], seed_20261202=c_new, seed_20261109=c_orig)


def dist_summary(values, direction_note: str) -> dict:
    """Neutral signed-difference summary: pos (> +1e-10), tie (<= 1e-10), neg (< -1e-10)."""
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    q25, q50, q75 = np.percentile(x, [25, 50, 75]).tolist()
    c_new = interval(x, BOOT_SEED_NEW)
    c_orig = interval(x, BOOT_SEED_ORIG)
    return dict(
        direction_note=direction_note,
        n=int(len(x)),
        mean=c_new[0],
        ci_20261202=c_new[1:],
        ci_20261109=c_orig[1:],
        min=float(x.min()),
        q25=float(q25),
        median=float(q50),
        q75=float(q75),
        iqr=float(q75 - q25),
        max=float(x.max()),
        pos=int(np.sum(x > 1e-10)),
        tie=int(np.sum(np.abs(x) <= 1e-10)),
        neg=int(np.sum(x < -1e-10)),
    )


def cf_metrics_from_conf(cf_s: np.ndarray, cf_p: np.ndarray, train_counts: np.ndarray, min_test: int = 5) -> dict:
    test_counts = cf_s.sum(axis=1).astype(np.float64)
    assert np.array_equal(test_counts, cf_p.sum(axis=1).astype(np.float64))
    n_test = float(test_counts.sum())
    n_train = float(train_counts.sum())
    acc_s = 100.0 * float(np.trace(cf_s)) / n_test
    acc_p = 100.0 * float(np.trace(cf_p)) / n_test
    obs = acc_p - acc_s
    take = (test_counts >= min_test) & (train_counts > 0)
    assert take.any()
    rec_s = 100.0 * np.diag(cf_s)[take] / test_counts[take]
    rec_p = 100.0 * np.diag(cf_p)[take] / test_counts[take]
    dg = rec_p - rec_s
    w_test = test_counts[take] / test_counts[take].sum()
    w_train = train_counts[take] / train_counts[take].sum()
    seen = float(np.sum(w_test * dg))
    std = float(np.sum(w_train * dg))
    return dict(
        selected_classes=np.flatnonzero(take).tolist(),
        test_coverage=float(test_counts[take].sum() / n_test),
        train_coverage=float(train_counts[take].sum() / n_train),
        obs=float(obs),
        seen=seen,
        std=std,
    )


# ---------------------------------------------------------------- Unit 01: Future-data invariance audit (isolated subprocess)
def run_invariance_audit(sig: str) -> dict:
    out_file = HERE / 'invariance_audit.json'
    if out_file.exists():
        cached = read_json(out_file)
        if cached.get('fingerprint') == sig:
            ReferenceChecks().enforce(cached.get('reference_comparisons', []))
            return cached

    import torch
    sys.path.insert(0, str(EXP / 'testbed/evaluation'))
    import eval_models as EM

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    EM.DEV = 'cuda'

    kmap = load_kmap()
    unkept_raw_cls = int(np.flatnonzero(kmap < 0)[0])
    keep_raw_cls = [int(np.flatnonzero(kmap == 0)[0]), int(np.flatnonzero(kmap == 1)[0])]
    eval_users = C.c24_users()
    folds = C.folds(eval_users)
    fold_of = {u: fi for fi, grp in enumerate(folds) for u in grp}
    with np.load(FIX / 'units' / 'C24__ffy__0__cut.npz') as u0:
        cut_users = u0['users'].tolist()

    # Cohort-wide cap & block-2 impact counts across all 149 users
    hit_tr_full = hit_enr_full = strict_hit_tr = strict_hit_enr = 0
    block2_has_post11 = block2_cutpoint_changed = 0
    diff_tr_strict = diff_enr_strict = straddle_11 = straddle_12 = 0
    tr_orig_lens, tr_strict_lens, enr_orig_lens, enr_strict_lens = [], [], [], []
    for u in cut_users:
        with np.load(UNI / f'{u}.npz') as zu, np.load(SPL / f'{u}.npz') as zs:
            t, y = zu['t'], zu['y']
            yk = kmap[y.astype(int)]
            assert np.array_equal(yk, zs['yk'])
        s_idx = np.where(yk >= 0)[0]
        t0 = float(t[s_idx].min())
        cut = t0 + 3.0 * 14400.0
        cut11 = cut - 3600.0
        if np.any((t[s_idx] < cut11) & (t[s_idx] + WIN_SEC > cut11)):
            straddle_11 += 1
        if np.any((t[s_idx] < cut) & (t[s_idx] + WIN_SEC > cut)):
            straddle_12 += 1
        part = np.full(len(t), -1, dtype=np.int8)
        per = np.floor((t[s_idx] - t0) / 14400.0).astype(int)
        for pk in np.unique(per):
            sub = s_idx[per == pk]
            o, p = split_contiguous(sub, t)
            part[o] = p
        b2 = s_idx[per == 2]
        b2_pre11 = b2[t[b2] + WIN_SEC <= cut11]
        if len(b2) > len(b2_pre11):
            block2_has_post11 += 1
            o_f, p_f = split_contiguous(b2, t)
            o_p, p_p = split_contiguous(b2_pre11, t)
            if not (np.array_equal(o_f[(p_f == 0) & (t[o_f] + WIN_SEC <= cut11)], o_p[p_p == 0])
                    and np.array_equal(o_f[(p_f == 1) & (t[o_f] + WIN_SEC <= cut11)], o_p[p_p == 1])):
                block2_cutpoint_changed += 1

        if int((part == 0).sum()) > TRAIN_CAP:
            hit_tr_full += 1
        if int((part == 1).sum()) > CAP_ENR:
            hit_enr_full += 1

        # Count strict_pre11 internal pre-cap triggers
        early = s_idx[t[s_idx] + WIN_SEC <= cut11]
        p_s = np.full(len(t), -1, dtype=np.int8)
        per_e = np.floor((t[early] - t0) / 14400.0).astype(int)
        for pk in np.unique(per_e):
            sub = early[per_e == pk]
            o, p = split_contiguous(sub, t)
            p_s[o] = p
        if int((p_s == 0).sum()) > TRAIN_CAP:
            strict_hit_tr += 1
        if int((p_s == 1).sum()) > CAP_ENR:
            strict_hit_enr += 1

        tr_p, enr_p, _ = build_early_pools(t, yk, 'production_full_cap')
        tr_s, enr_s, _ = build_early_pools(t, yk, 'strict_pre11')
        tr_orig_lens.append(len(tr_p))
        tr_strict_lens.append(len(tr_s))
        enr_orig_lens.append(len(enr_p))
        enr_strict_lens.append(len(enr_s))
        if not np.array_equal(tr_p, tr_s):
            diff_tr_strict += 1
        if not np.array_equal(enr_p, enr_s):
            diff_enr_strict += 1

    # 9-perturbation full-pipeline invariance tests on 3 representative cap-regime users
    reps = [('hits_both_caps', 'P038'), ('hits_enr_only', 'P021'), ('hits_neither_cap', 'P052')]

    @torch.no_grad()
    def extract_feat(model, X_arr: np.ndarray, ids: np.ndarray) -> np.ndarray:
        xw = np.ascontiguousarray(X_arr[ids].transpose(0, 2, 1)[:, :, None, :], dtype=np.float32)
        out = []
        for i in range(0, len(xw), 2048):
            out.append(model.base(torch.from_numpy(xw[i:i + 2048]).to('cuda')).float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def eval_full_pipeline(model, W0, b0, q, ui, X_arr, y_arr, t_arr, mode, expected_cut):
        yk = kmap[y_arr.astype(int)]
        tr_ids, enr_ids, cut_calc = build_early_pools(t_arr, yk, mode, freeze_cut=None)
        assert abs(cut_calc - expected_cut) < 1e-9, (mode, cut_calc, expected_cut)
        F_tr = extract_feat(model, X_arr, tr_ids)
        F_enr = extract_feat(model, X_arr, enr_ids)
        y_tr, y_enr = yk[tr_ids].astype(int), yk[enr_ids].astype(int)
        tc = np.bincount(y_tr, minlength=6).astype(np.float64)
        adj = C.prior_u(tc) - np.log(q)
        S_tr = C.lin(F_tr, W0, b0)
        S_enr = C.lin(F_enr, W0, b0)
        z0, zb = np.zeros_like(W0), np.zeros_like(b0)
        lseed = C.lseed(ui)
        val_P, val_Sh, val_Sah = [], [], []
        Wp10 = bp10 = Wh10 = bh10 = None
        for lr in C.LRS:
            fit_P = C.train_linear(F_tr, y_tr, W0, b0, None, lseed, lr, C.SNAPS)
            fit_h = C.train_linear(F_tr, y_tr, z0, zb, S_tr + adj, lseed, lr, C.SNAPS)
            for ep in C.SNAPS:
                wp, bp = fit_P[ep]
                wh, bh = fit_h[ep]
                if lr == 0.05 and ep == 10:
                    Wp10, bp10, Wh10, bh10 = wp, bp, wh, bh
                h_e = C.lin(F_enr, wh, bh)
                val_P.append(100.0 * float(np.mean(C.lin(F_enr, wp, bp).argmax(1) == y_enr)))
                val_Sh.append(100.0 * float(np.mean((S_enr + h_e).argmax(1) == y_enr)))
                val_Sah.append(100.0 * float(np.mean((S_enr + adj + h_e).argmax(1) == y_enr)))
        return dict(
            tr_ids=tr_ids, enr_ids=enr_ids, F_tr=F_tr, F_enr=F_enr, adj=adj,
            Wp=Wp10, bp=bp10, Wh=Wh10, bh=bh10,
            val_P=np.array(val_P), val_Sh=np.array(val_Sh), val_Sah=np.array(val_Sah),
        )

    cases = {}
    for regime, u in reps:
        fi = fold_of[u]
        ui = eval_users.index(u)
        m = EM._net(torch.load(model_file(0, fi), map_location='cpu', weights_only=False), 6)
        head = m.head if hasattr(m, 'head') else m.fc
        W0, b0 = head.weight.detach().cpu().numpy(), head.bias.detach().cpu().numpy()
        q = q_for_fold(fi)
        with np.load(UNI / f'{u}.npz') as zu:
            X, y, t = zu['X'], zu['y'], zu['t']
        yk0 = kmap[y.astype(int)]
        s_idx0 = np.where(yk0 >= 0)[0]
        cut0 = float(t[s_idx0].min()) + 3.0 * 14400.0
        cut11 = cut0 - 3600.0
        cases[regime] = {'user': u, 'fold': fi, 'modes': {}}

        for mode in ('production_full_cap', 'pre12_early_cap', 'strict_pre11'):
            base = eval_full_pipeline(m, W0, b0, q, ui, X, y, t, mode, cut0)
            rep = eval_full_pipeline(m, W0, b0, q, ui, X, y, t, mode, cut0)

            # 2. Exact truncation at cut11 (drop all windows ending after 11h)
            m_cut11 = (t + WIN_SEC <= cut11)
            res_cut11 = eval_full_pipeline(m, W0, b0, q, ui, X[m_cut11], y[m_cut11], t[m_cut11], mode, cut0)

            # 3. Truncate late (>=12h) to 14h
            m_14h = t < (cut0 + 2.0 * 3600.0)
            res_trunc = eval_full_pipeline(m, W0, b0, q, ui, X[m_14h], y[m_14h], t[m_14h], mode, cut0)

            # 4. Append 2000 late windows after recording end
            late_mask = t >= cut0
            n_add = min(2000, int(late_mask.sum()))
            t_add = t.max() + WIN_SEC * np.arange(1, n_add + 1)
            res_app = eval_full_pipeline(
                m, W0, b0, q, ui,
                np.concatenate([X, X[late_mask][:n_add]], axis=0),
                np.concatenate([y, y[late_mask][:n_add]], axis=0),
                np.concatenate([t, t_add], axis=0),
                mode, cut0,
            )

            # 5. Perturb [11h-10s, 12h) interval (drop half of windows ending after 11h & before 12h, flip remaining signals/labels)
            m_buf = (t + WIN_SEC > cut11) & (t < cut0)
            buf_ids = np.where(m_buf)[0]
            keep_buf = np.ones(len(t), dtype=bool)
            keep_buf[buf_ids[::2]] = False
            X_buf, y_buf, t_buf = X.copy(), y.copy(), t.copy()
            X_buf[m_buf] = -X_buf[m_buf]
            y_buf[m_buf] = keep_raw_cls[0]
            res_buf = eval_full_pipeline(m, W0, b0, q, ui, X_buf[keep_buf], y_buf[keep_buf], t_buf[keep_buf], mode, cut0)

            # 6. Change late (>=12h) labels within retained classes
            y_lchg = y.copy()
            y_lchg[(t >= cut0) & (yk0 >= 0)] = keep_raw_cls[0]
            res_lchg = eval_full_pipeline(m, W0, b0, q, ui, X, y_lchg, t, mode, cut0)

            # 7. Flip late (>=12h) kept <-> unkept classes (changes total retained window count after 12h)
            y_ku = y.copy()
            late_kept = np.where((t >= cut0) & (yk0 >= 0))[0]
            y_ku[late_kept[::2]] = unkept_raw_cls
            res_ku = eval_full_pipeline(m, W0, b0, q, ui, X, y_ku, t, mode, cut0)

            # 8. Change late (>=12h) signals only
            X_fchg = X.copy()
            X_fchg[t >= cut0] = -X_fchg[t >= cut0]
            res_fchg = eval_full_pipeline(m, W0, b0, q, ui, X_fchg, y, t, mode, cut0)

            # 9. Positive control: flip 50 early (<11h) training labels
            y_pos = y.copy()
            eids = base['tr_ids'][:50]
            y_pos[eids] = np.where(y_pos[eids] == keep_raw_cls[0], keep_raw_cls[1], keep_raw_cls[0])
            res_pos = eval_full_pipeline(m, W0, b0, q, ui, X, y_pos, t, mode, cut0)

            rows = {}
            for cname, res in [
                ('01_repeat_identical', rep),
                ('02_truncate_exact_cut11', res_cut11),
                ('03_truncate_late_to_14h', res_trunc),
                ('04_append_late_2000w', res_app),
                ('05_perturb_11h_to_12h_buffer', res_buf),
                ('06_change_late_labels_only', res_lchg),
                ('07_flip_late_kept_unkept', res_ku),
                ('08_change_late_signals_only', res_fchg),
                ('09_positive_control_early_labels', res_pos),
            ]:
                tr_same = bool(np.array_equal(base['tr_ids'], res['tr_ids']))
                enr_same = bool(np.array_equal(base['enr_ids'], res['enr_ids']))
                df_tr = float(np.abs(base['F_tr'] - res['F_tr']).max()) if (tr_same and base['F_tr'].shape == res['F_tr'].shape) else -1.0
                df_enr = float(np.abs(base['F_enr'] - res['F_enr']).max()) if (enr_same and base['F_enr'].shape == res['F_enr'].shape) else -1.0
                dadj = float(np.abs(base['adj'] - res['adj']).max())
                dwp = float(np.abs(base['Wp'] - res['Wp']).max())
                dbp = float(np.abs(base['bp'] - res['bp']).max())
                dwh = float(np.abs(base['Wh'] - res['Wh']).max())
                dbh = float(np.abs(base['bh'] - res['bh']).max())
                dv_grid = float(max(
                    np.abs(base['val_P'] - res['val_P']).max(),
                    np.abs(base['val_Sh'] - res['val_Sh']).max(),
                    np.abs(base['val_Sah'] - res['val_Sah']).max(),
                ))
                rows[cname] = dict(
                    tr_n=int(len(res['tr_ids'])),
                    enr_n=int(len(res['enr_ids'])),
                    tr_same=tr_same,
                    enr_same=enr_same,
                    max_dF_tr=df_tr,
                    max_dF_enr=df_enr,
                    max_dadj=dadj,
                    max_dWp=dwp,
                    max_dbp=dbp,
                    max_dWh=dwh,
                    max_dbh=dbh,
                    max_dValGrid16=dv_grid,
                )
                if mode == 'strict_pre11' and cname != '09_positive_control_early_labels':
                    assert tr_same and enr_same and df_tr == 0.0 and df_enr == 0.0 and dadj == 0.0 and dwp == 0.0 and dbp == 0.0 and dwh == 0.0 and dbh == 0.0 and dv_grid == 0.0, (regime, cname, rows[cname])
                if cname == '09_positive_control_early_labels':
                    assert dwp > 1e-3, (regime, mode, dwp)
            cases[regime]['modes'][mode] = dict(
                base_tr_n=int(len(base['tr_ids'])),
                base_enr_n=int(len(base['enr_ids'])),
                tests=rows,
            )

    torch.cuda.empty_cache()
    result = dict(
        fingerprint=sig,
        cohort_149_stats=dict(
            n=len(cut_users),
            hit_train_cap_full_recording=int(hit_tr_full),
            hit_enr_cap_full_recording=int(hit_enr_full),
            strict_pre11_internal_hit_train_cap=int(strict_hit_tr),
            strict_pre11_internal_hit_enr_cap=int(strict_hit_enr),
            block2_has_post11_windows=int(block2_has_post11),
            block2_cutpoint_changed_by_pre11=int(block2_cutpoint_changed),
            early_tr_pool_changed_by_strict_pre11=int(diff_tr_strict),
            early_enr_pool_changed_by_strict_pre11=int(diff_enr_strict),
            users_straddling_11h_window_end=int(straddle_11),
            users_straddling_12h_window_end=int(straddle_12),
            orig_early_tr_quantiles=np.percentile(tr_orig_lens, [0, 25, 50, 75, 100]).tolist(),
            strict_pre11_tr_quantiles=np.percentile(tr_strict_lens, [0, 25, 50, 75, 100]).tolist(),
            orig_early_enr_quantiles=np.percentile(enr_orig_lens, [0, 25, 50, 75, 100]).tolist(),
            strict_pre11_enr_quantiles=np.percentile(enr_strict_lens, [0, 25, 50, 75, 100]).tolist(),
        ),
        representative_cases=cases,
        strict_pre11_all_8_future_and_buffer_tests_zero_diff=True,
    )
    save_json(out_file, result)
    return result


# ---------------------------------------------------------------- Units 02-16: GPU feature extraction (15 fold models)
def gpu_extract_fold(args: tuple[int, int, str]) -> dict:
    seed, fold, sig = args
    fdir = HERE / 'feat_units' / f's{seed}_f{fold}'
    meta_file = fdir / 'fold_meta.json'
    if meta_file.exists():
        cached = read_json(meta_file)
        if cached.get('fingerprint') == sig and npz_has_sig(fdir / 'fold_features.npz', sig):
            return cached

    import torch
    sys.path.insert(0, str(EXP / 'testbed/evaluation'))
    import eval_models as EM

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    EM.DEV = 'cuda'

    kmap = load_kmap()
    eval_users = C.c24_users()
    folds = C.folds(eval_users)
    held_out = set(folds[fold])

    m = EM._net(torch.load(model_file(seed, fold), map_location='cpu', weights_only=False), 6)
    head = m.head if hasattr(m, 'head') else m.fc
    W0 = head.weight.detach().cpu().numpy().astype(np.float32)
    b0 = head.bias.detach().cpu().numpy().astype(np.float32)
    q_virt = q_for_fold(fold)

    @torch.no_grad()
    def extract_batch(X_sel: np.ndarray) -> np.ndarray:
        if len(X_sel) == 0:
            return np.zeros((0, 64), dtype=np.float32)
        xw = np.ascontiguousarray(X_sel.transpose(0, 2, 1)[:, :, None, :], dtype=np.float32)
        parts = []
        for i in range(0, len(xw), 2048):
            parts.append(m.base(torch.from_numpy(xw[i:i + 2048]).to('cuda')).float().cpu().numpy())
        out = np.concatenate(parts, axis=0)
        assert np.isfinite(out).all() and out.shape == (len(X_sel), 64)
        return out

    packed: dict[str, np.ndarray] = {
        'fingerprint': np.array(sig),
        'W0': W0,
        'b0': b0,
        'q_virt': q_virt,
    }
    checked_count = 0
    max_feat_err = 0.0

    for u in eval_users:
        with np.load(UNI / f'{u}.npz') as zu, np.load(SPL / f'{u}.npz') as zs:
            t, y, X = zu['t'], zu['y'], zu['X']
            yk = kmap[y.astype(int)]
            assert np.array_equal(yk, zs['yk'])

        tr_s, enr_s, _ = build_early_pools(t, yk, 'strict_pre11')
        tr_p12, enr_p12, _ = build_early_pools(t, yk, 'pre12_early_cap')

        union_ids = np.unique(np.concatenate([tr_s, enr_s, tr_p12, enr_p12]))
        F_union = extract_batch(X[union_ids])
        pos = {int(gid): loc for loc, gid in enumerate(union_ids.tolist())}
        map_idx = lambda arr: np.array([pos[int(g)] for g in arr.tolist()], dtype=np.int32)

        # Verify ALL 30 held-out users per fold against archived fcache F_tr and W/b
        if u in held_out:
            with np.load(FCACHE / f'fed{seed}' / f'{u}.npz') as fc:
                assert np.array_equal(fc['W'], W0) and np.array_equal(fc['b'], b0)
                t_arch = fc['t_tr']
                t_u = t[union_ids]
                t_map = {float(tv): idx for idx, tv in enumerate(t_u.tolist())}
                matched_u, matched_a = [], []
                for ai, tv in enumerate(t_arch.tolist()):
                    if float(tv) in t_map:
                        matched_a.append(ai)
                        matched_u.append(t_map[float(tv)])
                assert len(matched_a) >= 50, (seed, fold, u, len(matched_a))
                err = float(np.abs(F_union[matched_u] - fc['F_tr'][matched_a]).max())
                max_feat_err = max(max_feat_err, err)
                assert err <= 1e-5, (seed, fold, u, err)
                checked_count += 1

        packed[f'{u}__F'] = F_union
        packed[f'{u}__y'] = yk[union_ids].astype(np.int16)
        packed[f'{u}__s_tr'] = map_idx(tr_s)
        packed[f'{u}__s_enr'] = map_idx(enr_s)
        packed[f'{u}__p12_tr'] = map_idx(tr_p12)
        packed[f'{u}__p12_enr'] = map_idx(enr_p12)

    assert checked_count == len(held_out) == 30, (seed, fold, checked_count)
    fdir.mkdir(parents=True, exist_ok=True)
    write_npz(fdir / 'fold_features.npz', **packed)
    torch.cuda.empty_cache()
    meta = dict(fingerprint=sig, seed=seed, fold=fold, n_users=len(eval_users), checked_held_out=checked_count, max_feat_err=max_feat_err)
    save_json(meta_file, meta)
    return meta


# ---------------------------------------------------------------- Unit 17: Baseline hard reproduction gate
def verify_baseline_gate(sig: str) -> dict:
    out_file = HERE / 'baseline_gate.json'
    if out_file.exists():
        cached = read_json(out_file)
        if cached.get('fingerprint') == sig:
            ReferenceChecks().enforce(cached.get('reference_comparisons', []))
            return cached

    reference_checks = ReferenceChecks()
    cut_users_ref = None
    per_seed_acc = []
    per_seed_all_gain = []
    per_seed_cut_gain = []
    per_seed_cf = []
    total_sc_windows = None

    for s in range(3):
        with np.load(FIX / 'units' / f'C24__ffy__{s}__cut.npz') as zc, \
             np.load(FIX / 'units' / f'C24__ffy__{s}__all.npz') as za:
            users_c = zc['users'].tolist()
            users_a = za['users'].tolist()
            assert len(users_c) == 149 and len(users_a) == 150
            if cut_users_ref is None:
                cut_users_ref = users_c
            assert users_c == cut_users_ref
            nsc = int(zc['nsc'].sum())
            reference_checks.check(f'seed{s}.scoring_windows', nsc, 80004, atol=0)
            total_sc_windows = nsc

            cells = zc['cells'].tolist()
            iS, iG, iSh, iP = [cells.index(c) for c in ('S', 'G', 'Sh', 'P')]
            mc = zc['m'][:, 0, :, 0]
            per_seed_acc.append(mc[:, [iS, iG, iSh, iP]])
            per_seed_cut_gain.append(mc[:, iP] - mc[:, iS])

            idx_late = za['names'].tolist().index('identity_late')
            a_map = {u: idx for idx, u in enumerate(users_a)}
            ma = np.array([za['m'][a_map[u], idx_late, :, 0] for u in users_c], dtype=float)
            per_seed_all_gain.append(ma[:, iP] - ma[:, iS])

            cf_s_arr = zc['cf'][:, 0, iS]
            cf_p_arr = zc['cf'][:, 0, iP]
            row_cf = []
            for ui, u in enumerate(users_c):
                ref_cf = read_json(CF_DIR / f'CF_CAPTURE-24_ffy_{s}_{u}.json')
                tc = np.array(ref_cf['train_class_counts'], dtype=np.float64)
                recalc = cf_metrics_from_conf(cf_s_arr[ui], cf_p_arr[ui], tc, min_test=5)
                it5 = ref_cf['thresholds']['5']
                assert recalc['selected_classes'] == it5['selected_classes']
                assert abs(recalc['obs'] - float(ref_cf['obs'])) < 1e-10
                assert abs(recalc['seen'] - float(it5['seen'])) < 1e-10
                assert abs(recalc['std'] - float(it5['std'])) < 1e-10
                assert abs(recalc['test_coverage'] - float(it5['test_coverage'])) < 1e-12
                assert abs(recalc['train_coverage'] - float(it5['train_coverage'])) < 1e-12
                row_cf.append([recalc['test_coverage'], recalc['train_coverage'], recalc['obs'], recalc['seen'], recalc['std']])
            per_seed_cf.append(row_cf)

    acc_mean = np.mean(per_seed_acc, axis=0)
    s_m, g_m, sh_m, p_m = acc_mean.mean(axis=0).tolist()
    reference_checks.check('early_candidate_accuracies', [s_m, g_m, sh_m, p_m], [64.10, 58.81, 65.61, 61.80], decimals=2)
    all_gain_u = np.mean(per_seed_all_gain, axis=0)
    cut_gain_u = np.mean(per_seed_cut_gain, axis=0)
    reference_checks.check('all_period_benefit', float(all_gain_u.mean()), 7.38, decimals=2)
    reference_checks.check('early_benefit', float(cut_gain_u.mean()), -2.30, decimals=2)

    cf_stack = np.array(per_seed_cf, dtype=float)
    cf_u = cf_stack.mean(axis=0)
    reference_checks.check('standardization_steps', cf_u[:, 2:].mean(axis=0), [-2.30, 2.09, 4.72], decimals=2)
    reference_checks.write(HERE / 'reference_comparisons' / 'forward_baseline.json')

    gate = dict(
        fingerprint=sig,
        n_users=149,
        total_scoring_windows=total_sc_windows,
        orig_early_means=dict(S=s_m, G=g_m, Sh=sh_m, P=p_m, P_minus_S=float(cut_gain_u.mean())),
        orig_all_period_P_minus_S=float(all_gain_u.mean()),
        orig_cf_all=dict(
            obs=float(cf_u[:, 2].mean()),
            seen=float(cf_u[:, 3].mean()),
            std=float(cf_u[:, 4].mean()),
        ),
        gate_passed=True,
        gate_scope='Consistency of current cached predictions and confusion matrices',
        matches_published_reference=all(row['matches_reference'] for row in reference_checks.records),
        reference_comparisons=reference_checks.records,
    )
    save_json(out_file, gate)
    return gate


# ---------------------------------------------------------------- Unit 18: CPU Grid Search + Evaluation (resumable)
def _grid_worker(args: tuple[int, int, str, str, str]) -> dict:
    seed, fold, u, pool_prefix, sig = args
    eval_users = C.c24_users()
    ui = eval_users.index(u)
    with np.load(HERE / 'feat_units' / f's{seed}_f{fold}' / 'fold_features.npz') as fz:
        assert str(fz['fingerprint']) == sig
        W0, b0, q = fz['W0'], fz['b0'], fz['q_virt']
        F_all = fz[f'{u}__F']
        y_all = fz[f'{u}__y'].astype(int)
        tr_loc = fz[f'{u}__{pool_prefix}_tr']
        enr_loc = fz[f'{u}__{pool_prefix}_enr']

    F_tr, y_tr = F_all[tr_loc], y_all[tr_loc]
    F_enr, y_enr = F_all[enr_loc], y_all[enr_loc]
    eligible = bool(len(y_tr) >= 200 and len(y_enr) >= 30)
    if not eligible:
        return dict(seed=seed, fold=fold, user=u, pool=pool_prefix, eligible=False, ntr=int(len(y_tr)), nenr=int(len(y_enr)))

    tc = np.bincount(y_tr, minlength=6).astype(np.float64)
    adj = C.prior_u(tc) - np.log(q)
    S_tr = C.lin(F_tr, W0, b0)
    S_enr = C.lin(F_enr, W0, b0)
    z0, zb = np.zeros_like(W0), np.zeros_like(b0)
    lseed = C.lseed(ui)

    val_P, val_Sh, val_Sah = [], [], []
    for lr in C.LRS:
        fit_P = C.train_linear(F_tr, y_tr, W0, b0, None, lseed, lr, C.SNAPS)
        fit_h = C.train_linear(F_tr, y_tr, z0, zb, S_tr + adj, lseed, lr, C.SNAPS)
        for ep in C.SNAPS:
            wp, bp = fit_P[ep]
            wh, bh = fit_h[ep]
            h_e = C.lin(F_enr, wh, bh)
            val_P.append(100.0 * float(np.mean(C.lin(F_enr, wp, bp).argmax(1) == y_enr)))
            val_Sh.append(100.0 * float(np.mean((S_enr + h_e).argmax(1) == y_enr)))
            val_Sah.append(100.0 * float(np.mean((S_enr + adj + h_e).argmax(1) == y_enr)))
    return dict(
        seed=seed, fold=fold, user=u, pool=pool_prefix, eligible=True,
        ntr=int(len(y_tr)), nenr=int(len(y_enr)),
        val_P=val_P, val_Sh=val_Sh, val_Sah=val_Sah,
    )


def _select_best(vals_list: list[list[float]]) -> tuple[int, list, dict[str, float]]:
    arr = np.mean(vals_list, axis=0)
    assert len(arr) == len(GRID) and np.isfinite(arr).all()
    ix = sorted(range(len(GRID)), key=lambda k: (-round(float(arr[k]), 10), GRID[k][0], GRID[k][1]))[0]
    grid_means = {f'{GRID[k][0]}|{GRID[k][1]}': float(arr[k]) for k in range(len(GRID))}
    return ix, [int(GRID[ix][0]), float(GRID[ix][1])], grid_means


def _eval_worker(args: tuple[str, int, int, str, str, dict, str]) -> dict:
    arm_name, seed, fold, u, pool_prefix, settings, sig = args
    eval_users = C.c24_users()
    ui = eval_users.index(u)

    with np.load(HERE / 'feat_units' / f's{seed}_f{fold}' / 'fold_features.npz') as fz:
        assert str(fz['fingerprint']) == sig
        W0, b0, q = fz['W0'], fz['b0'], fz['q_virt']
        F_all = fz[f'{u}__F']
        y_all = fz[f'{u}__y'].astype(int)
        tr_loc = fz[f'{u}__{pool_prefix}_tr']
        enr_loc = fz[f'{u}__{pool_prefix}_enr']

    F_tr, y_tr = F_all[tr_loc], y_all[tr_loc]
    tc = np.bincount(y_tr, minlength=6).astype(np.float64)
    adj = C.prior_u(tc) - np.log(q)
    S_tr = C.lin(F_tr, W0, b0)
    z0, zb = np.zeros_like(W0), np.zeros_like(b0)
    lseed = C.lseed(ui)

    epP, lrP = settings['P']
    epSh, lrSh = settings['Sh']
    epSah, lrSah = settings['Sah']
    P_wb = C.train_linear(F_tr, y_tr, W0, b0, None, lseed, lrP, (epP,))[epP]
    Sh_wb = C.train_linear(F_tr, y_tr, z0, zb, S_tr + adj, lseed, lrSh, (epSh,))[epSh]
    Sah_wb = Sh_wb if (epSah == epSh and lrSah == lrSh) else C.train_linear(F_tr, y_tr, z0, zb, S_tr + adj, lseed, lrSah, (epSah,))[epSah]

    zu_obj = C.Z('CAPTURE-24', 'ffy', seed, u)
    try:
        cm = A.cut_masks('CAPTURE-24', zu_obj, u)
        assert cm is not None, (arm_name, seed, u)
        with np.load(SENS_FC / f'fed{seed}' / f'{u}.npz') as sfz:
            assert np.array_equal(zu_obj['y_sc'], sfz['y_sc']) and np.array_equal(zu_obj['t_sc'], sfz['t_sc'])
            F_sc = sfz['F_sc_identity'][cm[2]]
            y_sc = zu_obj['y_sc'][cm[2]].astype(int)
    finally:
        zu_obj.z.close()

    S_sc = C.lin(F_sc, W0, b0)
    logits_map = [
        S_sc,
        S_sc + adj,
        S_sc + C.lin(F_sc, *Sh_wb),
        S_sc + adj + C.lin(F_sc, *Sah_wb),
        C.lin(F_sc, *P_wb),
    ]
    cfs = [C.conf(z.argmax(1), y_sc, 6) for z in logits_map]
    mets = [list(C.met(cf)) for cf in cfs]
    cf5 = cf_metrics_from_conf(cfs[0], cfs[4], tc, min_test=5)
    return dict(
        arm=arm_name, seed=seed, user=u,
        ntr=int(len(y_tr)), nenr=int(len(enr_loc)), nsc=int(len(y_sc)),
        train_class_counts=tc.astype(int).tolist(),
        test_class_counts=cfs[0].sum(axis=1).astype(int).tolist(),
        metrics=mets,
        cf5=cf5,
    )


def summarize_arm_results(
    arm_name: str,
    rows_by_seed: list[list[dict]],
    orig_all_gain: np.ndarray,
    orig_cut_gain: np.ndarray,
    orig_S_by_seed: np.ndarray,
    cut_users: list[str],
) -> dict:
    per_seed_acc = []
    per_seed_bacc = []
    per_seed_cf = []
    ntr_list, nenr_list, nsc_list = [], [], []

    for s in range(3):
        rmap = {r['user']: r for r in rows_by_seed[s]}
        assert set(rmap) == set(cut_users)
        ordered = [rmap[u] for u in cut_users]
        if s == 0:
            ntr_list = [r['ntr'] for r in ordered]
            nenr_list = [r['nenr'] for r in ordered]
            nsc_list = [r['nsc'] for r in ordered]
            with np.load(FIX / 'units' / 'C24__ffy__0__cut.npz') as baseline:
                assert sum(nsc_list) == int(baseline['nsc'].sum())
        s_vec = np.array([r['metrics'][0][0] for r in ordered], dtype=float)
        assert np.max(np.abs(s_vec - orig_S_by_seed[s])) < 1e-10, (arm_name, s, np.max(np.abs(s_vec - orig_S_by_seed[s])))
        per_seed_acc.append([[r['metrics'][c][0] for c in range(5)] for r in ordered])
        per_seed_bacc.append([[r['metrics'][c][1] for c in range(5)] for r in ordered])
        per_seed_cf.append([
            [r['cf5']['test_coverage'], r['cf5']['train_coverage'], r['cf5']['obs'], r['cf5']['seen'], r['cf5']['std']]
            for r in ordered
        ])

    acc = np.array(per_seed_acc, dtype=float)
    bacc = np.array(per_seed_bacc, dtype=float)
    cf = np.array(per_seed_cf, dtype=float)

    acc_u = acc.mean(axis=0)
    bacc_u = bacc.mean(axis=0)
    gain_s = acc[:, :, 4] - acc[:, :, 0]
    gain_u = gain_s.mean(axis=0)
    bgain_u = (bacc[:, :, 4] - bacc[:, :, 0]).mean(axis=0)
    sh_minus_p = (acc[:, :, 2] - acc[:, :, 4]).mean(axis=0)
    sh_minus_s = (acc[:, :, 2] - acc[:, :, 0]).mean(axis=0)
    g_minus_s = (acc[:, :, 1] - acc[:, :, 0]).mean(axis=0)
    p_minus_g = (acc[:, :, 4] - acc[:, :, 1]).mean(axis=0)

    seed_gains = [float(gain_s[s].mean()) for s in range(3)]
    assert np.allclose(cf[:, :, :2], cf[:1, :, :2], atol=1e-12, rtol=0)
    cf_u = cf.mean(axis=0)
    pct_grid = [0, 5, 10, 25, 50, 75, 90, 100]
    test_cov_pct = 100.0 * cf_u[:, 0]
    train_cov_pct = 100.0 * cf_u[:, 1]

    def build_cov_block(mask_fn) -> dict:
        grp = {}
        for thr in (0.0, 0.5, 0.8):
            mask = mask_fn(thr)
            sub = cf_u[mask]
            obs, seen, std = sub[:, 2:].T
            pseed = []
            for s in range(3):
                ssub = cf[s, mask, 2:]
                so, sse, sst = ssub.T
                pseed.append(dict(
                    seed=s,
                    obs=interval(so, BOOT_SEED_NEW),
                    seen=interval(sse, BOOT_SEED_NEW),
                    standardized=interval(sst, BOOT_SEED_NEW),
                    restrict=interval(sse - so, BOOT_SEED_NEW),
                    reweight=interval(sst - sse, BOOT_SEED_NEW),
                ))
            grp[str(thr)] = dict(
                n=int(len(obs)),
                excluded=int(len(cf_u) - len(obs)),
                obs=dual_ci(obs),
                seen=dual_ci(seen),
                standardized=dual_ci(std),
                restrict=dual_ci(seen - obs),
                reweight=dual_ci(std - seen),
                all_3_seed_restrict_ci_above_zero=bool(all(r['restrict'][1] > 0.0 for r in pseed)),
                all_3_seed_reweight_ci_above_zero=bool(all(r['reweight'][1] > 0.0 for r in pseed)),
                per_seed=pseed,
            )
        return grp

    cov_groups_test = build_cov_block(lambda thr: cf[0, :, 0] >= thr)
    cov_groups_joint = build_cov_block(lambda thr: np.minimum(cf[0, :, 0], cf[0, :, 1]) >= thr)

    return dict(
        arm=arm_name,
        n_users=len(cut_users),
        total_scoring_windows=int(sum(nsc_list)),
        early_window_counts=dict(
            adapt_min_q1_med_q3_max=np.percentile(ntr_list, [0, 25, 50, 75, 100]).tolist(),
            select_min_q1_med_q3_max=np.percentile(nenr_list, [0, 25, 50, 75, 100]).tolist(),
        ),
        accuracy_means=dict(
            S=float(acc_u[:, 0].mean()),
            G=float(acc_u[:, 1].mean()),
            Sh=float(acc_u[:, 2].mean()),
            Sah=float(acc_u[:, 3].mean()),
            P=float(acc_u[:, 4].mean()),
        ),
        balanced_accuracy_means=dict(
            S=float(bacc_u[:, 0].mean()),
            G=float(bacc_u[:, 1].mean()),
            Sh=float(bacc_u[:, 2].mean()),
            Sah=float(bacc_u[:, 3].mean()),
            P=float(bacc_u[:, 4].mean()),
        ),
        benefit_P_minus_S=dict(
            **dual_ci(gain_u),
            seed_means=seed_gains,
            seed_minmax=[float(min(seed_gains)), float(max(seed_gains))],
            lower_than_S_pct=float(100.0 * np.mean(gain_u < -1e-10)),
            lower_than_S_counts=dict(
                neg=int(np.sum(gain_u < -1e-10)),
                tie=int(np.sum(np.abs(gain_u) <= 1e-10)),
                pos=int(np.sum(gain_u > 1e-10)),
            ),
        ),
        balanced_benefit_P_minus_S=dual_ci(bgain_u),
        habit_G_minus_S=dual_ci(g_minus_s),
        appearance_P_minus_G=dual_ci(p_minus_g),
        candidate_Sh_minus_P=dict(
            **dual_ci(sh_minus_p),
            below_P_pct=float(100.0 * np.mean(sh_minus_p < -1e-10)),
            below_P_counts=dict(
                neg=int(np.sum(sh_minus_p < -1e-10)),
                tie=int(np.sum(np.abs(sh_minus_p) <= 1e-10)),
                pos=int(np.sum(sh_minus_p > 1e-10)),
            ),
        ),
        candidate_Sh_minus_S=dict(
            **dual_ci(sh_minus_s),
            below_S_count=int(np.sum(sh_minus_s < -1e-10)),
            below_S_pct=float(100.0 * np.mean(sh_minus_s < -1e-10)),
            below_S_counts=dict(
                neg=int(np.sum(sh_minus_s < -1e-10)),
                tie=int(np.sum(np.abs(sh_minus_s) <= 1e-10)),
                pos=int(np.sum(sh_minus_s > 1e-10)),
            ),
        ),
        paired_drop_vs_all_period=dist_summary(orig_all_gain - gain_u, 'all_period_gain minus arm_gain (pos = benefit decreased vs retrospective all-period)'),
        paired_diff_vs_orig_early=dist_summary(gain_u - orig_cut_gain, 'arm_gain minus orig_early_gain (pos = arm higher than original offline-capped early arm)'),
        coverage_and_standardization=dict(
            percentile_keys=['min', 'p5', 'p10', 'q25', 'median', 'q75', 'p90', 'max'],
            test_coverage_mean_pct=float(test_cov_pct.mean()),
            train_coverage_mean_pct=float(train_cov_pct.mean()),
            test_coverage_pct_quantiles=np.percentile(test_cov_pct, pct_grid).tolist(),
            train_coverage_pct_quantiles=np.percentile(train_cov_pct, pct_grid).tolist(),
            count_below_50pct_test=int(np.sum(cf_u[:, 0] < 0.5)),
            count_below_80pct_test=int(np.sum(cf_u[:, 0] < 0.8)),
            count_below_50pct_train=int(np.sum(cf_u[:, 1] < 0.5)),
            count_below_80pct_train=int(np.sum(cf_u[:, 1] < 0.8)),
            groups_test_coverage=cov_groups_test,
            groups_joint_min_coverage=cov_groups_joint,
        ),
    )


def dry_check() -> int:
    """Validate required input files and their schemas."""
    must_exist = [UNI / 'meta.json', SPL / 'split_meta.json', PRIOR_JSON, FIX / 'selected.json']
    for s in range(3):
        must_exist += [FIX / 'units' / f'C24__ffy__{s}__all.npz', FIX / 'units' / f'C24__ffy__{s}__cut.npz']
        for f in range(5):
            must_exist.append(model_file(s, f))

    eval_users = C.c24_users()
    assert len(eval_users) == 150
    folds = C.folds(eval_users)
    assert len(folds) == 5 and all(len(g) == 30 for g in folds)
    assert len({u for g in folds for u in g}) == 150

    for u in eval_users:
        must_exist += [UNI / f'{u}.npz', SPL / f'{u}.npz']
        for s in range(3):
            must_exist += [FCACHE / f'fed{s}' / f'{u}.npz', SENS_FC / f'fed{s}' / f'{u}.npz']

    with np.load(FIX / 'units' / 'C24__ffy__0__cut.npz') as zc:
        cut_users = zc['users'].tolist()
    assert len(cut_users) == 149
    for s in range(3):
        for u in cut_users:
            must_exist.append(CF_DIR / f'CF_CAPTURE-24_ffy_{s}_{u}.json')

    missing = [str(p) for p in must_exist if not p.exists()]
    assert not missing, f'Missing {len(missing)} files: {missing[:5]}'

    kmap = load_kmap()
    elig_s_149 = elig_s_150 = elig_p12_150 = 0
    for u in eval_users:
        with np.load(UNI / f'{u}.npz') as zu, np.load(SPL / f'{u}.npz') as zs:
            t, y = zu['t'], zu['y']
            yk = kmap[y.astype(int)]
            assert np.array_equal(yk, zs['yk'])
        tr_s, enr_s, _ = build_early_pools(t, yk, 'strict_pre11')
        tr_p, enr_p, _ = build_early_pools(t, yk, 'pre12_early_cap')
        if len(tr_s) >= 200 and len(enr_s) >= 30:
            elig_s_150 += 1
            if u in cut_users:
                elig_s_149 += 1
        if len(tr_p) >= 200 and len(enr_p) >= 30:
            elig_p12_150 += 1

    print(
        f'DRY_CHECK_OK signature={signature()} checked_paths={len(must_exist)} '
        f'strict_pre11_early_eligible_149={elig_s_149}/149 '
        f'strict_pre11_early_eligible_150={elig_s_150}/150 '
        f'pre12_early_eligible_150={elig_p12_150}/150',
        flush=True,
    )
    return 0


def main() -> int:
    if '--dry-check' in sys.argv[1:]:
        return dry_check()

    sig = signature()

    t0 = time.time()
    unit_defs = (
        [('01_invariance', 'Check invariance to future windows')]
        + [(f'gpu_s{s}_f{f}', f'Extract features for seed {s}, fold {f}')
           for idx, (s, f) in enumerate([(s, f) for s in range(3) for f in range(5)], start=2)]
        + [('17_baseline_gate', 'Reproduce the baseline')]
        + [('18_grid_eval', 'Select and evaluate F0/F1/F2')]
        + [('19_summary', 'Compute paired bootstrap intervals')]
    )
    unit_map = {
        k: dict(key=k, name=nm, state='waiting', status='waiting', done=0, total=1, start_ts=None, end_ts=None)
        for k, nm in unit_defs
    }
    events: list[str] = []

    def push_status(stage: str, summary_text: str = '') -> None:
        done_cnt = sum(1 for v in unit_map.values() if v['state'] == 'done')
        save_json(HERE / 'status.json', dict(
            title='CAPTURE-24 forward-only replay',
            stage=stage,
            done=done_cnt,
            total=len(unit_map),
            elapsed_s=round(time.time() - t0, 1),
            units=list(unit_map.values()),
            events=events[-25:],
            summary=summary_text,
        ))

    def mark(k: str, state: str, msg: str | None = None) -> None:
        now = time.time()
        u = unit_map[k]
        u['state'] = state
        u['status'] = state
        if state == 'running' and u['start_ts'] is None:
            u['start_ts'] = now
        if state == 'done':
            u['done'] = 1
            u['end_ts'] = now
        if msg:
            events.append(f'[{time.strftime("%H:%M:%S")}] {msg}')
        push_status(stage=f'{k} ({state})')

    push_status('Initialize')

    # Unit 01: Run in isolated child process so main process holds 0 GPU VRAM
    mark('01_invariance', 'running', 'Checking invariance')
    with ProcessPoolExecutor(max_workers=1) as inv_pool:
        inv_res = inv_pool.submit(run_invariance_audit, sig).result()
    mark('01_invariance', 'done', 'Invariance checks passed')

    # Units 02-16: 3-worker GPU rolling pool
    gpu_tasks = [(s, f, sig) for s in range(3) for f in range(5)]
    for s, f, _ in gpu_tasks[:GPU_WORKERS]:
        mark(f'gpu_s{s}_f{f}', 'running', f'Extracting fold features')
    with ProcessPoolExecutor(max_workers=GPU_WORKERS) as gpool:
        fut_map = {gpool.submit(gpu_extract_fold, t): t for t in gpu_tasks}
        gpu_metas = {}
        for fut in as_completed(fut_map):
            s, f, _ = fut_map[fut]
            meta = fut.result()
            gpu_metas[f's{s}_f{f}'] = meta
            mark(f'gpu_s{s}_f{f}', 'done', f'Verified fold features')
            for s2, f2, _ in gpu_tasks:
                k2 = f'gpu_s{s2}_f{f2}'
                if unit_map[k2]['state'] == 'waiting':
                    mark(k2, 'running')
                    break

    # Unit 17: Baseline reproduction hard gate
    mark('17_baseline_gate', 'running', 'Checking replay baseline')
    gate_res = verify_baseline_gate(sig)
    mark('17_baseline_gate', 'done', 'Current baseline consistency checked; published differences recorded')

    # Unit 18: CPU 28-core Grid Search + Evaluation (with atomic checkpointing for resumability)
    mark('18_grid_eval', 'running', 'Selecting settings')
    eval_users = C.c24_users()
    folds = C.folds(eval_users)
    fold_of = {u: fi for fi, grp in enumerate(folds) for u in grp}
    with np.load(FIX / 'units' / 'C24__ffy__0__cut.npz') as u0:
        cut_users = u0['users'].tolist()

    grid_cache = HERE / 'grid_results.json'
    eval_cache = HERE / 'eval_results.json'

    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as cpool:
        if grid_cache.exists() and read_json(grid_cache).get('fingerprint') == sig:
            gc = read_json(grid_cache)
            res_grid_s, res_grid_p12 = gc['strict_pre11'], gc['pre12_early_cap']
        else:
            grid_tasks_s = [(s, f, u, 's', sig) for s in range(3) for f in range(5) for u in eval_users]
            grid_tasks_p12 = [(s, fold_of[u], u, 'p12', sig) for s in range(3) for u in eval_users]
            res_grid_s = list(cpool.map(_grid_worker, grid_tasks_s, chunksize=8))
            res_grid_p12 = list(cpool.map(_grid_worker, grid_tasks_p12, chunksize=8))
            save_json(grid_cache, dict(fingerprint=sig, strict_pre11=res_grid_s, pre12_early_cap=res_grid_p12))

        gmap_s = {(r['seed'], r['fold'], r['user']): r for r in res_grid_s}
        gmap_p12 = {(r['seed'], r['fold'], r['user']): r for r in res_grid_p12}

        # Record full 150-user early eligibility audit (M3)
        excl_users = sorted(set(eval_users) - set(cut_users))
        excl_details = {}
        for u in excl_users:
            f = fold_of[u]
            with np.load(UNI / f'{u}.npz') as zu, np.load(SPL / f'{u}.npz') as zs:
                t = zu['t']; st = zs['stream']; part = zs['part']
                t0_u = float(t[st == 0].min())
                sc_late = int(((st == 0) & (part == 3) & (np.floor((t - t0_u) / 14400.0) >= 3)).sum())
            excl_details[u] = dict(
                strict_pre11_ntr=gmap_s[(0, f, u)]['ntr'],
                strict_pre11_nenr=gmap_s[(0, f, u)]['nenr'],
                strict_pre11_early_eligible=gmap_s[(0, f, u)]['eligible'],
                pre12_early_eligible=gmap_p12[(0, f, u)]['eligible'],
                late_scoring_windows=sc_late,
                reason='late_scoring_windows < 100 (test-only exclusion; included in strictly-early 150-user selection)',
            )
        elig_150 = dict(
            n_eval_users=len(eval_users),
            n_strict_pre11_early_eligible=sum(1 for u in eval_users if gmap_s[(0, fold_of[u], u)]['eligible']),
            n_pre12_early_eligible=sum(1 for u in eval_users if gmap_p12[(0, fold_of[u], u)]['eligible']),
            n_paired_late_scoring_cohort=len(cut_users),
            excluded_from_late_scoring=excl_details,
        )
        assert elig_150['n_strict_pre11_early_eligible'] == 150 and elig_150['n_pre12_early_eligible'] == 150

        selections = {
            'F1_strict_pre11_pooled': {},
            'F1_sensitivity_149_pooled': {},
            'F2_strict_pre11_infold_dev': {},
            'F0_pre12_early_cap_pooled': {},
            'F0_sensitivity_149_pooled': {},
        }
        eval_tasks = []

        for s in range(3):
            # F1 primary: ALL 150 early-eligible users (zero post-12h eligibility leakage!)
            f1_rows_150 = [gmap_s[(s, fold_of[u], u)] for u in eval_users if gmap_s[(s, fold_of[u], u)]['eligible']]
            f1_sel, f1_means = {}, {}
            for c in ('P', 'Sh', 'Sah'):
                _, f1_sel[c], f1_means[c] = _select_best([r[f'val_{c}'] for r in f1_rows_150])
            selections['F1_strict_pre11_pooled'][f'seed{s}'] = dict(n_select_users=len(f1_rows_150), settings=f1_sel, grid_means=f1_means)

            # F1 sensitivity: 149 cut_users only
            f1_rows_149 = [gmap_s[(s, fold_of[u], u)] for u in cut_users]
            f1_sel_149 = {c: _select_best([r[f'val_{c}'] for r in f1_rows_149])[1] for c in ('P', 'Sh', 'Sah')}
            selections['F1_sensitivity_149_pooled'][f'seed{s}'] = dict(n_select_users=len(f1_rows_149), settings=f1_sel_149, matches_150=(f1_sel_149 == f1_sel))

            # F0 primary: ALL 150 early-eligible users
            f0_rows_150 = [gmap_p12[(s, fold_of[u], u)] for u in eval_users if gmap_p12[(s, fold_of[u], u)]['eligible']]
            f0_sel, f0_means = {}, {}
            for c in ('P', 'Sh', 'Sah'):
                _, f0_sel[c], f0_means[c] = _select_best([r[f'val_{c}'] for r in f0_rows_150])
            selections['F0_pre12_early_cap_pooled'][f'seed{s}'] = dict(n_select_users=len(f0_rows_150), settings=f0_sel, grid_means=f0_means)

            f0_rows_149 = [gmap_p12[(s, fold_of[u], u)] for u in cut_users]
            f0_sel_149 = {c: _select_best([r[f'val_{c}'] for r in f0_rows_149])[1] for c in ('P', 'Sh', 'Sah')}
            selections['F0_sensitivity_149_pooled'][f'seed{s}'] = dict(n_select_users=len(f0_rows_149), settings=f0_sel_149, matches_150=(f0_sel_149 == f0_sel))

            # F2: strictly disjoint in-fold dev clients (120 training eval clients per fold, <11h only)
            f2_fold_sels = {}
            for f in range(5):
                held = set(folds[f])
                dev_users = [u for u in eval_users if u not in held]
                assert len(dev_users) == 120 and set(dev_users).isdisjoint(held)
                dev_rows = [gmap_s[(s, f, u)] for u in dev_users if gmap_s[(s, f, u)]['eligible']]
                f2_sel, f2_means = {}, {}
                for c in ('P', 'Sh', 'Sah'):
                    _, f2_sel[c], f2_means[c] = _select_best([r[f'val_{c}'] for r in dev_rows])
                f2_fold_sels[f'fold{f}'] = dict(n_dev_eligible=len(dev_rows), dev_disjoint_from_held=True, settings=f2_sel, grid_means=f2_means)
            selections['F2_strict_pre11_infold_dev'][f'seed{s}'] = f2_fold_sels

            for u in cut_users:
                f = fold_of[u]
                eval_tasks.append(('F1_strict_pre11_pooled', s, f, u, 's', f1_sel, sig))
                eval_tasks.append(('F2_strict_pre11_infold_dev', s, f, u, 's', f2_fold_sels[f'fold{f}']['settings'], sig))
                eval_tasks.append(('F0_pre12_early_cap_pooled', s, f, u, 'p12', f0_sel, sig))

        if eval_cache.exists() and read_json(eval_cache).get('fingerprint') == sig:
            eval_results = read_json(eval_cache)['records']
        else:
            eval_results = list(cpool.map(_eval_worker, eval_tasks, chunksize=8))
            save_json(eval_cache, dict(fingerprint=sig, records=eval_results))

    mark('18_grid_eval', 'done', f'Evaluated {len(eval_results)} records')

    # Unit 19: Summarize all arms & write final JSON + DONE
    mark('19_summary', 'running', 'Computing paired summaries')
    orig_all_s, orig_cut_s, orig_S_s = [], [], []
    for s in range(3):
        with np.load(FIX / 'units' / f'C24__ffy__{s}__cut.npz') as zc, \
             np.load(FIX / 'units' / f'C24__ffy__{s}__all.npz') as za:
            cells = zc['cells'].tolist()
            iS, iP = cells.index('S'), cells.index('P')
            orig_S_s.append(zc['m'][:, 0, iS, 0])
            orig_cut_s.append(zc['m'][:, 0, iP, 0] - zc['m'][:, 0, iS, 0])
            idx_late = za['names'].tolist().index('identity_late')
            amap = {u: idx for idx, u in enumerate(za['users'].tolist())}
            ma = np.array([za['m'][amap[u], idx_late, :, 0] for u in cut_users], dtype=float)
            orig_all_s.append(ma[:, iP] - ma[:, iS])
    orig_all_u = np.mean(orig_all_s, axis=0)
    orig_cut_u = np.mean(orig_cut_s, axis=0)
    orig_S_arr = np.array(orig_S_s, dtype=float)

    arms_summary = {}
    for arm_name in ('F1_strict_pre11_pooled', 'F2_strict_pre11_infold_dev', 'F0_pre12_early_cap_pooled'):
        by_seed = [[r for r in eval_results if r['arm'] == arm_name and r['seed'] == s] for s in range(3)]
        arms_summary[arm_name] = summarize_arm_results(arm_name, by_seed, orig_all_u, orig_cut_u, orig_S_arr, cut_users)

    summary_payload = dict(
        fingerprint=sig,
        scope_note=(
            'Local-adaptation and setting-selection strictly forward-only control on CAPTURE-24 (n=149 paired users, '
            f"{gate_res['total_scoring_windows']:,} identical post-12h scoring windows; all 150 early-eligible users included in F1/F0 selection to "
            'avoid post-12h eligibility leakage). Each fold global model (backbone, merged BN, CCVR head) remains '
            'frozen from the archived 121-client federated training of other participants. In F2, the 120 in-fold '
            'development clients are disjoint from the 30 held-out users but participated in training that fold global '
            'model (in-sample development clients, not nested unseen validation folds).'
        ),
        eligibility_150=elig_150,
        invariance_audit=inv_res,
        baseline_gate=gate_res,
        gpu_feature_max_err=max(m['max_feat_err'] for m in gpu_metas.values()),
        selections=selections,
        arms=arms_summary,
        elapsed_s=round(time.time() - t0, 2),
    )
    save_json(HERE / 'strict_forward_summary.json', summary_payload)
    f1_b = arms_summary['F1_strict_pre11_pooled']['benefit_P_minus_S']['mean']
    f2_b = arms_summary['F2_strict_pre11_infold_dev']['benefit_P_minus_S']['mean']
    f0_b = arms_summary['F0_pre12_early_cap_pooled']['benefit_P_minus_S']['mean']
    mark('19_summary', 'done', f'F1={f1_b:+.2f}, F2={f2_b:+.2f}, F0={f0_b:+.2f}')
    push_status('DONE', f'F1={f1_b:+.2f}, F2={f2_b:+.2f}, F0={f0_b:+.2f}')
    (HERE / 'DONE').write_text(sig + '\n', encoding='utf-8')
    print(f'ALL_DONE elapsed={time.time()-t0:.1f}s F1={f1_b:+.2f} F2={f2_b:+.2f} F0={f0_b:+.2f}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
