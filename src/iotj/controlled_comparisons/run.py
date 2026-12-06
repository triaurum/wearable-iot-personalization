from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import sys, json, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = _REPO / 'src/iotj/controlled_comparisons'
sys.path.insert(0, str(_REPO / 'src/iotj/candidates'))
import fin_core as C
import a1_main as A
sys.path.insert(0, str(_REPO / 'src/iotj/utilities'))
import runtime_support as G
LR = 0.005
EP = 30
REPS = 10

def fingerprint():
    return hashlib.sha256(b''.join((p.read_bytes() for p in (_REPO / 'src/iotj/controlled_comparisons/run.py', _REPO / 'configs/experiment.json', Path(C.__file__), Path(A.__file__))))).hexdigest()

def save(p, x):
    G.atomic_json(p, x)
    assert json.loads(Path(p).read_text(encoding='utf8')) == x, f'Write verification failed: {p}'

def load(ds, s, u):
    if ds == 'C24':
        return C.Z('CAPTURE-24', 'ffy', s, u)
    return np.load(Path(_iotj_path('derived/paawsfl/fc/ffl')) / f'fed{s}' / f'{u}.npz')

def inputs(z):
    return (z['F_tr'].astype('float32'), z['y_tr'].astype(int), z['F_sc_identity'].astype('float32'), z['y_sc'].astype(int), z['W'], z['b'])

def acc(F, y, W, b):
    return float(100 * np.mean((F @ W.T + b).argmax(1) == y))

def fit(F, y, W, b, seed, weights, cp, epochs=EP):
    rng = np.random.default_rng(seed)
    W = W.astype('float32').copy()
    b = b.astype('float32').copy()
    start = 0
    if cp.exists():
        with np.load(cp) as q:
            assert str(q['fingerprint']) == fingerprint(), 'Checkpoint version mismatch'
            W = q['W']
            b = q['b']
            start = int(q['epoch'])
            rng.bit_generator.state = json.loads(str(q['rng']))
    for ep in range(start, epochs):
        perm = rng.permutation(len(y))
        for j in range(len(y) // 64):
            ids = perm[j * 64:(j + 1) * 64]
            f = F[ids]
            p = f @ W.T + b
            p -= p.max(1, keepdims=True)
            p = np.exp(p)
            p /= p.sum(1, keepdims=True)
            p[np.arange(64), y[ids]] -= 1
            if weights is not None:
                p *= weights[y[ids], None]
            W -= LR * (p.T @ f) / 64
            b -= LR * p.mean(0)
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix('.tmp')
        with open(tmp, 'wb') as h:
            np.savez(h, W=W, b=b, epoch=ep + 1, rng=json.dumps(rng.bit_generator.state), fingerprint=fingerprint())
        os.replace(tmp, cp)
    return (W, b)

def task(t):
    kind, ds, s, u = t
    key = f'{kind}_{ds}_{s}_{u}'
    dest = _REPO / 'results/controlled_comparisons/results' / f'{key}.json'
    if dest.exists():
        assert json.loads(dest.read_text(encoding='utf8'))['fingerprint'] == fingerprint()
        return key
    z = load(ds, s, u)
    F, y, T, yt, W, b = inputs(z)
    K = len(b)
    result = dict(kind=kind, ds=ds, seed=s, user=u, fingerprint=fingerprint(), original_train=len(y), original_test=len(yt))
    if kind == 'E1':
        masks = A.cut_masks('CAPTURE-24', z, u)
        if masks is None:
            result['skip'] = 'Original temporal protocol participant/window threshold'
        else:
            early = np.flatnonzero(masks[0])
            n = len(early) // 64 * 64
            if n < 192:
                result['skip'] = 'Equal-budget windows fewer than 192'
            else:
                T, yt = (T[masks[2]], yt[masks[2]])
                vals = []
                for r in range(REPS):
                    rng = np.random.default_rng(47000 + r)
                    i = rng.choice(early, n, False)
                    j = rng.choice(len(y), n, False)
                    wa, ba = fit(F[i], y[i], W, b, 58000 + r, None, _REPO / 'results/controlled_comparisons/checkpoints' / key / f'early{r}.npz')
                    wb, bb = fit(F[j], y[j], W, b, 58000 + r, None, _REPO / 'results/controlled_comparisons/checkpoints' / key / f'all{r}.npz')
                    vals.append([acc(T, yt, wa, ba), acc(T, yt, wb, bb)])
                result.update(ntrain=n, ntest=len(yt), global_acc=acc(T, yt, W, b), rep_acc=vals, difference=float(np.mean(np.array(vals)[:, 1] - np.array(vals)[:, 0])))
    else:
        cnt = np.bincount(y, minlength=K)
        support = cnt >= 20
        ids = np.flatnonzero(support[y])
        ti = np.flatnonzero(support[yt])
        covered = float(len(ti) / len(yt))
        result.update(retained_train=len(ids), retained_test=len(ti), coverage=covered, train_coverage=float(len(ids) / len(y)))
        if support.sum() < 2 or len(ids) < 192 or len(ti) < 100:
            result['skip'] = 'Insufficient classes or windows'
        else:
            F, y, T, yt = (F[ids], y[ids], T[ti], yt[ti])
            p = np.bincount(y, minlength=K) / len(y)
            q = 0.5 * p + 0.5 * support / support.sum()
            q = np.minimum(q, 10 * p)
            q /= q.sum()
            weights = np.divide(q, p, out=np.zeros(K), where=p > 0)
            assert abs(p @ weights - 1) < 1e-10
            nc = np.bincount(yt, minlength=K)
            ok = nc > 0
            pa = p * ok
            qb = q * ok
            pa /= pa.sum()
            qb /= qb.sum()
            result.update(tv_train=float(abs(p - q).sum() / 2), tv_test=float(abs(pa - qb).sum() / 2), ess_ratio=float(len(y) / np.sum(weights[y] ** 2)))
            rows = []
            for label, w in [('A', None), ('B', weights)]:
                ww, bb = fit(F, y, W, b, 59000, w, _REPO / 'results/controlled_comparisons/checkpoints' / key / f'{label}.npz')
                pred = (T @ ww.T + bb).argmax(1)
                correct = np.bincount(yt, weights=pred == yt, minlength=K)
                rec = np.divide(correct, nc, out=np.zeros(K), where=nc > 0)
                rows.append([float(100 * pa @ rec), float(100 * qb @ rec)])
            pred = (T @ W.T + b).argmax(1)
            rec = np.divide(np.bincount(yt, weights=pred == yt, minlength=K), nc, out=np.zeros(K), where=nc > 0)
            result.update(ntrain=len(y), ntest=len(yt), coverage=covered, train_coverage=float(len(ids) / len(z['y_tr'])), p=p.tolist(), q=q.tolist(), target_mass=[float((p * ok).sum()), float((q * ok).sum())], weights=weights.tolist(), ess=float(len(y) ** 2 / np.sum(weights[y] ** 2)), acc=rows, global_acc=[float(100 * pa @ rec), float(100 * qb @ rec)], match_A=rows[0][0] - rows[1][0], match_B=rows[1][1] - rows[0][1])
    save(dest, result)
    return key

def tasks():
    out = []
    assert len(C.c24_users()) == 150 and len(set(C.c24_users())) == 150
    meta = json.loads(Path(_iotj_path('processed/split/PAAWSFL/split_meta.json')).read_text(encoding='utf8'))
    expected = sorted(meta['eval_users'])
    assert len(expected) == 19
    for s in range(3):
        for u in C.c24_users():
            out.extend([('E1', 'C24', s, u), ('E2', 'C24', s, u)])
        paths = sorted((Path(_iotj_path('derived/paawsfl/fc/ffl')) / f'fed{s}').glob('*.npz'))
        assert sorted((p.stem for p in paths)) == expected, 'PAAWS cache participant mismatch'
        for p in paths:
            out.append(('E2', 'PA', s, p.stem))
    return out

def checks():
    tt = tasks()
    bad = []
    for kind, ds, s, u in tt:
        if kind == 'E1':
            continue
        z = load(ds, s, u)
        F, y, T, yt, W, b = inputs(z)
        valid = len(F) == len(y) and len(T) == len(yt) and (F.shape[1] == T.shape[1] == W.shape[1])
        valid = valid and len(y) > 0 and (len(yt) > 0) and (W.shape[0] == len(b)) and (len(z['t_tr']) == len(y)) and (len(z['t_sc']) == len(yt))
        valid = valid and np.array_equal(z['y_tr'], y) and np.array_equal(z['y_sc'], yt)
        valid = valid and all((np.isfinite(x).all() for x in (F, T, W, b))) and all((x.min() >= 0 and x.max() < len(b) for x in (y, yt)))
        valid = valid and len(np.intersect1d(z['t_tr'], z['t_sc'])) == 0
        if ds == 'C24':
            masks = A.cut_masks('CAPTURE-24', z, u)
            if masks is not None:
                valid = valid and len(masks[0]) == len(y) and (len(masks[2]) == len(yt)) and (z['t_sc'][masks[2]].min() - z['t_tr'][masks[0]].max() >= 3600)
        if not valid:
            bad.append([ds, s, u])
    rng = np.random.default_rng(3)
    F = rng.normal(size=(256, 64)).astype('float32')
    y = np.arange(256) % 6
    W = np.zeros((6, 64), dtype='float32')
    b = np.zeros(6, dtype='float32')
    p = _REPO / 'results/controlled_comparisons/trial/synthetic.npz'
    p.unlink(missing_ok=True)
    t = time.time()
    a = fit(F, y, W, b, 4, None, p)
    ref = C.train_linear(F, y, W, b, None, 4, LR, (EP,))[EP]
    err = max(float(np.max(abs(a[0] - ref[0]))), float(np.max(abs(a[1] - ref[1]))))
    p.unlink()
    fit(F, y, W, b, 4, None, p, epochs=7)
    bfit = fit(F, y, W, b, 4, None, p)
    resume = max(float(np.max(abs(a[0] - bfit[0]))), float(np.max(abs(a[1] - bfit[1]))))
    assert not bad and err < 1e-06 and (resume == 0), (bad, err, resume)
    weights = np.array([0.5, 1.5, 1.0, 0.7, 1.3, 1.0], dtype='float32')
    p.unlink()
    full = fit(F, y, W, b, 4, weights, p)
    p.unlink()
    fit(F, y, W, b, 4, weights, p, epochs=7)
    resumed = fit(F, y, W, b, 4, weights, p)
    assert all((np.array_equal(x, z) for x, z in zip(full, resumed)))
    p.unlink()
    ones = fit(F, y, W, b, 4, np.ones(6, dtype='float32'), p)
    assert all((np.array_equal(x, z) for x, z in zip(a, ones)))
    prob = np.ones((64, 6), dtype='float32') / 6
    prob[np.arange(64), y[:64]] -= 1
    grad = prob * weights[y[:64], None]
    assert np.allclose(grad.T @ F[:64], sum((np.outer(grad[i], F[i]) for i in range(64))), atol=1e-05)
    save(_REPO / 'results/controlled_comparisons/trial/checks.json', dict(tasks=len(tt), bad=bad, synthetic_error=err, resume_error=resume, synthetic_seconds=time.time() - t))
    print('CHECKS PASS', len(tt), err, resume, flush=True)

def summarize():
    rows = []
    for t in tasks():
        p = _REPO / 'results/controlled_comparisons/results' / ('_'.join(map(str, t)) + '.json')
        r = json.loads(p.read_text(encoding='utf8'))
        assert (r['kind'], r['ds'], r['seed'], r['user']) == t and r['fingerprint'] == fingerprint()

        def finite(x):
            if isinstance(x, dict):
                return all((finite(v) for v in x.values()))
            if isinstance(x, list):
                return all((finite(v) for v in x))
            return bool(np.isfinite(x)) if isinstance(x, (int, float)) else True
        assert finite(r)
        rows.append(r)
    save(_REPO / 'results/controlled_comparisons/participant_results.json', rows)
    lines = ['# Controlled Comparison Results (RQ2)', '', 'Paired participant bootstrap (2000 resamples, 95% CI); seeds reported separately. Positive E1 indicates all-period reference outperforms early adaptation. Positive E2 indicates matched prior outperforms mismatched prior.', '']
    stats = []
    for kind, ds in [('E1', 'C24'), ('E2', 'C24'), ('E2', 'PA')]:
        for s in range(3):
            rr = [r for r in rows if r['kind'] == kind and r['ds'] == ds and (r['seed'] == s)]
            good = [r for r in rr if 'skip' not in r]
            lines.append(f'Excluded records {kind}/{ds}/{s}: ' + str([(r['user'], r['skip']) for r in rr if 'skip' in r]))
            for field in ['difference'] if kind == 'E1' else ['match_A', 'match_B']:
                x = np.array([r[field] for r in good])
                d = C.vci(x, C.make_boot(len(x), 64000 + s)) if len(x) >= 3 else None
                stats.append(dict(kind=kind, ds=ds, seed=s, field=field, n=len(good), excluded=len(rr) - len(good), stat=d))
                lines.append(f'- {kind} {ds} Seed {s} {field} n={len(good)} excluded {len(rr) - len(good)}: {d}')
            if good and kind == 'E2':
                for f in ('coverage', 'train_coverage', 'target_mass', 'ess', 'ess_ratio', 'global_acc', 'acc', 'weights', 'tv_train', 'tv_test'):
                    x = np.asarray([r[f] for r in good])
                    lines.append(f'  - {f} mean={x.mean(axis=0).tolist()}; min={x.min(axis=0).tolist()}; max={x.max(axis=0).tolist()}')
            if good and kind == 'E1':
                lines.append(f"  - Reference/early per-participant mean accuracy={np.array([r['rep_acc'] for r in good]).mean(axis=(0, 1)).tolist()} (order: early, reference); S={np.mean([r['global_acc'] for r in good])}")
    lines += ['', '## Three-Seed Joint Verdict']
    for kind, ds, field in [('E1', 'C24', 'difference'), ('E2', 'C24', 'match_A'), ('E2', 'C24', 'match_B'), ('E2', 'PA', 'match_A'), ('E2', 'PA', 'match_B')]:
        rr = [r for r in stats if (r['kind'], r['ds'], r['field']) == (kind, ds, field)]
        passed = len(rr) == 3 and all((r['stat'] is not None and r['stat']['ci'][0] > 0 for r in rr))
        lines.append(f'- {kind} {ds} {field}: ' + ('Supported (3/3 CI lower bounds > 0)' if passed else 'Not all unit criteria met; see per-unit directions and confidence intervals'))
    save(_REPO / 'results/controlled_comparisons/summary.json', stats)
    (_REPO / 'results/controlled_comparisons/results.md').write_text('\n'.join(lines), encoding='utf8')

def main():
    if '--checks-only' in sys.argv:
        return checks()
    tt = tasks()
    pending = [t for t in tt if not (_REPO / 'results/controlled_comparisons/results' / ('_'.join(map(str, t)) + '.json')).exists()]
    done = len(tt) - len(pending)
    nw = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 28

    def status(stage):
        save(_REPO / 'results/controlled_comparisons/status.json', dict(title='Controlled Comparisons: Equal-Budget and Prior Intervention', stage=stage, units=[dict(name='Participant and seed tasks', done=done, total=len(tt), state='done' if done == len(tt) else 'running')], summary=[f'{done}/{len(tt)}; {nw} CPU workers'], events=[]))
    status('Linear head training')
    with ProcessPoolExecutor(max_workers=nw) as pool:
        fs = [pool.submit(task, t) for t in pending]
        for f in as_completed(fs):
            print(f.result(), flush=True)
            done += 1
            status('Linear head training')
    summarize()
    status('Completed')
    (_REPO / 'results/controlled_comparisons/DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf8')
if __name__ == '__main__':
    main()
