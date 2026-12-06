from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import sys, json, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
H = _REPO / 'src/iotj/standardization'
E = _REPO / 'src/iotj'
L = _REPO / 'src/iotj/candidates'
sys.path.insert(0, str(L))
import fin_core as C
import a1_main as A
sys.path.insert(0, str(_REPO / 'src/iotj/utilities'))
import runtime_support as G

def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def save(p, x):
    G.atomic_json(p, x)
    assert read(p) == x

def fp():
    return hashlib.sha256(b''.join((p.read_bytes() for p in (_REPO / 'src/iotj/standardization/run.py', _REPO / 'configs/experiment.json', Path(C.__file__), Path(A.__file__), _REPO / 'results/standardization/inputs.json') if p.exists()))).hexdigest()

def ci(x, seed=73401):
    x = np.asarray(x, float)
    assert np.isfinite(x).all(), 'Non-finite confidence interval input'
    return dict(n=len(x), **C.vci(x, C.make_boot(len(x), seed))) if len(x) >= 3 else dict(n=len(x), reason='Fewer than three participants')

def cfgpath(ds, base, s):
    return (_REPO / 'results/extrasensory/results/a1' if base == 'Ssp' else _REPO / 'results/candidates/results/a1') / f'{ds}__{base}__{s}.cfg.json'

def tasks(protocols=None):
    rows = []
    for ds, base, kind in (protocols or [('CAPTURE-24', 'ffy', 'CF'), ('ExtraSensory', 'S', 'CF'), ('PAAWS', 'central', 'CF'), ('ExtraSensory', 'Ssp', 'WATCH')]):
        for s in range(3):
            p = cfgpath(ds, base, s).with_name(f'{ds}__{base}__{s}.npz')
            us = [str(u) for u in np.load(p)['users']]
            canonical = C.users_of(ds, base, s)
            assert len(us) == len(set(us)) and set(us) == set(canonical), 'Result participant set differs from cache'
            for u in us:
                rows.append([kind, ds, base, s, u, canonical.index(u)])
    return rows

def train(F, y, W, b, seed, cfg, key):
    ep, lr = cfg
    rng = np.random.default_rng(seed)
    start = 0
    p = _REPO / 'results/standardization/checkpoints' / f'{key}.npz'
    if p.exists():
        with np.load(p) as z:
            assert str(z['fp']) == fp()
            W = z['W']
            b = z['b']
            start = int(z['ep'])
            rng.bit_generator.state = json.loads(str(z['rng']))
    for j in range(start, ep):
        W, b = C.train_linear(F, y, W, b, None, seed, lr, (1,), perm_fn=lambda _: rng.permutation(len(y)))[1]
        p.parent.mkdir(exist_ok=True)
        tmp = p.with_suffix('.tmp')
        with open(tmp, 'wb') as f:
            np.savez(f, W=W, b=b, ep=j + 1, rng=json.dumps(rng.bit_generator.state), fp=fp())
        os.replace(tmp, p)
    return (W, b)

def task(t):
    kind, ds, base, s, u, i = t
    key = f'{kind}_{ds}_{base}_{s}_{u}'
    p = _REPO / 'results/standardization/results' / f'{key}.json'
    if p.exists():
        assert read(p)['fp'] == fp()
        return key
    z = C.Z(ds, base, s, u)
    F = z['F_tr']
    y = z['y_tr'].astype(int)
    T = z['F_sc_identity']
    yt = z['y_sc'].astype(int)
    W, b = (z['W'], z['b'])
    K = len(b)
    r = dict(task=t, fp=fp())
    cfg = read(cfgpath(ds, base, s))
    if kind == 'CF':
        masks = A.cut_masks(ds, z, u) if ds != 'ExtraSensory' else (np.ones(len(y), bool), None, np.ones(len(yt), bool))
        if masks is None:
            r['skip'] = 'Original temporal threshold'
        else:
            m, _, l = masks
            tc = np.bincount(y[m], minlength=K)
            cfg = cfg['cfg' if ds == 'ExtraSensory' else 'cfg_cut']['P']
            w, bb = train(F[m], y[m], W, b, C.lseed(i), cfg, key)
            ys = yt[l]
            ps = C.lin(T[l], W, b).argmax(1)
            pp = C.lin(T[l], w, bb).argmax(1)
            nc = np.bincount(ys, minlength=K)
            delta = np.divide(np.bincount(ys, weights=(pp == ys).astype(float) - (ps == ys), minlength=K), nc, out=np.zeros(K), where=nc > 0) * 100
            r.update(ntrain=int(tc.sum()), ntest=len(ys), train_class_counts=tc.tolist(), class_counts=nc.tolist(), class_gain=[float(delta[k]) if nc[k] else None for k in range(K)], obs=float(np.mean((pp == ys).astype(float) - (ps == ys)) * 100), thresholds={})
            for threshold in (1, 5, 10, 20):
                ok = (tc > 0) & (nc >= threshold)
                if not ok.any():
                    r['thresholds'][str(threshold)] = {'skip': 'No shared classes'}
                    continue
                seen = float(nc[ok] @ delta[ok] / nc[ok].sum())
                std = float(tc[ok] @ delta[ok] / tc[ok].sum())
                r['thresholds'][str(threshold)] = dict(selected_classes=np.flatnonzero(ok).tolist(), classes=int(ok.sum()), train_coverage=float(tc[ok].sum() / tc.sum()), test_coverage=float(nc[ok].sum() / nc.sum()), seen=seen, std=std, selection=seen - r['obs'], reweight=std - seen, excluded_contribution=float(nc[~ok] @ delta[~ok] / nc.sum()))
    elif not z.has('F_w') or len(z['F_w']) == 0:
        r['skip'] = 'No watch windows'
    else:
        tw = z['t_w']
        ts = z['t_sc']
        common, iw, it = np.intersect1d(tw, ts, return_indices=True)
        if len(common) == 0:
            r['skip'] = 'No time-matched phone windows'
        else:
            yw = z['y_w'].astype(int)[iw]
            assert np.array_equal(yw, yt[it]), 'Time-matched labels differ'
            w, bb = train(F, y, W, b, C.lseed(i), cfg['cfg']['P'], key)

            def score(X):
                return [float(100 * np.mean(C.lin(X, ww, bbb).argmax(1) == yw)) for ww, bbb in [(W, b), (w, bb)]]
            phone = score(T[it])
            watch = score(z['F_w'][iw])
            r.update(n=len(common), phone=phone, watch=watch, drop=phone[1] - phone[0] - (watch[1] - watch[0]))
    save(p, r)
    return key

def static():
    out = dict(shares=[], paired=[], coverage=[])
    for ds, prefix, bases, folder in [('C24', 'CAPTURE-24', ['v3', 'ffy', 'ra_v3'], _REPO / 'results/sensing/results/units'), ('PA', 'PAAWSFL', ['fl', 'ffl'], _REPO / 'results/paaws/results/units')]:
        for base in bases:
            for s in range(3):
                z = np.load(folder / f'{prefix}__{base}__{s}.npz')
                cfg = json.loads(str(z['cfg'])) if 'cfg' in z.files else read(cfgpath('CAPTURE-24', base, s))['cfg']
                rows = {str(n): z['m'][:, j, :, 0, 0] for j, n in enumerate(z['names'])}
                if ds == 'PA':
                    for j, n in enumerate(z['targets']):
                        before = z['mr'][:, j, 0, :, 0, 0]
                        after = z['mr'][:, j, 1, :, 0, 0]
                        validmask = np.isfinite(before).all(1) & np.isfinite(after).all(1)
                        assert np.array_equal(validmask, (z['nvalid_r'][:, j] >= 30).all(1)), 'Saved exclusions differ from original valid-window threshold'
                        assert not np.isinf(before).any() and (not np.isinf(after).any())
                        excluded = [str(v) for v in z['users'][~validmask]]
                        before = before[validmask]
                        after = after[validmask]
                        rows['real_' + str(n)] = after
                        d = before[:, 4] - before[:, 0] - (after[:, 4] - after[:, 0])
                        valid = d[np.isfinite(d)]
                        out['paired'].append(dict(ds=ds, base=base, seed=s, target=str(n), excluded_missing_saved_rows=excluded, drop=ci(d), habit_change=ci(after[:, 1] - after[:, 0] - (before[:, 1] - before[:, 0])), appearance_change=ci(after[:, 4] - after[:, 1] - (before[:, 4] - before[:, 1])), leave_one_range=[float((valid.sum() - valid).min() / (len(valid) - 1)), float((valid.sum() - valid).max() / (len(valid) - 1))] if len(valid) >= 2 else None))
                for name, m in rows.items():
                    assert np.isfinite(m).all()
                    a = m[:, 1] - m[:, 0] + (m[:, 4] - m[:, 1])
                    bh = 0.5 * (m[:, 1] - m[:, 0] + (m[:, 3] - m[:, 2]))
                    ba = 0.5 * (m[:, 2] - m[:, 0] + (m[:, 3] - m[:, 1]))
                    assert np.nanmax(abs(a - (m[:, 4] - m[:, 0]))) < 1e-09 and np.nanmax(abs(bh + ba - (m[:, 3] - m[:, 0]))) < 1e-09
                    out['shares'].append(dict(ds=ds, base=base, seed=s, condition=name, cfg=cfg, same_h=cfg.get('Sh') == cfg.get('Sah'), P_minus_Sah=ci(m[:, 4] - m[:, 3]), A_total=ci(a), B_total=ci(bh + ba)))
    meta = read(Path(_iotj_path('processed/split/PAAWSFL/split_meta.json')))
    report_path = _REPO / 'results/paaws/win_summary.json'
    if not report_path.exists():
        report_path = _REPO / 'src/iotj/paaws/win_summary.json'
    out['source_notes'] = read(report_path)['people'] if report_path.exists() else []
    for u in meta['eval_users']:
        z = np.load(Path(_iotj_path('processed/unified/PAAWSFL')) / f'{u}.npz')
        t = z['t']
        y = z['y'].astype(int)
        day = np.floor(t / 86400).astype(int)
        days = []
        for d in np.unique(day):
            m = (day == d) & (y >= 0)
            awake = m & (y != 3)
            hours = sorted(set((t[awake] % 86400 // 3600).astype(int).tolist()))
            minutes = np.bincount((t[awake] % 86400 // 3600).astype(int), minlength=24) / 6
            days.append(dict(day=int(d), annotated_hours=float(m.sum() / 360), awake_hours=float(awake.sum() / 360), awake_clock_hours=hours, awake_minutes_by_hour=minutes.tolist(), classes=np.bincount(y[m], minlength=6).tolist()))
        candidates = [[a['day'], b['day']] for a, b in zip(days, days[1:]) if b['day'] == a['day'] + 1 and min(a['awake_hours'], b['awake_hours']) >= 12 and (len(set(a['awake_clock_hours']) & set(b['awake_clock_hours'])) >= 8)]
        out['coverage'].append(dict(user=u, days=days, eligible_pairs=candidates))
    out['rq3'] = read(_REPO / 'results/decision/results/rq3.json')
    save(_REPO / 'results/standardization/static_checks.json', out)
    return out

def checks():
    tt = tasks()
    for t in tt:
        _, ds, base, s, u, _ = t
        z = C.Z(ds, base, s, u)
        assert len(z['F_tr']) == len(z['y_tr']) and len(z['F_sc_identity']) == len(z['y_sc'])
        assert all((np.isfinite(z[k]).all() for k in ('W', 'b', 'F_tr', 'F_sc_identity', 't_tr', 't_sc')))
        assert all((np.array_equal(z[k], z[k].astype(int)) and z[k].min() >= 0 and (z[k].max() < len(z['b'])) for k in ('y_tr', 'y_sc')))
        assert len(z['t_tr']) == len(z['y_tr']) and len(z['t_sc']) == len(z['y_sc'])
        assert z['F_tr'].shape[1] == z['F_sc_identity'].shape[1] == z['W'].shape[1]
        read(cfgpath(ds, base, s))
        if t[0] == 'WATCH' and z.has('F_w'):
            assert len(z['F_w']) == len(z['t_w']) == len(z['y_w'])
            assert all((np.isfinite(z[k]).all() for k in ('F_w', 't_w', 'y_w')))
            assert len(np.unique(z['t_w'])) == len(z['t_w']) and len(np.unique(z['t_sc'])) == len(z['t_sc'])
            assert np.array_equal(z['y_w'], z['y_w'].astype(int))
    F = np.random.default_rng(1).normal(size=(256, 64)).astype('float32')
    y = np.arange(256) % 6
    W = np.zeros((6, 64), dtype='float32')
    b = np.zeros(6, dtype='float32')
    p = _REPO / 'results/standardization/checkpoints/synthetic.npz'
    p.unlink(missing_ok=True)
    train(F, y, W, b, 7, [3, 0.005], 'synthetic')
    r = train(F, y, W, b, 7, [10, 0.005], 'synthetic')
    q = C.train_linear(F, y, W, b, None, 7, 0.005, (10,))[10]
    assert all((np.array_equal(x, z) for x, z in zip(r, q)))
    save(_REPO / 'results/standardization/checks.json', dict(tasks=len(tt), synthetic_resume_exact=True))
    print('Verification passed', len(tt))

def summary(tt):
    rows = []
    for t in tt:
        kind, ds, base, s, u, i = t
        r = read(_REPO / 'results/standardization/results' / f'{kind}_{ds}_{base}_{s}_{u}.json')
        assert r['task'] == t and r['fp'] == fp()
        rows.append(r)
    out = []
    reproduction = []
    lines = ['# Supplementary Standardization and Screening Results', 'Paired participant bootstrap (2000 resamples, 95% CI); seeds reported separately.']
    for ds, base in [('CAPTURE-24', 'ffy'), ('ExtraSensory', 'S'), ('PAAWS', 'central')]:
        for s in range(3):
            rr = [r for r in rows if r['task'][0:4] == ['CF', ds, base, s] and 'skip' not in r]
            for threshold in ('1', '5', '10', '20'):
                kept = [r['thresholds'][threshold] for r in rr if 'skip' not in r['thresholds'][threshold]]
                if not kept:
                    assert threshold != '5', 'No shared classes at the primary threshold'
                    lines.append(f'{ds}/{s}/{threshold}No shared classes, cannot estimate')
                    continue
                stats = {k: ci([v[k] for v in kept]) for k in ('seen', 'std', 'selection', 'reweight', 'excluded_contribution')}
                cover = {k: dict(mean=float(np.mean([v[k] for v in kept])), minimum=float(min((v[k] for v in kept)))) for k in ('classes', 'train_coverage', 'test_coverage')}
                out.append(dict(ds=ds, seed=s, threshold=threshold, stats=stats, coverage=cover))
                lines.append(f'## {ds} Seed {s} min evaluation windows{threshold}\n' + json.dumps(out[-1], ensure_ascii=False))
            ref = read(_REPO / 'results/candidates/results' / ('cf_unified_ffy.json' if ds == 'CAPTURE-24' else 'cf_unified.json'))[str(s) if ds == 'CAPTURE-24' else f'{ds}|{s}']
            assert len(rr) == ref['n'] and all(('skip' not in r['thresholds']['5'] for r in rr)), 'Primary-threshold participant count or support mismatch'
            for k in ('obs', 'seen', 'std'):
                val = np.mean([r[k] if k == 'obs' else r['thresholds']['5'][k] for r in rr])
                assert abs(val - ref[k]) < 1e-06, (ds, s, k, val, ref[k])
                reproduction.append(dict(ds=ds, seed=s, key=k, n=len(rr), difference=float(abs(val - ref[k])), passed=True))
    for s in range(3):
        rr = [r for r in rows if r['task'][0] == 'WATCH' and r['task'][3] == s and ('skip' not in r)]
        lines.append(f'## ExtraSensory Simultaneous Phone-Watch Seed {s}\n' + json.dumps(dict(n=len(rr), drop=ci([r['drop'] for r in rr]), phone=np.mean([r['phone'] for r in rr], axis=0).tolist(), watch=np.mean([r['watch'] for r in rr], axis=0).tolist()), ensure_ascii=False))
    st = static()
    lines += ['## PAAWS Real Wrist Transfer Paired Analysis', json.dumps(st['paired'], ensure_ascii=False), '## Cross-Day Coverage Screening', json.dumps(st['coverage'], ensure_ascii=False)]
    eligible = sum((bool(r['eligible_pairs']) for r in st['coverage']))
    lines.append(f"Participants with at least one adjacent day pair having >=12h awake annotations and >=8 shared hours: {eligible}/{len(st['coverage'])}. Shared hours require at least one window in that hour. Minutes per hour are reported separately.")
    lines.append('Split configuration and two-step decomposition totals are saved in static_checks.json; per-participant class differences and exclusions are saved in participant_results.json.')
    save(_REPO / 'results/standardization/replay_checks.json', reproduction)
    save(_REPO / 'results/standardization/participant_results.json', rows)
    save(_REPO / 'results/standardization/summary.json', out)
    (_REPO / 'results/standardization/results.md').write_text('\n\n'.join(lines), encoding='utf8')

def main():
    if '--checks-only' in sys.argv:
        return checks()
    if '--capture-replay' in sys.argv:
        # The revised analyses only consume the paired CAPTURE-24 records.
        jobs = tasks([('CAPTURE-24', 'ffy', 'CF')])
        (_REPO / 'results/standardization/checkpoints').mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=8) as pool:
            for key in pool.map(task, jobs):
                print(key, flush=True)
        return
    import freeze_inputs
    freeze_inputs.verify()
    tt = tasks()
    done = 0

    def status(stage):
        save(_REPO / 'results/standardization/status.json', dict(title='Supplementary Standardization Analysis', stage=stage, units=[dict(name='Archived head replay and supplementary checks', done=done, total=len(tt), state='done' if done == len(tt) else 'running')], summary=[f'{done}/{len(tt)}; 32 workers'], events=[]))
    status('running')
    with ProcessPoolExecutor(max_workers=32) as pool:
        for f in as_completed([pool.submit(task, t) for t in tt]):
            print(f.result(), flush=True)
            done += 1
            status('running')
    status('Integrity and reproduction verification')
    summary(tt)
    status('Completed')
    (_REPO / 'results/standardization/DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf8')
if __name__ == '__main__':
    main()
