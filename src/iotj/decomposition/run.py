from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, hashlib, argparse
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = _REPO / 'src/iotj/decomposition'
ROOT = _REPO / '.'
sys.path.insert(0, str(_REPO / 'src/iotj/candidates'))
import fin_core as C
import a1_main as A
sys.path.insert(0, str(_REPO / 'src/iotj/utilities'))
import runtime_support as GU
PRIOR = _REPO / 'results/calibration/reference_priors.json'
CELLS = ['S', 'G', 'Sh', 'Sah', 'P']
GRID = [(ep, lr) for lr in C.LRS for ep in C.SNAPS]
_pmeta_path = Path(_iotj_path('processed/split/PAAWSFL/split_meta.json'))
PMETA = json.loads(_pmeta_path.read_text(encoding='utf8')) if _pmeta_path.exists() else {}

def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

@lru_cache(None)
def fingerprint():
    pp = [_REPO / 'src/iotj/decomposition/run.py', PRIOR, Path(C.__file__), Path(A.__file__)]
    if (_REPO / 'results/decomposition/input_manifest.json').exists():
        pp.append(_REPO / 'results/decomposition/input_manifest.json')
    return hashlib.sha256(''.join((sha(p) for p in pp)).encode()).hexdigest()

def save(p, d):
    GU.atomic_json(p, d)

def savez(p, **d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **d)
    os.replace(tmp, p)

def unitpath(ds, base, s):
    if ds == 'C24':
        return _REPO / 'results/sensing/results/units' / f'CAPTURE-24__{base}__{s}.npz'
    if ds == 'PA':
        return _REPO / 'results/paaws/results/units' / f'PAAWSFL__{base}__{s}.npz'
    return _REPO / 'results' / ('extrasensory' if base == 'Ssp' else 'candidates') / 'results/a1' / f'ExtraSensory__{base}__{s}.npz'

def featurepath(ds, base, s, u):
    if ds == 'C24':
        return C.folder('CAPTURE-24', base, s) / f'{u}.npz'
    if ds == 'PA':
        return Path(_iotj_path('derived/paawsfl/fc')) / base / f'fed{s}' / f'{u}.npz'
    return C.folder('ExtraSensory', base, s) / f'{u}.npz'

def load(ds, base, s, u):
    return C.Z('CAPTURE-24', base, s, u) if ds == 'C24' else np.load(featurepath(ds, base, s, u))

def allunits():
    return [(d, b, s) for d, bs in [('C24', ['v3', 'ffy']), ('PA', ['fl', 'ffl']), ('ES', ['S', 'Ssp'])] for b in bs for s in range(3)]

def users(ds, b, s):
    return [str(x) for x in np.load(unitpath(ds, b, s))['users']]

def q_for(ds, b, u):
    grp = 0
    if ds == 'C24' and b == 'ffy':
        grp = next((i for i, f in enumerate(C.folds(C.c24_users())) if u in f))
    if ds == 'PA' and b == 'ffl':
        grp = next((i for i, f in enumerate(PMETA['folds']) if u in f))
    named = {'C24': 'CAPTURE-24', 'PA': 'PAAWSFL', 'ES': 'ExtraSensory'}[ds]
    rr = [r for r in read(PRIOR) if r['dataset'] == named and r['base'] == b and (r['group'] == grp)]
    assert len(rr) == 1, (ds, b, u, grp)
    r = rr[0]
    n = np.array(r['virtual_counts'])
    q = n / n.sum()
    assert np.all(q > 0) and np.allclose(q, r['effective_sampling_prior'], rtol=0, atol=1e-15)
    return (q, np.array(r['used_prior']), grp)

def cfgold(ds, b, s, phase):
    if ds == 'PA':
        p = _REPO / 'results/paaws/results/cfg' / f'PAAWSFL__{b}__{s}.json'
    else:
        p = unitpath(ds, b, s).with_suffix('.cfg.json') if ds == 'ES' else _REPO / 'results/candidates/results/a1' / f'CAPTURE-24__{b}__{s}.cfg.json'
    return read(p)['cfg_cut' if phase == 'cut' else 'cfg']

def ident(t):
    return '__'.join(map(str, t))

def tasklist():
    return [(d, b, s, p, u, i) for d, b, s in allunits() for p in (['all', 'cut'] if d == 'C24' and b == 'ffy' else ['all']) for i, u in enumerate(users(d, b, s))]

def seedindex(ds, b, s, u, i):
    return C.c24_users().index(u) if ds == 'C24' else C.users_of('ExtraSensory', b, s).index(u) if ds == 'ES' else i

def fit(F, y, W, b, off, seed, lr, path, maxepochs=30):
    F = F.astype('float32')
    off = None if off is None else off.astype('float32')
    y = y.astype(int)
    rng = np.random.default_rng(seed)
    W = W.astype('float32').copy()
    b = b.astype('float32').copy()
    start = 0
    out = {}
    if path.exists():
        z = np.load(path)
        assert str(z['fingerprint']) == fingerprint()
        W = z['W']
        b = z['b']
        start = int(z['epoch'])
        rng.bit_generator.state = json.loads(str(z['rng']))
        for ep in C.SNAPS:
            if ep <= start:
                out[ep] = (z[f'W{ep}'], z[f'b{ep}'])
    for ep in range(start + 1, maxepochs + 1):
        perm = rng.permutation(len(y))
        for j in range(len(y) // 64):
            ids = perm[j * 64:(j + 1) * 64]
            f = F[ids]
            z = f @ W.T + b
            if off is not None:
                z = z + off[ids]
            z -= z.max(1, keepdims=True)
            prob = np.exp(z)
            prob /= prob.sum(1, keepdims=True)
            prob[np.arange(64), y[ids]] -= 1
            W -= lr * (prob.T @ f) / 64
            b -= lr * prob.mean(0)
        if ep in C.SNAPS:
            out[ep] = (W.copy(), b.copy())
        data = {f'{k}{e}': v for e, wb in out.items() for k, v in zip(('W', 'b'), wb)}
        savez(path, W=W, b=b, epoch=ep, rng=json.dumps(rng.bit_generator.state), fingerprint=fingerprint(), **data)
    return out

def prepare(t):
    ds, b, s, phase, u, i = t
    z = load(ds, b, s, u)
    F = z['F_tr']
    y = z['y_tr'].astype(int)
    Fe = z['F_enr']
    ye = z['y_enr'].astype(int)
    mask = None
    if phase == 'cut':
        masks = A.cut_masks('CAPTURE-24', z, u)
        if masks is None or masks[1].sum() < 30:
            return None
        m, e, mask = masks
        F, y, Fe, ye = (F[m], y[m], Fe[e], ye[e])
    return (z, F, y, Fe, ye, mask)

def gridtask(t):
    key = ident(t)
    dest = _REPO / 'results/decomposition/grid' / f'{key}.npz'
    if dest.exists():
        assert str(np.load(dest)['fingerprint']) == fingerprint()
        return key
    pre = prepare(t)
    if pre is None:
        savez(dest, skip=True, fingerprint=fingerprint())
        return key
    z, F, y, Fe, ye, mask = pre
    ds, b, s, phase, u, i = t
    q, old, g = q_for(ds, b, u)
    W0, b0 = (z['W'], z['b'])
    S = C.lin(F, W0, b0)
    Se = C.lin(Fe, W0, b0)
    adj = C.prior_u(np.bincount(y, minlength=len(b0)).astype(float)) - np.log(q)
    weights = []
    bias = []
    val = []
    for lr in C.LRS:
        cp = _REPO / 'results/decomposition/checkpoints' / key / f'h{lr}.npz'
        fitted = fit(F, y, np.zeros_like(W0), np.zeros_like(b0), S + adj, C.lseed(seedindex(ds, b, s, u, i)), lr, cp)
        for ep in C.SNAPS:
            W, bias0 = fitted[ep]
            h = C.lin(Fe, W, bias0)
            weights.append(W)
            bias.append(bias0)
            val.append([100 * np.mean((Se + h).argmax(1) == ye), 100 * np.mean((Se + adj + h).argmax(1) == ye)])
    savez(dest, skip=False, W=np.array(weights), b=np.array(bias), val=np.array(val), q=q, oldq=old, group=g, adj=adj, fingerprint=fingerprint())
    return key

def choose():
    cfg = {}
    for ds, b, s in allunits():
        for phase in ['all', 'cut'] if ds == 'C24' and b == 'ffy' else ['all']:
            tt = [t for t in tasklist() if t[:4] == (ds, b, s, phase)]
            v = []
            included = []
            for t in tt:
                z = np.load(_REPO / 'results/decomposition/grid' / f'{ident(t)}.npz')
                if not bool(z['skip']):
                    v.append(z['val'])
                    included.append(t[4])
            assert len(v) > 0 and np.isfinite(v).all()
            n = len(v)
            v = np.mean(v, axis=0)
            out = dict(P=cfgold(ds, b, s, phase)['P'], n=n, users=included, grid_means=v.tolist())
            for j, c in enumerate(('Sh', 'Sah')):
                ix = sorted(range(len(GRID)), key=lambda k: (-round(float(v[k, j]), 10), GRID[k][0], GRID[k][1]))[0]
                out[c] = list(GRID[ix])
                out[c + '_index'] = ix
            cfg[ident((ds, b, s, phase))] = out
    save(_REPO / 'results/decomposition/selected.json', cfg)
    return cfg

def pred_metrics(F, y, W0, b0, adj, h1, h2, P):
    S = C.lin(F, W0, b0)
    zs = [S, S + adj, S + C.lin(F, *h1), S + adj + C.lin(F, *h2), C.lin(F, *P)]
    cf = np.array([C.conf(z.argmax(1), y, len(b0)) for z in zs])
    m = np.array([C.met(x) for x in cf])
    return (m, cf)

def evaltask(t):
    key = ident(t)
    dest = _REPO / 'results/decomposition/results' / f'{key}.npz'
    selected_sha = sha(_REPO / 'results/decomposition/selected.json')
    if dest.exists():
        done = np.load(dest)
        assert str(done['fingerprint']) == fingerprint() and str(done['selection_sha']) == selected_sha
        return key
    pre = prepare(t)
    if pre is None:
        savez(dest, skip=True, fingerprint=fingerprint(), selection_sha=selected_sha)
        return key
    ds, b, s, phase, u, i = t
    z, F, y, Fe, ye, mask = pre
    G = np.load(_REPO / 'results/decomposition/grid' / f'{key}.npz')
    cfg = read(_REPO / 'results/decomposition/selected.json')[ident(t[:4])]
    h = [(G['W'][cfg[c + '_index']], G['b'][cfg[c + '_index']]) for c in ('Sh', 'Sah')]
    W0, b0 = (z['W'], z['b'])
    ep, lr = cfg['P']
    si = seedindex(ds, b, s, u, i)
    P = C.train_linear(F, y, W0, b0, None, C.lseed(si), lr, (ep,))[ep]
    if ds == 'C24':
        fz = np.load(Path(_iotj_path('derived/sensor/fc')) / b / f'fed{s}' / f'{u}.npz')
    else:
        fz = z
    U = np.load(unitpath(ds, b, s))
    names = list(U['names']) if ds != 'ES' else ['identity', 'x60', 'y60', 'z60']
    ys = z['y_sc'].astype(int)
    ms = []
    cfs = []
    labels = []
    nsc = []
    err = 0.0
    oldgerr = 0.0
    if ds == 'C24':
        assert np.array_equal(ys, fz['y_sc']) and np.array_equal(z['t_sc'], fz['t_sc']), key
    adjold = C.prior_u(np.bincount(y, minlength=len(b0)).astype(float)) - np.log(G['oldq'])

    def oldcheck(m, og, old):
        nonlocal err, oldgerr
        assert np.array_equal(np.isfinite(m[[0, 4]]), np.isfinite(old[[0, 4]])), key
        assert np.array_equal(np.isfinite(og), np.isfinite(old[1])), key
        if np.isfinite(old[[0, 4]]).any():
            err = max(err, float(np.nanmax(abs(m[[0, 4]] - old[[0, 4]]))))
        if np.isfinite(old[1]).any():
            oldgerr = max(oldgerr, float(np.nanmax(abs(og - old[1]))))

    def oldg(ff, yy):
        return np.array(C.met(C.conf((C.lin(ff, W0, b0) + adjold).argmax(1), yy, len(b0))))
    axis_old = []
    for j, n in enumerate(names):
        if phase == 'cut' and n != 'identity':
            continue
        ff = fz['F_sc_' + n]
        yy = ys
        if mask is not None:
            ff, yy = (ff[mask], yy[mask])
        m, cf = pred_metrics(ff, yy, W0, b0, G['adj'], *h, P)
        labels.append(n)
        ms.append(m)
        cfs.append(cf)
        nsc.append(len(yy))
        og = oldg(ff, yy)
        if phase == 'cut':
            old = np.load(_REPO / 'results/extrasensory/results/a1_c24_unseen_replay' / f'CAPTURE-24__{b}__{s}.npz')['cut__m'][i, [0, 1, 3, 4, 6], 0, :]
        elif ds == 'ES':
            if n != 'identity':
                axis_old.append(og)
                continue
            old = U['orig__m'][i, [0, 1, 3, 4, 6], 0, :]
        else:
            old = U['m'][i, j, :, 0, :]
        oldcheck(m, og, old)
    if phase == 'all':
        axisidx = [labels.index(n) for n in ('x60', 'y60', 'z60')]
        rotm = np.mean(np.array(ms)[axisidx], axis=0)
        rotcf = np.sum(np.array(cfs)[axisidx], axis=0)
        if ds == 'ES':
            oldcheck(rotm, np.mean(axis_old, axis=0), U['rot60__m'][i, [0, 1, 3, 4, 6], 0, :])
        labels.append('rot60')
        ms.append(rotm)
        cfs.append(rotcf)
        nsc.append(len(ys))
    if ds == 'C24' and b == 'ffy' and (phase == 'all'):
        labels.append('identity_late')
        cm = A.cut_masks('CAPTURE-24', z, u)
        if cm is None:
            m = np.full((5, 3), np.nan)
            cf = np.zeros((5, len(b0), len(b0)), int)
            og = np.full(3, np.nan)
            nw = 0
        else:
            ff = fz['F_sc_identity'][cm[2]]
            yy = ys[cm[2]]
            nw = len(yy)
            m, cf = pred_metrics(ff, yy, W0, b0, G['adj'], *h, P)
            og = oldg(ff, yy)
        old = np.load(_REPO / 'results/extrasensory/results/a1_c24_unseen_replay' / f'CAPTURE-24__ffy__{s}.npz')['same_late__m'][i, [0, 1, 3, 4, 6], 0, :]
        oldcheck(m, og, old)
        ms.append(m)
        cfs.append(cf)
        nsc.append(nw)
    if ds == 'PA':
        for pi, target in enumerate(U['targets']):
            ok = z['ok_sc'][:, pi].astype(bool)
            for before in (0, 1):
                labels.append(f'{target}_{before}')
                if ok.sum() < 30 or z['ok_vis'][:, pi].sum() < 30:
                    m = np.full((5, 3), np.nan)
                    cf = np.zeros((5, len(b0), len(b0)), int)
                    og = np.full(3, np.nan)
                else:
                    ff = z['F_sc_identity' if before == 0 else 'F_sc_' + str(target)][ok]
                    yy = ys[ok]
                    m, cf = pred_metrics(ff, yy, W0, b0, G['adj'], *h, P)
                    og = oldg(ff, yy)
                old = U['mr'][i, pi, before, :, 0, :]
                oldcheck(m, og, old)
                ms.append(m)
                cfs.append(cf)
                nsc.append(int(ok.sum()))
    if ds == 'ES':
        Fw = z['F_w']
        yw = z['y_w'].astype(int)
        labels.append('watch')
        if len(yw) < 30:
            m = np.full((5, 3), np.nan)
            cf = np.zeros((5, len(b0), len(b0)), int)
            og = np.full(3, np.nan)
        else:
            m, cf = pred_metrics(Fw, yw, W0, b0, G['adj'], *h, P)
            og = oldg(Fw, yw)
        old = U['watch__m'][i, [0, 1, 3, 4, 6], 0, :]
        oldcheck(m, og, old)
        ms.append(m)
        cfs.append(cf)
        nsc.append(len(yw))
    assert err < 1e-09 and oldgerr < 1e-09, (key, err, oldgerr)
    savez(dest, skip=False, user=u, seed_index=si, group=G['group'], cfg=json.dumps(cfg), names=np.array(labels), m=np.array(ms), cf=np.array(cfs), nsc=nsc, q=G['q'], adj=G['adj'], SP_error=err, oldG_error=oldgerr, fingerprint=fingerprint(), selection_sha=selected_sha)
    return key

def checks():
    rng = np.random.default_rng(3)
    F = rng.normal(size=(256, 64)).astype('float32')
    y = np.arange(256) % 6
    W = np.zeros((6, 64), dtype='float32')
    b = np.zeros(6, dtype='float32')
    off = rng.normal(size=(256, 6)).astype('float32')
    p = _REPO / 'results/decomposition/trial/synthetic.npz'
    p.unlink(missing_ok=True)
    aa = fit(F, y, W, b, off, 123, 0.005, p)
    bb = C.train_linear(F, y, W, b, off, 123, 0.005, C.SNAPS)
    err = max((float(np.max(abs(x - z))) for ep in C.SNAPS for x, z in zip(aa[ep], bb[ep])))
    assert err == 0, err
    again = fit(F, y, W, b, off, 123, 0.005, p)
    assert all((np.array_equal(x, z) for ep in C.SNAPS for x, z in zip(aa[ep], again[ep])))
    finalrng = str(np.load(p)['rng'])
    p.unlink()
    fit(F, y, W, b, off, 123, 0.005, p, maxepochs=5)
    resumed = fit(F, y, W, b, off, 123, 0.005, p)
    assert all((np.array_equal(x, z) for ep in C.SNAPS for x, z in zip(aa[ep], resumed[ep]))) and str(np.load(p)['rng']) == finalrng
    tt = tasklist()
    info = []
    for ds, base, s in allunits():
        us = users(ds, base, s)
        assert len(us) == len(set(us))
        for u in us:
            q, old, g = q_for(ds, base, u)
            assert len(q) == np.load(featurepath(ds, base, s, u))['W'].shape[0]
        info.append([ds, base, s, len(us)])
    save(_REPO / 'results/decomposition/trial/checks.json', dict(synthetic_error=err, units=info, tasks=len(tt), fingerprint=fingerprint()))
    print('CHECKS PASS', len(tt), flush=True)

def runphase(ex, fun, tt, label):
    done = 0
    total = len(tt)
    t0 = time.time()
    futures = {ex.submit(fun, t): t for t in tt}
    for f in as_completed(futures):
        k = f.result()
        done += 1
        GU.atomic_json(_REPO / 'results/decomposition/status.json', dict(stage=label, done=done, total=total, elapsed_s=time.time() - t0, last=k))
        if done % 40 == 0 or done == total:
            print(label, done, total, flush=True)

def inputs_manifest():
    small = {PRIOR, Path(C.__file__), Path(A.__file__), Path(GU.__file__), Path(_iotj_path('processed/split/PAAWSFL/split_meta.json')), C.PDS / 'clients.json'}
    large = set()
    for ds, b, s in allunits():
        small.add(unitpath(ds, b, s))
        cfg = unitpath(ds, b, s).with_suffix('.cfg.json') if ds == 'ES' else _REPO / ('results/paaws/results/cfg' if ds == 'PA' else 'results/candidates/results/a1') / f"{('PAAWSFL' if ds == 'PA' else 'CAPTURE-24')}__{b}__{s}.{('json' if ds == 'PA' else 'cfg.json')}"
        small.add(cfg)
        if ds == 'C24' and b == 'ffy':
            small.add(_REPO / 'results/extrasensory/results/a1_c24_unseen_replay' / f'CAPTURE-24__ffy__{s}.npz')
        for u in users(ds, b, s):
            large.add(featurepath(ds, b, s, u))
            if ds == 'C24':
                large.add(Path(_iotj_path('derived/sensor/fc')) / b / f'fed{s}' / f'{u}.npz')
                if (C.C24_ENR / f'{u}.npz').exists():
                    large.add(C.C24_ENR / f'{u}.npz')
                if b == 'ffy':
                    small.update([C.SPL / 'CAPTURE-24' / f'{u}.npz', C.UNI / 'CAPTURE-24' / f'{u}.npz'])
    return [dict(path=str(p.resolve()), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, sha256=sha(p) if p in small else None) for p in sorted(small | large)]

def freeze_inputs():
    current = inputs_manifest()
    p = _REPO / 'results/decomposition/input_manifest.json'
    if p.exists():
        assert read(p) == current, 'Input manifest changed; checkpoint reuse refused'
    else:
        save(p, current)
    fingerprint.cache_clear()

def record_stats(M, ids, ds, b, s, phase, name, seed):
    ok = np.all(np.isfinite(M[:, [0, 1, 2, 4], :]), axis=(1, 2))
    M = M[ok]
    ids = np.array(ids)[ok]
    n = len(M)
    if n < 3:
        return dict(n=n, users=ids.tolist())
    boot = C.make_boot(n, seed)
    acc = M[:, :, 0]
    S, G, Sh, Sah, P = acc.T
    assert np.max(abs(G - S + (P - G) - (P - S))) < 1e-10
    rules = {('C24', 'all', 'identity'): 'P', ('C24', 'all', 'identity_late'): 'P', ('C24', 'all', 'my'): 'G', ('C24', 'cut', 'identity'): 'Sh', ('PA', 'all', 'identity'): 'P', ('PA', 'all', 'mx'): 'G', ('ES', 'all', 'identity'): 'P'}
    for target in ('RightWrist', 'RightWaist', 'RightAnkle'):
        rules['PA', 'all', target + '_0'] = 'P'
        rules['PA', 'all', target + '_1'] = 'G'
    rule = rules.get((ds, phase, name))
    pairs = {k: C.vci(x, boot) for k, x in {'P-S': P - S, 'G-S': G - S, 'P-G': P - G, 'Sh-S': Sh - S, 'Sh-P': Sh - P, 'G-P': G - P}.items()}
    result = dict(n=n, users=ids.tolist(), mean={c: M[:, i, :].mean(0).tolist() for i, c in enumerate(CELLS)}, pairs=pairs, rule=rule, best=max(('S', 'G', 'Sh', 'P'), key=lambda c: float(acc[:, CELLS.index(c)].mean())), below_S=float(np.mean(P - S < -1e-10)), below_S_ties=int(np.sum(np.abs(P - S) <= 1e-10)))
    if rule is not None:
        rr = acc[:, CELLS.index(rule)]
        result['pairs'].update({'selected-P': C.vci(rr - P, boot), 'selected-S': C.vci(rr - S, boot)})
        result.update(harm=float(np.mean(rr - P < -1e-10)), harm_ties=int(np.sum(np.abs(rr - P) <= 1e-10)), harm2=float(np.mean(rr <= P - 2)), dq=np.percentile(rr - P, [10, 50, 90]).tolist())
    return result

def summarize():
    out = []
    units = {}
    errors = []
    selected_sha = sha(_REPO / 'results/decomposition/selected.json')
    for ui, (ds, b, s) in enumerate(allunits()):
        for phase in ['all', 'cut'] if ds == 'C24' and b == 'ffy' else ['all']:
            rr = []
            ids = []
            names = None
            confs = []
            nsc = []
            for t in [t for t in tasklist() if t[:4] == (ds, b, s, phase)]:
                z = np.load(_REPO / 'results/decomposition/results' / f'{ident(t)}.npz')
                assert str(z['fingerprint']) == fingerprint() and str(z['selection_sha']) == selected_sha
                if bool(z['skip']):
                    continue
                nn = [str(x) for x in z['names']]
                assert names is None or names == nn
                names = nn
                assert str(z['user']) == t[4]
                ids.append(t[4])
                rr.append(z['m'])
                confs.append(z['cf'])
                nsc.append(z['nsc'])
                errors.append([float(z['SP_error']), float(z['oldG_error'])])
            M = np.array(rr)
            units[ds, b, s, phase] = (ids, names, M)
            savez(_REPO / 'results/decomposition/units' / f'{ident((ds, b, s, phase))}.npz', users=ids, names=names, m=M, cf=np.array(confs), nsc=np.array(nsc), cells=CELLS, fingerprint=fingerprint(), selection_sha=selected_sha)
            for ni, name in enumerate(names):
                out.append(dict(ds=ds, base=b, seed=s, phase=phase, condition=name, **record_stats(M[:, ni], ids, ds, b, s, phase, name, 20261108 + 1000 * ui + ni)))
    pooled = []
    for ds, b in [('C24', 'v3'), ('C24', 'ffy'), ('PA', 'fl'), ('PA', 'ffl'), ('ES', 'S'), ('ES', 'Ssp')]:
        for phase in ['all', 'cut'] if ds == 'C24' and b == 'ffy' else ['all']:
            us, nn, mm = units[ds, b, 0, phase]
            stack = []
            for s in range(3):
                ids, names, M = units[ds, b, s, phase]
                assert set(ids) == set(us) and names == nn
                stack.append(M[[ids.index(u) for u in us]])
            assert all((np.array_equal(np.isfinite(stack[0]), np.isfinite(x)) for x in stack[1:]))
            mean = np.mean(stack, axis=0)
            for ni, name in enumerate(nn):
                pooled.append(dict(ds=ds, base=b, seed='user_mean_3_seeds', phase=phase, condition=name, **record_stats(mean[:, ni], us, ds, b, 0, phase, name, 20261108 + 1000 * len(pooled) + ni)))
    changes = []
    comparisons = [('PA', b, 'all', 'RightWrist_0', 'all', 'RightWrist_1') for b in ('fl', 'ffl')] + [('C24', b, 'all', 'identity', 'all', 'rot60') for b in ('v3', 'ffy')] + [('C24', 'ffy', 'all', 'identity_late', 'cut', 'identity')]
    for ds, b, p0, n0, p1, n1 in comparisons:
        for sd in [0, 1, 2, 'mean']:
            dif = []
            uid = None
            for s in range(3) if sd == 'mean' else [sd]:
                ids0, names, M = units[ds, b, s, p0]
                ids1, names1, M1 = units[ds, b, s, p1]
                ids = [u for u in ids0 if u in ids1]
                base = M[[ids0.index(u) for u in ids], names.index(n0), :, 0]
                after = M1[[ids1.index(u) for u in ids], names1.index(n1), :, 0]
                dd = np.stack([base[:, 4] - base[:, 0] - (after[:, 4] - after[:, 0]), after[:, 1] - after[:, 0] - (base[:, 1] - base[:, 0]), after[:, 4] - after[:, 1] - (base[:, 4] - base[:, 1])], 1)
                assert np.all(np.isfinite(dd))
                assert uid is None or uid == ids
                uid = ids
                dif.append(dd)
            d = np.mean(dif, axis=0)
            boot = C.make_boot(len(d), 20261109 + len(changes))
            changes.append(dict(ds=ds, base=b, seed=sd, before=n0, after=n1, n=len(d), benefit_decrease=C.vci(d[:, 0], boot), habit_change=C.vci(d[:, 1], boot), appearance_change=C.vci(d[:, 2], boot)))
    save(_REPO / 'results/decomposition/summary.json', dict(seed_specific=out, user_seed_mean=pooled, changes=changes, max_SP_error=float(np.max(np.array(errors)[:, 0])), max_oldG_error=float(np.max(np.array(errors)[:, 1])), fingerprint=fingerprint(), selection_sha=selected_sha))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checks-only', action='store_true')
    ap.add_argument('--freeze-inputs', action='store_true')
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    if a.checks_only:
        return checks()
    if a.freeze_inputs:
        return freeze_inputs()
    freeze_inputs()
    tt = tasklist()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        runphase(ex, gridtask, tt, 'grid')
        choose()
        runphase(ex, evaltask, tt, 'eval')
    summarize()
    assert read(_REPO / 'results/decomposition/input_manifest.json') == inputs_manifest()
    save(_REPO / 'results/decomposition/status.json', dict(stage='DONE', done=len(tt), total=len(tt)))
    (_REPO / 'results/decomposition/DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf8')
if __name__ == '__main__':
    main()
