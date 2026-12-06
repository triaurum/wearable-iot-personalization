from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
for _env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_env] = '1'
import sys, json, time, hashlib, argparse, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = _REPO / 'src/iotj/paired_evaluation'
OUT = _REPO / 'results/paired_evaluation'
ROOT = _REPO / '.'
FIX = _REPO / 'src/iotj/decomposition'
spec = importlib.util.spec_from_file_location('reference_fix', _REPO / 'src/iotj/decomposition/run.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
C, A = (R.C, R.A)
CELLS = R.CELLS
GRID = R.GRID

def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def save(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(tmp, p)

def savez(p, **d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **d)
    os.replace(tmp, p)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fingerprint():
    paths = [_REPO / 'src/iotj/paired_evaluation/run.py', _REPO / 'src/iotj/paired_evaluation/summarize.py', OUT / 'input_manifest.json']
    return hashlib.sha256(''.join((sha(p) for p in paths if p.exists())).encode()).hexdigest()

def input_manifest():
    small = {_REPO / 'results/decomposition/selected.json', Path(C.__file__), Path(A.__file__), _REPO / 'src/iotj/decomposition/run.py', R.PRIOR, C.PDS / 'clients.json', Path(_iotj_path('processed/split/PAAWSFL/split_meta.json'))}
    big = set()
    for ds, bs in [('C24', ['v3', 'ffy']), ('PA', ['fl', 'ffl']), ('ES', ['S', 'Ssp'])]:
        for b in bs:
            for s in range(3):
                small.add(_REPO / 'results/decomposition/units' / f'{ds}__{b}__{s}__all.npz')
                small.add(R.unitpath(ds, b, s))
                if ds == 'C24' and b == 'ffy':
                    small.add(_REPO / 'results/decomposition/units' / f'{ds}__{b}__{s}__cut.npz')
    for s, u in tasks_gap():
        big.update([C.folder('CAPTURE-24', 'ffy', s) / f'{u}.npz', C.SPL / 'CAPTURE-24' / f'{u}.npz', C.UNI / 'CAPTURE-24' / f'{u}.npz'])
        if (C.C24_ENR / f'{u}.npz').exists():
            big.add(C.C24_ENR / f'{u}.npz')
    for b, s, u in mirror_tasks():
        big.update([R.featurepath('PA', b, s, u), Path(_iotj_path('processed/unified/PAAWSFL')) / f'{u}.npz', Path(_iotj_path('processed/unified/PAAWSFL/targets')) / f'{u}_RightWrist.npy', Path(_iotj_path('processed/split/PAAWSFL')) / f'{u}.npz'])
        i = list(map(str, unit('PA', b, s)['users'])).index(u)
        small.add(_REPO / 'results/decomposition/grid' / f'PA__{b}__{s}__all__{u}__{i}.npz')
    for folder in ['fl', 'ffl']:
        small.update(Path(_iotj_path('derived/paawsfl/models'), folder).glob('**/G_sbn.pt'))
    small.update([_REPO / 'src/iotj/paaws' / f for f in ['paawsfl_feat.py', 'paawsfl_common.py']])
    small.update([_REPO / 'src/iotj/sensing' / f for f in ['sens_feat.py', 'sens_common.py']])
    sys.path.insert(0, str(_REPO / 'src/iotj/paaws'))
    import paawsfl_feat
    for mod in list(sys.modules.values()):
        fp = getattr(mod, '__file__', None)
        if fp:
            pp = Path(fp)
            if pp.suffix == '.py' and pp.is_relative_to(_REPO / 'src/iotj') and (not pp.is_relative_to(HERE)):
                small.add(pp)
    return dict(small={str(p): sha(p) for p in sorted(small)}, large={str(p): dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in sorted(big)})

def validate_manifest():
    assert input_manifest() == read(OUT / 'input_manifest.json'), 'source inputs changed'

def counts(d):
    d = np.asarray(d, float)
    missing = int((~np.isfinite(d)).sum())
    d = d[np.isfinite(d)]
    return dict(negative=int((d < -1e-10).sum()), tie=int((abs(d) <= 1e-10).sum()), positive=int((d > 1e-10).sum()), n=len(d), missing=missing)

def boot(d, seed=20261109, n=2000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    v = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]

def nearest(t, ts):
    ts = np.sort(ts)
    j = np.searchsorted(ts, t)
    return np.minimum(abs(t - ts[np.clip(j, 0, len(ts) - 1)]), abs(t - ts[np.clip(j - 1, 0, len(ts) - 1)])) - 10

def unit(ds, b, s, phase='all'):
    return np.load(_REPO / 'results/decomposition/units' / f'{ds}__{b}__{s}__{phase}.npz')

def tasks_gap():
    return [(s, u) for s in range(3) for u in map(str, unit('C24', 'ffy', s, 'cut')['users'])]

def prepare_gap(s, u):
    z = C.Z('CAPTURE-24', 'ffy', s, u)
    cm = A.cut_masks('CAPTURE-24', z, u)
    if cm is None:
        return None
    ts = z['t_sc'][cm[2]]
    dt = nearest(z['t_tr'], ts)
    de = nearest(z['t_enr'], ts)
    m, e = (dt >= 3600, de >= 3600)
    info = dict(user=u, seed=s, ntr=int(m.sum()), nenr=int(e.sum()), nsc=len(ts), old_train_gap=[float(np.min(nearest(z['t_tr'], ts))), float(np.median(nearest(z['t_tr'], ts)))], old_select_gap=[float(np.min(nearest(z['t_enr'], ts))), float(np.median(nearest(z['t_enr'], ts)))], new_train_gap=[float(dt[m].min()), float(np.median(dt[m]))] if m.any() else [], new_select_gap=[float(de[e].min()), float(np.median(de[e]))] if e.any() else [], late_train=int((z['t_tr'][m] >= ts.min()).sum()), selection_hours=np.bincount(C.hours('CAPTURE-24', z['t_enr'][e]), minlength=24).tolist(), eligible=bool(m.sum() >= 200 and e.sum() >= 30))
    return (z, cm, m, e, info)

def fit_cp(F, y, W, b, off, seed, lr, path):
    old = R.HERE
    R.HERE = _REPO / 'src/iotj/paired_evaluation'
    try:
        return R.fit(F, y, W, b, off, seed, lr, path)
    finally:
        R.HERE = old

def gap_grid(task):
    s, u = task
    p = OUT / 'gap_grid' / f'{s}_{u}.npz'
    if p.exists():
        assert str(np.load(p)['fingerprint']) == fingerprint()
        return
    pre = prepare_gap(s, u)
    if pre is None:
        savez(p, skip=True, fingerprint=fingerprint())
        return
    z, cm, m, e, info = pre
    if m.sum() < 200 or e.sum() < 30:
        savez(p, skip=True, info=json.dumps(info), fingerprint=fingerprint())
        return
    F, y, Fe, ye = (z['F_tr'][m], z['y_tr'][m].astype(int), z['F_enr'][e], z['y_enr'][e].astype(int))
    W0, b0 = (z['W'], z['b'])
    q = R.q_for('C24', 'ffy', u)[0]
    adj = C.prior_u(np.bincount(y, minlength=6)) - np.log(q)
    w = []
    bb = []
    val = []
    seed = C.lseed(C.c24_users().index(u))
    Str = C.lin(F, W0, b0)
    Sen = C.lin(Fe, W0, b0)
    for lr in C.LRS:
        pp = fit_cp(F, y, W0, b0, None, seed, lr, OUT / 'checkpoints' / f'gap_{s}_{u}' / f'P{lr}.npz')
        hh = fit_cp(F, y, np.zeros_like(W0), np.zeros_like(b0), Str + adj, seed, lr, OUT / 'checkpoints' / f'gap_{s}_{u}' / f'h{lr}.npz')
        for ep in C.SNAPS:
            wp, bp = pp[ep]
            wh, bh = hh[ep]
            w.append([wp, wh])
            bb.append([bp, bh])
            h = C.lin(Fe, wh, bh)
            val.append([100 * np.mean(C.lin(Fe, wp, bp).argmax(1) == ye), 100 * np.mean((Sen + h).argmax(1) == ye), 100 * np.mean((Sen + adj + h).argmax(1) == ye)])
    info['train_counts'] = np.bincount(y, minlength=6).tolist()
    info['train_hours'] = np.bincount(C.hours('CAPTURE-24', z['t_tr'][m]), minlength=24).tolist()
    savez(p, skip=False, W=np.array(w), b=np.array(bb), val=val, adj=adj, info=json.dumps(info), fingerprint=fingerprint())

def choose_gap():
    out = {}
    for s in range(3):
        us = []
        v = []
        for ss, u in tasks_gap():
            if ss != s:
                continue
            z = np.load(OUT / 'gap_grid' / f'{s}_{u}.npz')
            if not bool(z['skip']):
                us.append(u)
                v.append(z['val'])
        means = np.mean(v, axis=0)
        sel = {c: sorted(range(len(GRID)), key=lambda i: (-round(float(means[i, j]), 10), GRID[i][0], GRID[i][1]))[0] for j, c in enumerate(['P', 'Sh', 'Sah'])}
        out[str(s)] = dict(users=us, indices=sel, grid_means=means.tolist())
    save(OUT / 'gap_selected.json', out)

def gap_eval(task):
    s, u = task
    p = OUT / 'gap_results' / f'{s}_{u}.npz'
    if p.exists():
        assert str(np.load(p)['fingerprint']) == fingerprint() and str(np.load(p)['selection_sha']) == sha(OUT / 'gap_selected.json')
        return
    g = np.load(OUT / 'gap_grid' / f'{s}_{u}.npz')
    if bool(g['skip']):
        savez(p, skip=True, fingerprint=fingerprint(), selection_sha=sha(OUT / 'gap_selected.json'))
        return
    z, cm, m, e, info = prepare_gap(s, u)
    F = z['F_sc_identity'][cm[2]]
    y = z['y_sc'][cm[2]].astype(int)
    idx = read(OUT / 'gap_selected.json')[str(s)]['indices']
    P = (g['W'][idx['P'], 0], g['b'][idx['P'], 0])
    h1 = (g['W'][idx['Sh'], 1], g['b'][idx['Sh'], 1])
    h2 = (g['W'][idx['Sah'], 1], g['b'][idx['Sah'], 1])
    met, cf = R.pred_metrics(F, y, z['W'], z['b'], g['adj'], h1, h2, P)
    savez(p, skip=False, m=met, cf=cf, info=g['info'], fingerprint=fingerprint(), selection_sha=sha(OUT / 'gap_selected.json'))

def mirror_tasks():
    return [(b, s, str(u)) for b in ['fl', 'ffl'] for s in range(3) for u in unit('PA', b, s)['users']]

def mirror_one(t):
    b, s, u = t
    p = OUT / 'mirror_results' / f'{b}_{s}_{u}.npz'
    if p.exists():
        assert str(np.load(p)['fingerprint']) == fingerprint()
        return
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(_REPO / 'src/iotj/paaws'))
    import paawsfl_feat as PF
    PC = PF.PC
    zz = np.load(PC.UNI / f'{u}.npz')
    spl = np.load(PC.SPL / f'{u}.npz')
    part = spl['part']
    raw = np.load(PC.UNI / 'targets' / f'{u}_RightWrist.npy', mmap_mode='r')
    z = R.load('PA', b, s, u)
    ids = np.where(part == 3)[0]
    vids = np.where(part == 2)[0]
    ok = z['ok_sc'][:, 0].astype(bool)
    ov = z['ok_vis'][:, 0].astype(bool)
    assert np.array_equal(zz['t'][ids], z['t_sc']) and np.array_equal(spl['yk'][ids].astype(int), z['y_sc'].astype(int))
    assert np.array_equal(zz['t'][vids], z['t_vis']) and np.array_equal(spl['yk'][vids].astype(int), z['y_vis'].astype(int))
    assert np.array_equal(zz['ok'][ids, 0].astype(bool), ok) and np.array_equal(zz['ok'][vids, 0].astype(bool), ov)
    assert Path(str(z['model'])).resolve() == PF.model_file(b, s, u).resolve()
    model = PF.net(PF.model_file(b, s, u))
    head = model.head if hasattr(model, 'head') else model.fc
    assert np.array_equal(head.weight.detach().cpu().numpy(), z['W']) and np.array_equal(head.bias.detach().cpu().numpy(), z['b'])
    F0, _ = PF.KW.feats_logits(model, np.ascontiguousarray(raw[ids]), None)
    F0 = F0.cpu().numpy()[ok]
    ref = z['F_sc_RightWrist'][ok]
    ferr = float(abs(F0 - ref).max())
    assert ferr <= 1e-05, (t, ferr)
    y = z['y_sc'][ok].astype(int)
    cfg = read(_REPO / 'results/decomposition/selected.json')[f'PA__{b}__{s}__all']
    gi = np.load(_REPO / 'results/decomposition/grid' / f"PA__{b}__{s}__all__{u}__{list(map(str, unit('PA', b, s)['users'])).index(u)}.npz")
    P = C.train_linear(z['F_tr'], z['y_tr'].astype(int), z['W'], z['b'], None, C.lseed(list(map(str, unit('PA', b, s)['users'])).index(u)), cfg['P'][1], (cfg['P'][0],))[cfg['P'][0]]
    h1 = (gi['W'][cfg['Sh_index']], gi['b'][cfg['Sh_index']])
    h2 = (gi['W'][cfg['Sah_index']], gi['b'][cfg['Sah_index']])
    adj = gi['adj']
    for W, bias, off in [(z['W'], z['b'], 0), (z['W'], z['b'], adj), (h1[0], h1[1], None), (P[0], P[1], 0)]:
        a = C.lin(F0, W, bias)
        bb = C.lin(ref, W, bias)
        if off is None:
            a = a + C.lin(F0, z['W'], z['b'])
            bb = bb + C.lin(ref, z['W'], z['b'])
        else:
            a = a + off
            bb = bb + off
        assert np.array_equal(a.argmax(1), bb.argmax(1)), (t, 'per-window prediction mismatch')
    m0, cf0 = R.pred_metrics(F0, y, z['W'], z['b'], adj, h1, h2, P)
    old = unit('PA', b, s)
    ui = list(map(str, old['users'])).index(u)
    ni = list(old['names']).index('RightWrist_1')
    assert np.array_equal(cf0, old['cf'][ui, ni]), (t, 'raw prediction mismatch')
    mult = np.array([-1, 1, 1], dtype='float32')[None, None, :]
    assert raw.shape[-1] == 3, raw.shape
    F, _ = PF.KW.feats_logits(model, np.ascontiguousarray(raw[ids[ok]] * mult), None)
    F = F.cpu().numpy()
    mv, cf = R.pred_metrics(F, y, z['W'], z['b'], adj, h1, h2, P)
    Fv, _ = PF.KW.feats_logits(model, np.ascontiguousarray(raw[vids[ov]] * mult), None)
    Fv = Fv.cpu().numpy()
    yv = z['y_vis'][ov].astype(int)
    vis = float(np.mean(C.lin(Fv, z['W'], z['b']).argmax(1) == yv) * 100)
    savez(p, m=mv, cf=cf, visible_S=vis, raw_error=ferr, model_sha=sha(PF.model_file(b, s, u)), fingerprint=fingerprint())

def pool_do(fun, tasks, workers, label):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut = [ex.submit(fun, t) for t in tasks]
        for i, f in enumerate(as_completed(fut), 1):
            f.result()
            save(OUT / f'status_{label}.json', dict(stage=label, done=i, total=len(fut)))
            print(label, i, len(fut), flush=True)

def checks():
    assert np.array_equal(nearest(np.array([0.0, 3610.0, 7200.0]), np.array([0.0, 7200.0])), [-10, 3580, -10])
    assert counts([-1, 0, 1, 1e-12]) == dict(negative=1, tie=2, positive=1, n=4, missing=0)
    meta = []
    for s in range(3):
        us = list(map(str, unit('C24', 'ffy', s, 'cut')['users']))
        ok = [u for u in us if prepare_gap(s, u) is not None]
        assert len(ok) == 149
        meta.append(dict(seed=s, n=len(ok)))
    for b, s, u in mirror_tasks()[:1]:
        z = R.load('PA', b, s, u)
        assert z['W'].shape == (6, 64)
        assert len(z['y_sc']) == len(z['ok_sc'])
        assert (_REPO / 'results/decomposition/grid' / f'PA__{b}__{s}__all__{u}__0.npz').exists()
    save(OUT / 'trial/checks.json', dict(pass_checks=True, cohorts=meta, mirror_tasks=len(mirror_tasks()), fingerprint=fingerprint()))
    print('CHECKS PASS', flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checks-only', action='store_true')
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--phase', choices=['gap', 'mirror'])
    ap.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()
    if args.freeze:
        save(OUT / 'input_manifest.json', input_manifest())
        print('INPUTS FROZEN')
        return
    if args.checks_only:
        checks()
        return
    validate_manifest()
    if args.phase == 'gap':
        pool_do(gap_grid, tasks_gap(), args.workers, 'gap_grid')
        choose_gap()
        pool_do(gap_eval, tasks_gap(), args.workers, 'gap_eval')
    elif args.phase == 'mirror':
        pool_do(mirror_one, mirror_tasks(), min(args.workers, 4), 'mirror')
    else:
        raise ValueError('phase required')
    validate_manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'DONE_{args.phase}').write_text(time.strftime('%Y-%m-%d %H:%M:%S'), encoding='utf8')
if __name__ == '__main__':
    main()
