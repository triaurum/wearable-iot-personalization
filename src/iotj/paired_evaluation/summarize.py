from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import json, csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import bootstrap, binomtest
import run as Q
HERE = Q.OUT

def pooled(ds, b, name, phase='all'):
    zz = [Q.unit(ds, b, s, phase) for s in range(3)]
    users = list(map(str, zz[0]['users']))
    mats = []
    confs = []
    for z in zz:
        ix = [list(map(str, z['users'])).index(u) for u in users]
        j = list(z['names']).index(name)
        mats.append(z['m'][ix, j])
        confs.append(z['cf'][ix, j])
    return (users, np.mean(mats, axis=0), np.array(confs))

def exact(d):
    d = np.asarray(d, float)
    n = len(d)
    target = abs(d.mean())
    hit = 0
    for start in range(0, 2 ** n, 32768):
        ints = np.arange(start, min(start + 32768, 2 ** n), dtype=np.uint32)
        signs = 2 * (ints[:, None] >> np.arange(n, dtype=np.uint32) & 1).astype(float) - 1
        hit += int((abs(signs @ d / n) >= target - 1e-12).sum())
    return hit / 2 ** n

def stats(d, small=False):
    d = np.asarray(d, float)
    missing = int((~np.isfinite(d)).sum())
    d = d[np.isfinite(d)]
    assert len(d) > 0
    if small:
        assert len(d) == 19 and missing == 0
    out = dict(mean=float(d.mean()), ci=Q.boot(d), **Q.counts(d))
    out['missing'] = missing
    if small:
        if np.ptp(d) == 0:
            bca = None
            out['bca_status'] = 'undefined_constant_difference'
            out['degenerate_empirical_interval'] = [float(d[0]), float(d[0])]
        else:
            bc = bootstrap((d,), np.mean, n_resamples=20000, method='BCa', random_state=20261109)
            bca = [float(bc.confidence_interval.low), float(bc.confidence_interval.high)]
            assert np.isfinite(bca).all()
            out['bca_status'] = 'computed'
        nsign = out['positive'] + out['negative']
        out.update(bca=bca, loo=[float(((d.sum() - d) / (len(d) - 1)).min()), float(((d.sum() - d) / (len(d) - 1)).max())], signflip_p=exact(d), sign_p=float(binomtest(out['positive'], nsign, 0.5).pvalue) if nsign else 1.0)
    return out

def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    v = 0
    for k, i in enumerate(order):
        v = max(v, (len(ps) - k) * ps[i])
        adj[i] = min(v, 1.0)
    return adj.tolist()

def writecsv(name, rows):
    keys = list(dict.fromkeys((k for row in rows for k in row)))
    p = HERE / name
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def existing():
    out = []
    individual = []
    for b in ['fl', 'ffl']:
        u, L, _ = pooled('PA', b, 'RightWrist_0')
        _, R, _ = pooled('PA', b, 'RightWrist_1')
        for name, d in [('benefit_decrease', L[:, 4, 0] - L[:, 0, 0] - (R[:, 4, 0] - R[:, 0, 0])), ('G-P', R[:, 1, 0] - R[:, 4, 0]), ('G-S', R[:, 1, 0] - R[:, 0, 0])]:
            out.append(dict(setting=b, contrast=name, **stats(d, True)))
            individual.extend((dict(setting=b, user=uid, contrast=name, difference=float(x)) for uid, x in zip(u, d)))
    adj = holm([r['signflip_p'] for r in out])
    sa = holm([r['sign_p'] for r in out])
    for r, p, sp in zip(out, adj, sa):
        r['signflip_holm'] = p
        r['sign_holm'] = sp
    Q.save(HERE / 'small_sample.json', out)
    writecsv('individual_contrasts.csv', individual)
    ct = []
    for ds, bs in [('C24', ['v3', 'ffy']), ('PA', ['fl', 'ffl']), ('ES', ['S', 'Ssp'])]:
        for b in bs:
            for phase in ['all', 'cut'] if ds == 'C24' and b == 'ffy' else ['all']:
                z = Q.unit(ds, b, 0, phase)
                for name in z['names']:
                    u, M, _ = pooled(ds, b, str(name), phase)
                    P = M[:, 4, 0]
                    for ref, x in [('P-S', P - M[:, 0, 0]), ('G-P', M[:, 1, 0] - P), ('Sh-P', M[:, 2, 0] - P)]:
                        c = Q.counts(x)
                        ct.append(dict(dataset=ds, setting=b, phase=phase, condition=str(name), contrast=ref, percent=100 * c['negative'] / c['n'], **c))
    writecsv('strict_counts.csv', ct)
    ext = []
    cond = [f'{a}{deg}' for a in 'xyz' for deg in [30, 60, 90]] + ['rs20', 'rs15', 'rs10', 'q10', 'q8', 'off05', 'off10', 'gain05', 'gain10', 'clip4', 'clip2', 'n001', 'n003', 'n01', 'n03']
    for ds, b in [('C24', 'v3'), ('C24', 'ffy'), ('PA', 'fl'), ('PA', 'ffl')]:
        for n in cond:
            u, M, _ = pooled(ds, b, n)
            ratios = []
            for s in range(3):
                z = np.load(Q.R.unitpath(ds, b, s))
                j = list(z['names']).index(n)
                maj = float(z['maj_vis'].mean())
                ratios.append(float((z['accS_vis'][:, j].mean() - maj) / (z['accS_vis'][:, 0].mean() - maj)))
            changed = [float(np.load(Q.R.unitpath(ds, b, s))['chg_vis'][:, list(np.load(Q.R.unitpath(ds, b, s))['names']).index(n)].mean()) for s in range(3)]
            ext.append(dict(dataset=ds, setting=b, condition=n, means=M[:, [0, 1, 2, 4], 0].mean(0).tolist(), G_minus_P=stats(M[:, 1, 0] - M[:, 4, 0]), retention=ratios, retention_pass=bool(min(ratios) >= 0.5), changed_fraction=changed))
    Q.save(HERE / 'extended_sensing.json', ext)
    rec = []
    awake = []
    for ds, b in [('PA', 'fl'), ('PA', 'ffl'), ('C24', 'ffy')]:
        names = ['RightWrist_0', 'RightWrist_1'] if ds == 'PA' else ['identity_late']
        phases = ['all'] if ds == 'PA' else ['all', 'cut']
        for phase in phases:
            for name in names if phase == 'all' else ['identity']:
                us, M, cfs = pooled(ds, b, name, phase)
                cs = cfs.astype(float)
                cnt = cs[:, :, 0].sum(-1)
                diag = np.diagonal(cs, axis1=-2, axis2=-1)
                delta = np.divide(diag[:, :, 4] - diag[:, :, 0], cnt, out=np.full_like(cnt, np.nan), where=cnt > 0) * 100
                for j in range(6):
                    vals = np.nanmean(delta[:, :, j], axis=0)
                    ok = np.isfinite(vals)
                    rec.append(dict(dataset=ds, setting=b, phase=phase, condition=name, activity=j, n=int(ok.sum()), P_minus_S=float(np.mean(vals[ok]))))
                awake_cf = cs.copy()
                awake_cf[:, :, :, 3, :] = 0
                den = awake_cf.sum((-1, -2))
                num = np.diagonal(awake_cf, axis1=-2, axis2=-1).sum(-1)
                acc = np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0) * 100
                acc = acc.mean(0)
                awake.append(dict(dataset=ds, setting=b, phase=phase, condition=name, n=int(np.isfinite(acc[:, 0]).sum()), means=np.nanmean(acc, axis=0).tolist(), benefit=stats(acc[:, 4] - acc[:, 0]), G_minus_P=stats(acc[:, 1] - acc[:, 4])))
    us, E, ec = pooled('C24', 'ffy', 'identity', 'cut')
    au, AL, ac = pooled('C24', 'ffy', 'identity_late')
    ix = [au.index(u) for u in us]
    ac = ac[:, ix]
    assert np.array_equal(ec[:, :, 0].sum(-1), ac[:, :, 0].sum(-1))
    cnt = ec[:, :, 0].sum(-1).astype(float)
    present = cnt[0] >= 5
    for i, u in enumerate(us):
        z = Q.C.Z('CAPTURE-24', 'ffy', 0, u)
        cm = Q.A.cut_masks('CAPTURE-24', z, u)
        n = np.bincount(z['y_tr'][cm[0]].astype(int), minlength=6)
        present[i] &= n > 0

    def adv(cs):
        dg = np.diagonal(cs, axis1=-2, axis2=-1)
        return np.divide(dg[:, :, 4] - dg[:, :, 0], cnt, out=np.full_like(cnt, np.nan), where=cnt > 0) * 100
    dif = adv(ec) - adv(ac)
    weighted = np.where(present[None], dif, np.nan)
    per_user = np.nanmean(weighted, axis=2).mean(0)
    Q.save(HERE / 'recall_common.json', dict(n=len(us), early_minus_all_common_equalclass=stats(per_user), minimum_score_count=5, activity_count=present.sum(1).tolist()))
    writecsv('per_class_recall.csv', rec)
    Q.save(HERE / 'non_sleep.json', awake)
    assert exact(np.array([1.0, 1.0, 1.0])) == 0.25

def gap():
    if not (HERE / 'DONE_gap').exists():
        return
    rows = []
    rr = []
    excluded = []
    for s in range(3):
        selected = Q.read(HERE / 'gap_selected.json')[str(s)]
        us = selected['users']
        mm = []
        early = []
        old = []
        for ss, u in Q.tasks_gap():
            if ss == s and u not in us:
                z = np.load(HERE / 'gap_grid' / f'{s}_{u}.npz')
                excluded.append(json.loads(str(z['info'])))
        allz = Q.unit('C24', 'ffy', s)
        cutz = Q.unit('C24', 'ffy', s, 'cut')
        ia = list(allz['names']).index('identity_late')
        for u in us:
            z = np.load(HERE / 'gap_results' / f'{s}_{u}.npz')
            assert not bool(z['skip'])
            assert str(z['fingerprint']) == Q.fingerprint() and str(z['selection_sha']) == Q.sha(HERE / 'gap_selected.json')
            mm.append(z['m'])
            info = json.loads(str(z['info']))
            rr.append(info)
            early.append(cutz['m'][list(map(str, cutz['users'])).index(u), 0])
            old.append(allz['m'][list(map(str, allz['users'])).index(u), ia])
        mm, early, old = (np.array(mm), np.array(early), np.array(old))
        rows.append(dict(seed=s, n=len(us), users=us, means=mm[:, :, 0].mean(0).tolist(), gap_minus_early=stats(mm[:, 4, 0] - early[:, 4, 0]), old_minus_gap=stats(old[:, 4, 0] - mm[:, 4, 0])))
        np.savez_compressed(HERE / f'gap_summary_{s}.npz', users=us, m=mm, early=early, old=old)
    us = sorted(set.intersection(*(set(r['users']) for r in rows)))
    arrays = []
    es = []
    olds = []
    for s in range(3):
        z = np.load(HERE / f'gap_summary_{s}.npz')
        ix = [list(z['users']).index(u) for u in us]
        arrays.append(z['m'][ix])
        es.append(z['early'][ix])
        olds.append(z['old'][ix])
    mm, ee, oo = (np.mean(arrays, 0), np.mean(es, 0), np.mean(olds, 0))
    Q.save(HERE / 'gap_summary.json', dict(seed_specific=rows, pooled=dict(n=len(us), means=mm[:, :, 0].mean(0).tolist(), gap_minus_early=stats(mm[:, 4, 0] - ee[:, 4, 0]), old_minus_gap=stats(oo[:, 4, 0] - mm[:, 4, 0])), metadata=rr, excluded=excluded))

def mirror():
    if not (HERE / 'DONE_mirror').exists():
        return
    rows = []
    for b in ['fl', 'ffl']:
        us, old, _ = pooled('PA', b, 'RightWrist_1')
        ms = []
        vis = []
        for s in range(3):
            zs = [np.load(HERE / 'mirror_results' / f'{b}_{s}_{u}.npz') for u in us]
            assert all((str(z['fingerprint']) == Q.fingerprint() for z in zs))
            ms.append([z['m'] for z in zs])
            vis.append([float(z['visible_S']) for z in zs])
        ms = np.array(ms)
        M = ms.mean(0)
        rows.append(dict(setting=b, n=len(us), users=us, means=M[:, :, 0].mean(0).tolist(), visible_S=float(np.mean(vis)), comparisons=[dict(candidate=c, **stats(M[:, j, 0] - old[:, 1, 0])) for j, c in enumerate(Q.CELLS) if c != 'Sah'], seed_means=ms[:, :, :, 0].mean(1).tolist()))
    Q.save(HERE / 'mirror_summary.json', rows)

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False})
    with (HERE / 'individual_contrasts.csv').open(encoding='utf-8-sig') as f:
        rs = list(csv.DictReader(f))
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True)
    for ax, b, title in zip(axs, ['fl', 'ffl'], ['Participating users', 'New users']):
        for k, c in enumerate(['benefit_decrease', 'G-P', 'G-S']):
            vals = sorted((float(r['difference']) for r in rs if r['setting'] == b and r['contrast'] == c))
            ys = np.arange(19)
            ax.scatter(vals, ys, marker=['o', 's', '^'][k], s=15, color=['#397BA8', '#C67F4B', '#354352'][k], label=['Left-to-right benefit decrease', 'Right-wrist G minus P', 'Right-wrist G minus S'][k])
        ax.axvline(0, lw=0.6, color='gray')
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('Accuracy points', fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel('Participants ranked within contrast', fontsize=8)
    axs[1].legend(fontsize=6, loc='lower right')
    fig.tight_layout()
    fig.canvas.draw()
    fig.savefig(HERE / 'individual_contrasts.pdf')
    fig.savefig(HERE / 'individual_contrasts.svg')
    fig.savefig(HERE / 'individual_contrasts.png', dpi=300)
    plt.close(fig)

def main():
    Q.validate_manifest()
    existing()
    gap()
    mirror()
    plot()
    Q.validate_manifest()
    print('SUMMARIES COMPLETE')
if __name__ == '__main__':
    main()
