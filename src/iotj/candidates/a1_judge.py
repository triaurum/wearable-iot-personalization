from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import time
import numpy as np
import fin_core as C
from fin_core import NAMES, SEEDS
OUT = C.RES / 'a1'
C24_EV = [('orig', 'Within-block'), ('rot60', 'Rotated 60 deg'), ('cut', 'Enrollment before test')]
ES_EV = [('orig', 'Chronological split'), ('rot60', 'Rotated 60 deg'), ('watch', 'Phone to watch')]
PA_EV = [('orig', 'Standard'), ('cut', 'Time-split'), ('right', 'Right wrist'), ('bottom', 'Inner wrist')]
BASE_NAME = {'v3': 'S (federated)', 'central': 'S_c (central)', 'y': 'unseen (central)', 'ffy': 'unseen (federated)', 'ra_v3': 'Federated augmentation', 'Sa': 'S_a (FedAvg only)', 'S': 'S (federated)', 'Sc': 'S_c (central)', 'babu': 'FedBABU', 'federated': 'federated (Seed 0)'}

def load(ds, base, s):
    f = OUT / f'{ds}__{base}__{s}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

def pair(R, ev, name, v='none', m='acc'):
    return R['ev'][ev]['pairs'][name][v][m]

def all3(ds, base, fn, seeds=SEEDS):
    out = []
    for s in seeds:
        R = load(ds, base, s)
        if R is None:
            return None
        out.append(bool(fn(R)))
    return out

def judge():
    J = {}
    nb = [('CAPTURE-24', 'v3'), ('CAPTURE-24', 'central')]
    t1 = {}
    for ds, b in nb:
        for ev, en in C24_EV:
            t1[f'{BASE_NAME[b]} {en}'] = all3(ds, b, lambda R: pair(R, ev, 'Gh-P')['ci'][0] > 0)
    t1['ExtraSensory S chronological split'] = all3('ExtraSensory', 'S', lambda R: pair(R, 'orig', 'Gh-P')['ci'][0] > 0)
    J['T1'] = t1
    t2 = {}
    for ds, b in nb:
        t2[f'{BASE_NAME[b]} within-block lower CI > 0'] = all3(ds, b, lambda R: pair(R, 'orig', 'Pf-Gh')['ci'][0] > 0)
        t2[f'{BASE_NAME[b]} enrollment-before-test point estimate <= 0'] = all3(ds, b, lambda R: pair(R, 'cut', 'Pf-Gh')['v'] <= 0)
    J['T2'] = t2
    t3, t4 = ({}, {})
    for ds, b, evs in (('CAPTURE-24', 'v3', C24_EV), ('CAPTURE-24', 'central', C24_EV), ('ExtraSensory', 'S', ES_EV)):
        for ev, en in evs:
            t3[f'{ds} {BASE_NAME[b]} {en}'] = all3(ds, b, lambda R: abs(pair(R, ev, 'Ps-Pf')['v']) <= 1.0)
            t4[f'{ds} {BASE_NAME[b]} {en}'] = all3(ds, b, lambda R: pair(R, ev, 'Pa-Ps')['v'] <= -1.0)
    J['T3'], J['T4'] = (t3, t4)
    t5 = {}
    for ds, b, ev, en in (('CAPTURE-24', 'v3', 'orig', 'Within-block'), ('CAPTURE-24', 'central', 'orig', 'Within-block'), ('ExtraSensory', 'S', 'orig', 'Chronological split')):
        for m, mn in (('acc', 'Accuracy'), ('bacc', 'Balanced accuracy')):
            t5[f'{ds} {BASE_NAME[b]} {en} {mn}'] = all3(ds, b, lambda R: pair(R, ev, 'Gh-S', 'fwd', m)['v'] >= 1.0 and pair(R, ev, 'Gh-S', 'fwd', m)['ci'][0] > 0)
    J['T5'] = t5
    J['Passed'] = {k: all((all(x) if x else False for x in J[k].values())) for k in ('T1', 'T2', 'T3', 'T4', 'T5')}
    ps = []
    for ds, b, evs in (('CAPTURE-24', 'v3', C24_EV), ('CAPTURE-24', 'central', C24_EV), ('ExtraSensory', 'S', ES_EV)):
        for s in SEEDS:
            R = load(ds, b, s)
            if R is None:
                continue
            for ev, en in evs:
                for nm in ('Pf-P', 'Gh-P', 'Ps-Pf'):
                    ps.append((pair(R, ev, nm)['p'], f'{ds} {BASE_NAME[b]} Seed {s} {en} {nm}'))
    ps.sort()
    m = len(ps)
    holm, ok = ([], True)
    for i, (p, nm) in enumerate(ps):
        adj = p * (m - i)
        ok = ok and adj < 0.05
        holm.append(dict(name=nm, p=p, holm=min(adj, 1.0), sig=bool(ok)))
    J['holm'] = dict(n=m, sig=sum((h['sig'] for h in holm)), not_sig=[h['name'] for h in holm if not h['sig']])
    return J

def f3(ds, b, ev, cell, v='none', m='acc', seeds=SEEDS, fmt='{:.1f}'):
    out = []
    for s in seeds:
        R = load(ds, b, s)
        if R is None or ev not in R['ev'] or cell not in R['ev'][ev]['cells']:
            out.append('—')
        else:
            x = R['ev'][ev]['cells'][cell][v][m]
            out.append(fmt.format(100 * x if m in ('worse', 'worse5') else x))
    return '/'.join(out)

def d3(ds, b, ev, name, v='none', m='acc', seeds=SEEDS):
    out = []
    for s in seeds:
        R = load(ds, b, s)
        if R is None or ev not in R['ev'] or name not in R['ev'][ev]['pairs']:
            out.append('—')
        else:
            x = R['ev'][ev]['pairs'][name]
            x = x[m] if v is None else x[v][m]
            out.append(f"{x['v']:+.1f}[{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]")
    return '/'.join(out)

def table(L, ds, bases, evs, seeds=SEEDS):
    for b, en_b in bases:
        if load(ds, b, seeds[0]) is None:
            continue
        cells = load(ds, b, seeds[0])['cells']
        L += [f'### {ds} {en_b}', '', 'Three values correspond to seeds 0/1/2. Participants: ' + '; '.join((f"{en} {load(ds, b, seeds[0])['ev'][ev]['n']}" for ev, en in evs if ev in load(ds, b, seeds[0])['ev'])), '']
        for v, vn in (('none', 'Unsmoothed'), ('fwd', 'Forward smoothing'), ('fb', 'Bidirectional smoothing (upper bound)')):
            L += [f'**{vn} (Accuracy)**', '', '| Event | ' + ' | '.join((NAMES[c] for c in cells)) + ' |', '|---|' + '---|' * len(cells)]
            for ev, en in evs:
                L.append(f'| {en} | ' + ' | '.join((f3(ds, b, ev, c, v, seeds=seeds) for c in cells)) + ' |')
            L.append('')
        L += ['**Unsmoothed, Additional Metrics**', '', '| Event | Metric | ' + ' | '.join((NAMES[c] for c in cells)) + ' |', '|---|---|' + '---|' * len(cells)]
        for ev, en in evs:
            for m, mn, fm in (('bacc', 'Balanced accuracy', '{:.1f}'), ('f1', 'Macro F1', '{:.1f}'), ('kappa', 'κ', '{:.3f}'), ('worse', 'Worse than S %', '{:.0f}')):
                L.append(f'| {en} | {mn} | ' + ' | '.join((f3(ds, b, ev, c, 'none', m, seeds, fm) for c in cells)) + ' |')
        L.append('')
        L += ['**Paired Differences (2000 Bootstrap Resamples)**', '', '| Event | Comparison | Smoothing | Accuracy | Balanced Accuracy |', '|---|---|---|---|---|']
        names = [('Pf-P', 'P_fac−P'), ('Gh-P', 'G_pop,h−P'), ('Pf-Gh', 'P_fac−G_pop,h'), ('Gh-S', 'G_pop,h−S'), ('P-S', 'P−S'), ('Pf-S', 'P_fac−S'), ('Ps-Pf', 'P_swap−P_fac'), ('Pa-Ps', 'P+a_t−P_swap'), ('Ps-P', 'P_swap−P'), ('Sh-P', 'S+h−P'), ('Sah-P', 'S + personal prior + hourly bias−P'), ('G-S', 'G−S')]
        for ev, en in evs:
            for nm, zh in names:
                if nm.split('-')[0] not in cells or nm.split('-')[1] not in cells:
                    continue
                for v, vn in (('none', 'Unsmoothed'), ('fwd', 'Forward')):
                    L.append(f"| {en} | {zh} | {vn} | {d3(ds, b, ev, nm, v, 'acc', seeds)} | {d3(ds, b, ev, nm, v, 'bacc', seeds)} |")
            if 'Gh' in cells:
                L.append(f"| {en} | G_pop,h unsmoothed - S forward | - | {d3(ds, b, ev, 'Gh_unsmoothed-S_fwd', None, 'acc', seeds)} | {d3(ds, b, ev, 'Gh_unsmoothed-S_fwd', None, 'bacc', seeds)} |")
                L.append(f"| {en} | P_fac unsmoothed - S forward | - | {d3(ds, b, ev, 'Pf_unsmoothed-S_fwd', None, 'acc', seeds)} | {d3(ds, b, ev, 'Pf_unsmoothed-S_fwd', None, 'bacc', seeds)} |")
        L.append('')
        cc = [load(ds, b, s) for s in seeds]
        L += ['Selected configuration (epochs, lr): ' + '; '.join((f"Seed {s}: { {k: tuple(v) for k, v in r['cfg'].items()}}, time-shifted { {k: tuple(v) for k, v in r['cfg_cut'].items()}}, α {r['alpha']}/{r['alpha_cut']}" for s, r in zip(seeds, cc) if r)), '']

def main():
    J = judge()
    C.write_json(C.RES / 'a1_judge.json', J)
    yn = lambda b: 'Passed' if b else '**Failed**'
    L = ['# Unified Candidate Comparison (A1)', '', f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}; criteria pass when all three seeds satisfy the threshold.", '', '## Verdicts', '']
    for k, zh in (('T1', 'Hourly prior table outperforms standard personalization'), ('T2', 'Local conditional adjustment adds value only when adaptation covers deployment hours'), ('T3', 'Prior substitution matches factorized head P_fac'), ('T4', 'Direct logit addition degrades performance'), ('T5', 'Temporal smoothing does not subsume hourly prior table')):
        L.append(f"- **{k} {zh}: {yn(J['Passed'][k])}**")
        for n, v in J[k].items():
            L.append(f"  - {n}: {('/'.join(('Passed' if x else 'Failed' for x in v)) if v else 'missing results')}")
    L += ['', f"Holm correction (primary comparisons: {J['holm']['n']}): significant after correction: {J['holm']['sig']}; not significant: {'; '.join(J['holm']['not_sig']) or 'none'}", '', '## Main Tables', '']
    table(L, 'CAPTURE-24', [(b, BASE_NAME[b]) for b in ('v3', 'central', 'y', 'ffy', 'ra_v3', 'Sa')], C24_EV)
    table(L, 'ExtraSensory', [(b, BASE_NAME[b]) for b in ('S', 'Sa', 'Sc')], ES_EV)
    table(L, 'PAAWS', [('central', 'central')], PA_EV)
    table(L, 'PAAWS', [('federated', 'Federated (Seed 0, descriptive)')], PA_EV, seeds=[0])
    for d in C.SCRIPTED:
        table(L, d, [('S', 'S (federated)'), ('Sa', 'S_a (FedAvg only)')], [('orig', 'Standard'), ('rot60', 'Rotated 60 deg')])
        rr = []
        K = None
        for s in SEEDS:
            R = load(d, 'S', s)
            if R is None:
                continue
            K = len(R['T_diag'])
            o, t = (R['ev']['orig']['cells']['S']['none']['acc'], R['ev']['rot60']['cells']['S']['none']['acc'])
            rr.append((t - 100 / K) / max(o - 100 / K, 1e-09))
        if rr:
            L += [f'{d} retention ratio r after 60 deg rotation = ' + '/'.join((f'{x:.2f}' for x in rr)) + ' (r >= 0.5 required for rotation invariance; 0.4 and 0.6 also checked)', '']
    (C.RES.parent / 'results-A1.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
