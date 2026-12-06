from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
HERE = _REPO / 'src/iotj/decision'
EXP = _REPO / 'src/iotj'
LB = _REPO / 'src/iotj/candidates'
sys.path.insert(0, str(LB))
import numpy as np
import fin_core as C
SENS = _REPO / 'src/iotj/sensing'
ESSP = _REPO / 'src/iotj/extrasensory'
PFL = _REPO / 'src/iotj/paaws'
PLAIN = ['S', 'G', 'Sh', 'Sah', 'P']
CLOCK = ['S', 'G', 'Gh', 'Sh', 'Sah', 'Pf', 'P', 'Pa', 'Ps']
CAND = ['S', 'G', 'Sh', 'P']
IX = {c: i for i, c in enumerate(PLAIN)}
CHECKS_ONLY = '--checks-only' in sys.argv
R_THR, CHG_THR, HARM_THR = (0.5, 0.05, 2.0)
BOUND = ['x15', 'x30', 'x45', 'x60', 'x90', 'rs10', 'q8', 'off10', 'n003']
SEED0 = 20261107
DS = {'C24': dict(name='CAPTURE-24', units=[('v3', s) for s in (0, 1, 2)] + [('ffy', s) for s in (0, 1, 2)], mirror='my'), 'PA': dict(name='PAAWS free-living', units=[('fl', s) for s in (0, 1, 2)] + [('ffl', s) for s in (0, 1, 2)], mirror='mx')}
TARGETS = ['RightWrist', 'RightWaist', 'RightThigh', 'RightAnkle']
TNAME = {'RightWrist': 'Right wrist (real wrist transfer)', 'RightWaist': 'Right hip (real placement transfer)', 'RightThigh': 'Right thigh (real placement transfer)', 'RightAnkle': 'Right ankle (real placement transfer)'}
COND_NAME = {'N0': 'N0 No shift', 'H1': 'H1 Prior shift only (population prior)', 'H2': 'H2 Prior shift only (most distant participant)', 'A1': 'A1 Conditional shift only (simulated wrist reflection)', 'R1c': 'R1 Video-annotated sleep', 'R1': 'R1 Video-annotated sleep', 'R2_RightWaist': 'R2 Unobservable video', 'R2_RightAnkle': 'R2 Unobservable video', 'R2_RightThigh': 'R2 Unobservable video', 'R3c': 'R3 Obstructed camera or movement', 'R3': 'R3 Obstructed camera or movement'}
RULE = {'N0': 'P', 'H1': 'Sh', 'H2': 'Sh', 'A1': 'G', 'R1c': 'P', 'R1': 'G', 'R2_RightWaist': 'G', 'R2_RightAnkle': 'G', 'R2_RightThigh': 'G', 'R3c': 'P', 'R3': 'Sh'}
COND_IDX = {k: i for i, k in enumerate(COND_NAME)}

def unit_path(ds, base, s):
    if ds == 'C24':
        return _REPO / 'results/sensing/results/units' / f'CAPTURE-24__{base}__{s}.npz'
    return _REPO / 'results/paaws/results/units' / f'PAAWSFL__{base}__{s}.npz'

def acc5(m, j, met=0):
    return m[:, j, :, 0, met].astype(float)

def acc5_clock(M, met=0):
    return M[:, [CLOCK.index(c) for c in PLAIN], 0, met].astype(float)

def recall(cf):
    cf = cf.astype(float)
    cnt = cf[:, 0].sum(2)
    with np.errstate(invalid='ignore', divide='ignore'):
        rec = np.stack([np.diagonal(cf[:, c], axis1=1, axis2=2) / cnt for c in range(cf.shape[1])], 1)
    return (rec, cnt)

def reweight(cf, w):
    rec, cnt = recall(cf)
    w = np.where(cnt > 0, np.asarray(w, float), 0.0)
    s = w.sum(1, keepdims=True)
    w = w / np.where(s > 0, s, 1.0)
    return 100 * np.nansum(rec * w[:, None, :], 2)

def own_props(cf):
    _, cnt = recall(cf)
    return cnt / cnt.sum(1, keepdims=True)

def far_props(cf):
    own = own_props(cf)
    tvm = 0.5 * np.abs(own[:, None, :] - own[None, :, :]).sum(2)
    np.fill_diagonal(tvm, -1)
    return own[tvm.argmax(1)]

def gate_transform(U, j):
    mv = U['maj_vis'].mean()
    r = (U['accS_vis'][:, j].mean() - mv) / (U['accS_vis'][:, 0].mean() - mv)
    return (float(r), float(U['chg_vis'][:, j].mean()))

def gate_real(U, pi):
    mvr = np.nanmean(U['maj_vis_r'][:, pi])
    r = (np.nanmean(U['accS_vis_r'][:, pi, 1]) - mvr) / (np.nanmean(U['accS_vis_r'][:, pi, 0]) - mvr)
    return (float(r), float(np.nanmean(U['chg_vis_r'][:, pi])))

def evaluate(A, rule, seed):
    ok = np.all(np.isfinite(A[:, [IX[c] for c in CAND]]), 1)
    A = A[ok]
    n = int(len(A))
    out = dict(n=n, rule=rule)
    if n < 3:
        out['note'] = 'Fewer than 3 participants'
        return out
    boot = C.make_boot(n, seed)
    r = A[:, IX[rule]]
    out['mean'] = {c: float(np.mean(A[:, IX[c]])) for c in PLAIN}
    out['best'] = max(CAND, key=lambda c: out['mean'][c])
    out['cmp'] = {}
    for c in CAND:
        if c == rule:
            continue
        d = C.vci(r - A[:, IX[c]], boot)
        d['kind'] = 'better' if d['ci'][0] > 0 else 'worse' if d['ci'][1] < 0 else 'inconclusive'
        out['cmp'][c] = d
    p = A[:, IX['P']]
    out['harm'] = float(np.mean(r < p))
    out['harm2'] = float(np.mean(r <= p - HARM_THR))
    out['dq'] = [float(x) for x in np.percentile(r - p, [10, 50, 90])]
    out['oracle_gap'] = float(np.mean(A[:, [IX[c] for c in CAND]].max(1) - r))
    out['harm_G'] = float(np.mean(A[:, IX['G']] < p))
    return out

def overall(scen, seed):
    ok = np.ones(len(scen[0][0]), bool)
    for A, _ in scen:
        ok &= np.all(np.isfinite(A[:, [IX[c] for c in CAND]]), 1)
    n = int(ok.sum())
    rule_score = np.mean([A[ok, IX[r]] for A, r in scen], 0)
    out = dict(n=n, k=len(scen), rules=[r for _, r in scen], mean_rule=float(rule_score.mean()), cmp={})
    boot = C.make_boot(n, seed)
    for c in CAND:
        fx = np.mean([A[ok, IX[c]] for A, _ in scen], 0)
        d = C.vci(rule_score - fx, boot)
        d['kind'] = 'better' if d['ci'][0] > 0 else 'worse' if d['ci'][1] < 0 else 'inconclusive'
        d['mean_fixed'] = float(fx.mean())
        out['cmp'][c] = d
    p = np.mean([A[ok, IX['P']] for A, _ in scen], 0)
    out['harm'] = float(np.mean(rule_score < p))
    out['harm2'] = float(np.mean(rule_score <= p - HARM_THR))
    return out

def run_unit(a):
    ds, ui, base, s, checks_only = a
    key = f'{ds}__{base}__{s}'
    U = dict(np.load(unit_path(ds, base, s)))
    names = list(U['names'])
    jI = names.index('identity')
    res = dict(key=key, ds=ds, base=base, seed=s, users=[str(x) for x in U['users']], checks={}, cond={}, gates={}, bound={})
    A0 = acc5(U['m'], jI)
    cf0 = U['cf'][:, jI]
    res['checks']['K4'] = float(np.nanmax(np.abs(reweight(cf0, own_props(cf0)) - A0)))
    jm = names.index(DS[ds]['mirror'])
    res['gates']['mirror'] = gate_transform(U, jm)
    for b in BOUND:
        res['gates'][b] = gate_transform(U, names.index(b))
    if ds == 'PA':
        for pi, p in enumerate(TARGETS):
            res['gates'][p] = gate_real(U, pi)
    if ds == 'C24':
        a1 = np.load(_REPO / 'results/candidates/results/a1' / f'CAPTURE-24__{base}__{s}.npz')
        assert [str(x) for x in a1['users']] == res['users'], f'{key} participant order differs from A1'
        B = acc5_clock(a1['orig__m'])
        both = np.isfinite(A0) & np.isfinite(B)
        res['checks']['K1'] = float(np.abs(A0[both] - B[both]).max()) if np.array_equal(np.isfinite(A0), np.isfinite(B)) else float('inf')
        if base == 'ffy':
            z = np.load(_REPO / 'results/extrasensory/results/a1_c24_unseen_replay' / f'CAPTURE-24__ffy__{s}.npz')
            assert [str(x) for x in z['users']] == res['users'], f'{key} participant order differs from time-shifted array'
            X, Y = (z['cut__m'], a1['cut__m'])
            same_nan = np.array_equal(np.isfinite(X), np.isfinite(Y))
            bb = np.isfinite(X) & np.isfinite(Y)
            res['checks']['K2'] = float(np.abs(X[bb] - Y[bb]).max()) if same_nan else float('inf')
    else:
        res['checks']['PS_fl'] = float(np.nanmean(A0[:, IX['P']] - A0[:, IX['S']]))
        Ac, Ax = (U['mr'][:, 0, 0, :, 0, 0].astype(float), U['mr'][:, 0, 1, :, 0, 0].astype(float))
        res['checks']['wrist_hab0'] = float(np.nanmean(Ac[:, IX['G']] - Ac[:, IX['S']]))
        res['checks']['wrist_dsty'] = float(np.nanmean(Ax[:, IX['P']] - Ax[:, IX['G']] - (Ac[:, IX['P']] - Ac[:, IX['G']])))
    if ds == 'C24' and base == 'ffy':
        z = np.load(_REPO / 'results/extrasensory/results/a1_c24_unseen_replay' / f'CAPTURE-24__ffy__{s}.npz')
        a, b = (z['same_late__m'][:, 0, 0, 0], z['cut__m'][:, 0, 0, 0])
        res['checks']['K6'] = float(np.nanmax(np.abs(a - b))) if np.array_equal(np.isfinite(a), np.isfinite(b)) else float('inf')
    Aw = reweight(cf0, U['pop'])
    res['checks']['H1_dhab'] = float(np.mean(Aw[:, IX['G']] - Aw[:, IX['S']] - (A0[:, IX['G']] - A0[:, IX['S']])))
    wf = far_props(cf0)
    _, cnt0 = recall(cf0)
    res['far_kept'] = [float(x) for x in (lambda k: (k.min(), k.mean()))(np.where(cnt0 > 0, wf, 0).sum(1))]
    if checks_only:
        return res
    seed = lambda k: SEED0 + 1000 * (0 if ds == 'C24' else 1) + 100 * ui + COND_IDX[k]
    scen = {}
    res['cond']['N0'] = evaluate(A0, RULE['N0'], seed('N0'))
    res['cond']['H1'] = evaluate(reweight(cf0, U['pop']), RULE['H1'], seed('H1'))
    res['cond']['H2'] = evaluate(reweight(cf0, far_props(cf0)), RULE['H2'], seed('H2'))
    Am = acc5(U['m'], jm)
    res['cond']['A1'] = evaluate(Am, RULE['A1'], seed('A1'))
    if ds == 'PA':
        for pi, p in enumerate(TARGETS):
            Ac, Ax = (U['mr'][:, pi, 0, :, 0, 0].astype(float), U['mr'][:, pi, 1, :, 0, 0].astype(float))
            if p == 'RightWrist':
                res['cond']['R1c'] = evaluate(Ac, RULE['R1c'], seed('R1c'))
                res['cond']['R1'] = evaluate(Ax, RULE['R1'], seed('R1'))
                scen['R1'] = Ax
            else:
                res['cond'][f'R2_{p}'] = evaluate(Ax, RULE[f'R2_{p}'], seed(f'R2_{p}'))
        res['overall'] = overall([(A0, 'P'), (scen['R1'], 'G')], SEED0 + 1000 + 100 * ui + 90)
    elif base == 'ffy':
        z = np.load(_REPO / 'results/extrasensory/results/a1_c24_unseen_replay' / f'CAPTURE-24__ffy__{s}.npz')
        Asl, Acut = (acc5_clock(z['same_late__m']), acc5_clock(z['cut__m']))
        res['cond']['R3c'] = evaluate(Asl, RULE['R3c'], seed('R3c'))
        res['cond']['R3'] = evaluate(Acut, RULE['R3'], seed('R3'))
        res['overall'] = overall([(A0, 'P'), (Acut, 'Sh'), (Am, 'G')], SEED0 + 100 * ui + 90)
    res['bal'] = {'N0': evaluate(acc5(U['m'], jI, 1), 'P', seed('N0') + 50), 'A1': evaluate(acc5(U['m'], jm, 1), 'G', seed('A1') + 50)}
    if ds == 'PA':
        res['bal']['R1'] = evaluate(U['mr'][:, 0, 1, :, 0, 1].astype(float), 'G', seed('R1') + 50)
    elif base == 'ffy':
        res['bal']['R3'] = evaluate(acc5_clock(z['cut__m'], 1), 'Sh', seed('R3') + 50)
    for b in BOUND:
        res['bound'][b] = evaluate(acc5(U['m'], names.index(b)), 'G', SEED0 + 5000 + 1000 * (0 if ds == 'C24' else 1) + 100 * ui + BOUND.index(b))
    return res

def rng(vals, p=1, sign=False):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return '—'
    f = f'{{:+.{p}f}}' if sign else f'{{:.{p}f}}'
    lo, hi = (min(vals), max(vals))
    return f.format(lo) if abs(hi - lo) < 10 ** (-p) / 2 else f.format(lo) + '—' + f.format(hi)

def fmt_ci(d):
    return f"{d['v']:+.1f}[{d['ci'][0]:.1f}, {d['ci'][1]:.1f}]"

def kinds(R, k, c):
    return [r['cond'][k]['cmp'][c]['kind'] for r in R if k in r['cond'] and 'cmp' in r['cond'][k] and (c in r['cond'][k]['cmp'])]

def all_better(R, k, cs):
    ks = [kinds(R, k, c) for c in cs]
    return all((len(x) == len([r for r in R if k in r['cond']]) and len(x) > 0 and all((v == 'better' for v in x)) for x in ks))

def fail_text(R, k, cs):
    bad = []
    for r in R:
        cc = r['cond'].get(k, {}).get('cmp', {})
        for c in cs:
            if c in cc and cc[c]['kind'] != 'better':
                bad.append(f"{r['base']}Seed {r['seed']} vs {c} {cc[c]['kind']} ({fmt_ci(cc[c])})")
        if k in r['cond'] and 'cmp' not in r['cond'][k]:
            bad.append(f"{r['base']}Seed {r['seed']} {r['cond'][k].get('note', 'missing data')}")
    return '; '.join(bad)

def main():
    out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else _REPO / 'results/decision/results'
    nw = next((int(x) for x in sys.argv[1:] if x.isdigit()), 12)
    t0 = time.time()
    jobs = [(ds, ui, b, s, CHECKS_ONLY) for ds in DS for ui, (b, s) in enumerate(DS[ds]['units'])]
    with Pool(min(nw, len(jobs))) as pool:
        RES = pool.map(run_unit, jobs, chunksize=1)
    R = {ds: [r for r in RES if r['ds'] == ds] for ds in DS}
    chk = {}
    chk['K1'] = max((r['checks']['K1'] for r in R['C24']))
    chk['K2'] = max((r['checks']['K2'] for r in R['C24'] if 'K2' in r['checks']))
    jp = C.read_json(_REPO / 'results/paaws/results/judge.json', {})
    chk['K3'] = max((abs(r['checks']['PS_fl'] - jp['G1']['units'][f"PAAWSFL__{r['base']}__{r['seed']}"]['v']) for r in R['PA'] if r['base'] == 'fl'))
    chk['K4'] = max((r['checks']['K4'] for r in RES))
    js = C.read_json(_REPO / 'results/sensing/results/judge.json', {})
    k5 = []
    for r in R['C24']:
        g = js['gates'][f"CAPTURE-24__{r['base']}__{r['seed']}"]
        k5 += [abs(r['gates']['mirror'][0] - g['r']['my']), abs(r['gates']['mirror'][1] - g['chg']['my'])]
        k5 += [abs(r['gates'][b][0] - g['r'][b]) for b in BOUND]
    for r in R['PA']:
        g = jp['gates'][f"PAAWSFL__{r['base']}__{r['seed']}"]
        k5 += [abs(r['gates']['mirror'][0] - g['r']['mx']), abs(r['gates']['mirror'][1] - g['chg']['mx'])]
        k5 += [abs(r['gates'][p][0] - g['r_real'][p]) for p in TARGETS] + [abs(r['gates'][p][1] - g['chg_real'][p]) for p in TARGETS]
        k5 += [abs(r['gates'][b][0] - g['r'][b]) for b in BOUND]
    chk['K5'] = float(max(k5))
    chk['K6'] = max((r['checks']['K6'] for r in R['C24'] if 'K6' in r['checks']))
    k7 = []
    for r in R['PA']:
        x = jp['real']['RightWrist']['units'][f"PAAWSFL__{r['base']}__{r['seed']}"]['A']
        k7 += [abs(r['checks']['wrist_hab0'] - x['hab0']), abs(r['checks']['wrist_dsty'] - x['dsty']['v'])]
    chk['K7'] = float(max(k7))
    k8 = []
    for r in RES:
        jj = js if r['ds'] == 'C24' else jp
        kk = f"CAPTURE-24__{r['base']}__{r['seed']}" if r['ds'] == 'C24' else f"PAAWSFL__{r['base']}__{r['seed']}"
        k8.append(abs(r['checks']['H1_dhab'] - jj['control']['units'][kk]['A']['pop']['dhab']['v']))
    chk['K8'] = float(max(k8))
    ok = {k: bool(v <= 1e-09) for k, v in chk.items()}
    main_ok = all(ok.values())
    print('Verification: ', {k: f'{v:.1e}' for k, v in chk.items()}, 'all passed' if main_ok else 'failures detected', flush=True)
    if CHECKS_ONLY:
        C.write_json(out / 'checks_only.json', dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), checks=chk, ok=ok))
        return 0 if main_ok else 1
    usable = {}
    for ds in DS:
        usable[ds, 'A1'] = all((r['gates']['mirror'][0] >= R_THR for r in R[ds])) and np.mean([r['gates']['mirror'][1] for r in R[ds]]) >= CHG_THR
        for b in BOUND:
            usable[ds, b] = all((r['gates'][b][0] >= R_THR for r in R[ds])) and np.mean([r['gates'][b][1] for r in R[ds]]) >= CHG_THR
    for p in TARGETS:
        usable['PA', p] = all((r['gates'][p][0] >= R_THR for r in R['PA'])) and np.mean([r['gates'][p][1] for r in R['PA']]) >= CHG_THR
    J = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), checks=chk, checks_ok=ok, main_ok=main_ok, usable={f'{a}|{b}': bool(v) for (a, b), v in usable.items()}, units={r['key']: r for r in RES}, verdict={})
    V = J['verdict']
    for ds in DS:
        Rd = R[ds]
        nm = DS[ds]['name']
        d1 = all_better(Rd, 'H1', ['P', 'G', 'S']) and all_better(Rd, 'H2', ['P', 'G', 'S'])
        V[f'D1|{ds}'] = dict(ok=d1, text='Passed' if d1 else 'Failed: ' + '; '.join((x for x in [fail_text(Rd, 'H1', ['P', 'G', 'S']), fail_text(Rd, 'H2', ['P', 'G', 'S'])] if x)))
        if usable[ds, 'A1']:
            d2 = all_better(Rd, 'A1', ['P', 'Sh'])
            V[f'D2|{ds}'] = dict(ok=d2, text='Passed' if d2 else 'Failed: ' + fail_text(Rd, 'A1', ['P', 'Sh']))
        else:
            V[f'D2|{ds}'] = dict(ok=None, text='not_evaluated: simulated wrist reflection below applicability threshold')
        d3 = all_better(Rd, 'N0', ['G', 'Sh', 'S'])
        V[f'D3|{ds}'] = dict(ok=d3, text='Passed' if d3 else 'Failed: ' + fail_text(Rd, 'N0', ['G', 'Sh', 'S']))
        if usable[ds, 'A1']:
            g = all_better(Rd, 'A1', ['S'])
            V[f'D2s|{ds}'] = dict(ok=g, text='better (all units)' if g else 'not better in all units: ' + fail_text(Rd, 'A1', ['S']))
        beaten = {}
        for X in CAND:
            hits = [k for k in ('N0', 'A1') if (k != 'A1' or usable[ds, 'A1']) and RULE[k] != X and all_better(Rd, k, [X])]
            beaten[X] = hits
        d4 = all((beaten[X] for X in CAND))
        V[f'D4|{ds}'] = dict(ok=d4, beaten=beaten, text=('Passed: ' if d4 else 'Failed: ') + '; '.join((f"{X} beaten in {(', '.join(h) if h else 'none')}" for X, h in beaten.items())))
        if ds == 'PA':
            gate6 = usable['PA', 'RightWrist']
            if gate6:
                d5 = all_better(Rd, 'R1', ['P'])
                V['D5|PA'] = dict(ok=d5, text='Passed' if d5 else 'Failed: ' + fail_text(Rd, 'R1', ['P']))
                g = all_better(Rd, 'R1', ['S'])
                V['D5s|PA'] = dict(ok=g, text='better (all units)' if g else 'not better in all units: ' + fail_text(Rd, 'R1', ['S']))
            else:
                V['D5|PA'] = dict(ok=None, text='not_evaluated: real right wrist below applicability threshold')
        else:
            gate6 = usable['C24', 'A1']
            Rf = [r for r in Rd if r['base'] == 'ffy']
            d5 = all_better(Rf, 'R3', ['P'])
            V['D5|C24'] = dict(ok=d5, text='Passed' if d5 else 'Failed: ' + fail_text(Rf, 'R3', ['P']))
            g = all_better(Rf, 'R3', ['S'])
            V['D5s|C24'] = dict(ok=g, text='better (all units)' if g else 'not better in all units: ' + fail_text(Rf, 'R3', ['S']))
        Ro = [r for r in Rd if 'overall' in r]
        if gate6 and Ro:
            d6 = all((all((r['overall']['cmp'][c]['kind'] == 'better' for c in CAND)) for r in Ro))
            bad6 = [f"{r['base']}Seed {r['seed']} vs {c} {r['overall']['cmp'][c]['kind']} ({fmt_ci(r['overall']['cmp'][c])})" for r in Ro for c in CAND if r['overall']['cmp'][c]['kind'] != 'better']
            V[f'D6|{ds}'] = dict(ok=d6, text='(pooled) all better' if d6 else '(pooled) not all better: ' + '; '.join(bad6))
        else:
            V[f'D6|{ds}'] = dict(ok=None, text='not_evaluated: shift in combination below applicability threshold')
    if not main_ok:
        for k in list(V):
            V[k] = dict(ok=None, text='verification failed, not_evaluated')
    L = ['# Deployment Candidate Selection (RQ3): Component Selection Under Known Shifts', '', f"Generated: {J['time']}. Read-only evaluation over archived per-participant arrays without retraining.", 'Primary metric: unsmoothed accuracy (percentage points). CI: paired participant bootstrap (2000 resamples, 95% CI). better/worse/inconclusive = 95% CI of (rule choice - alternative) above 0 / below 0 / spanning 0.', 'Candidates: S = global model; G = S + personal activity prior; Sh = S + h (conditional correction only); P = full personalized model. Sah is reference only. Rule: select P under no shift, G under wrist/placement transfer, Sh under within-day time shift.', '', '## Consistency Checks', '', '| Check | Max diff | Result |', '|---|---|---|']
    kn = {'K1': 'K1 Unshifted cells match A1', 'K2': 'K2 Time-shifted arrays match A1', 'K3': 'K3 PAAWS G1 reproduction', 'K4': 'K4 Personal-prior reweighting matches archived accuracy', 'K5': 'K5 Applicability threshold matches archived runs', 'K6': 'K6 Time-shifted S column invariant across adaptation settings', 'K7': 'K7 PAAWS real right wrist matches archived decomposition', 'K8': 'K8 H1 prior component change matches population prior control'}
    L += [f"| {kn[k]} | {chk[k]:.1e} | {('Passed' if ok[k] else 'Failed')} |" for k in chk]
    L += ['', f"**{('All checks passed' if main_ok else 'Check failed: all criteria marked not_evaluated')}**", '', '## Verdicts (Failed First)', '', '| Criterion | Dataset | Verdict |', '|---|---|---|']
    dname = {'D1': 'D1 Under prior-only shift Sh is best (arithmetic consistency check)', 'D2': 'D2 Under simulated wrist reflection G outperforms P and Sh', 'D2s': 'D2s Under simulated wrist reflection G vs global model S', 'D3': 'D3 Under no shift P is best (by accuracy)', 'D4': 'D4 No single static choice is best across both N0 and A1', 'D5': 'D5 Real deployment events (vs P; PAAWS wrist transfer / CAPTURE-24 time shift)', 'D5s': 'D5s Selected component vs global model S on real events', 'D6': 'D6 Overall summary (equal weight across conditions)'}
    order = sorted(V.items(), key=lambda kv: (0 if kv[1]['ok'] is False else 2 if kv[1]['ok'] is None else 1, kv[0]))
    for k, v in order:
        d, ds = k.split('|')
        L.append(f"| {dname[d]} | {DS[ds]['name']} | {v['text']} |")

    def cond_table(ds, keys, title):
        Rd = R[ds]
        L.extend(['', f'### {title}', '', '| Condition | Units | Participants | S | G | Sh | Sah (ref) | P | Rule choice | Best mean | Rule - P | Rule - others | Worse than P | Worse by >2 pp | Per-user (Rule - P) 10%/50%/90% | Gap to oracle |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|'])
        for k in keys:
            rr = [r['cond'][k] for r in Rd if k in r['cond'] and 'mean' in r['cond'][k]]
            if not rr:
                continue
            rule = RULE[k]
            others = [c for c in CAND if c not in (rule, 'P')]

            def cmpcell(c):
                if c == rule:
                    return '—'
                vals = [x['cmp'][c]['v'] for x in rr]
                nb = sum((x['cmp'][c]['kind'] == 'better' for x in rr))
                return f'{rng(vals, 1, True)} (better {nb}/{len(rr)})'
            best = ', '.join(sorted({x['best'] for x in rr}, key=CAND.index))
            L.append(f"| {COND_NAME[k]} | {len(rr)} | {rng([x['n'] for x in rr], 0)} | " + ' | '.join((rng([x['mean'][c] for x in rr]) for c in PLAIN)) + f" | {rule} | {best} | {cmpcell('P')} | " + '; '.join((f'vs {c} ' + cmpcell(c) for c in others)) + f" | {rng([100 * x['harm'] for x in rr], 0)}% | {rng([100 * x['harm2'] for x in rr], 0)}% | " + ('—' if rule == 'P' else '/'.join((rng([x['dq'][i] for x in rr], 1, True) for i in range(3)))) + f" | {rng([x['oracle_gap'] for x in rr])} |")
    L += ['', '## Layer 1: Controlled Single-Mechanism Interventions']
    for ds in DS:
        cond_table(ds, ['N0', 'H1', 'H2', 'A1'], f"{DS[ds]['name']} (A1 uses {('Reflection y' if ds == 'C24' else 'Reflection x')}; applicability threshold {('Passed' if usable[ds, 'A1'] else 'Failed')})")
    L += ['', '## Layer 2: Device-Observable Real Events']
    cond_table('PA', ['R1c', 'R1', 'R2_RightWaist', 'R2_RightAnkle', 'R2_RightThigh'], 'PAAWS free-living (simultaneous recording at secondary placement; valid windows only)')
    L.append('- Real placement applicability threshold: ' + '; '.join((f"{TNAME[p]} r {rng([r['gates'][p][0] for r in R['PA']], 2)}, {('Passed' if usable['PA', p] else 'Failed (not_evaluated, values reported for reference)')}" for p in TARGETS)))
    cond_table('C24', ['R3c', 'R3'], 'CAPTURE-24 unseen users (ffy) within-day time shift (matched post-cutoff windows)')
    L += ['', '- Note: per-participant loss proportions reflect finite correlated scoring windows; a 2 percentage point difference corresponds to roughly 29 minutes per 24-hour day.', '- H2 remaining target weight fraction after zeroing unseen personal classes (min / mean): ' + '; '.join((f"{DS[ds]['name']} " + rng([r['far_kept'][0] for r in R[ds]], 2) + '/' + rng([r['far_kept'][1] for r in R[ds]], 2) for ds in DS))]
    L += ['', '## Balanced Accuracy Summary (Equal Class Weighting)', '', '| Dataset | Condition | Rule choice | Rule - P | Rule - others |', '|---|---|---|---|---|']
    bn = {'N0': 'N0 No shift', 'A1': 'A1 Simulated wrist reflection', 'R1': 'R1 Video-annotated sleep', 'R3': 'R3 Obstructed camera or movement'}
    for ds in DS:
        for k in ('N0', 'A1', 'R1', 'R3'):
            rr = [r['bal'][k] for r in R[ds] if k in r.get('bal', {}) and 'cmp' in r['bal'][k]]
            if not rr:
                continue
            rule = rr[0]['rule']
            cells = {c: f"{rng([x['cmp'][c]['v'] for x in rr], 1, True)} (better {sum((x['cmp'][c]['kind'] == 'better' for x in rr))}/{len(rr)}, worse {sum((x['cmp'][c]['kind'] == 'worse' for x in rr))}/{len(rr)})" for c in CAND if c != rule}
            L.append(f"| {DS[ds]['name']} | {bn[k]} | {rule} | {cells.get('P', '—')} | " + '; '.join((f'vs {c} {v}' for c, v in cells.items() if c != 'P')) + ' |')
    L += ['', '## Overall Summary (Equal Weight Across Conditions)', '', '| Dataset | Unit | Participants | Conditions & Rule | Rule mean | Rule - S | Rule - G | Rule - Sh | Rule - P | Worse than always-P |', '|---|---|---|---|---|---|---|---|---|---|']
    for ds in DS:
        for r in R[ds]:
            if 'overall' not in r:
                continue
            o = r['overall']
            sc = 'N0→P, R1→G' if ds == 'PA' else 'N0→P, R3→Sh, A1→G'
            L.append(f"| {DS[ds]['name']} | {r['base']}Seed {r['seed']} | {o['n']} | {sc} | {o['mean_rule']:.1f} | " + ' | '.join((f"{fmt_ci(o['cmp'][c])} {o['cmp'][c]['kind']}" for c in CAND)) + f" | {100 * o['harm']:.0f}% |")
    L += ['', '## Boundary Conditions (Reference Only: Unobserved Rotation Angle and Simulated Sensor Parameters)', '', '| Dataset | Shift | Applicability | S | G | Sh | P | Best mean | G - P | Worse than P if switched to G |', '|---|---|---|---|---|---|---|---|---|---|']
    bname = {'x15': 'Rotate 15 deg around x-axis', 'x30': 'Rotate 30 deg around x-axis', 'x45': 'Rotate 45 deg around x-axis', 'x60': 'Rotate 60 deg around x-axis', 'x90': 'Rotate 90 deg around x-axis', 'rs10': 'Downsampled to 10 Hz', 'q8': 'Quantized to 8-bit', 'off10': 'offset 0.1 g', 'n003': 'noise 0.003 g'}
    for ds in DS:
        for b in BOUND:
            rr = [r['bound'][b] for r in R[ds] if 'mean' in r['bound'][b]]
            L.append(f"| {DS[ds]['name']} | {bname[b]} | {('Passed' if usable[ds, b] else 'Failed')} | " + ' | '.join((rng([x['mean'][c] for x in rr]) for c in CAND)) + f" | {', '.join(sorted({x['best'] for x in rr}, key=CAND.index))} | {rng([x['cmp']['P']['v'] for x in rr], 1, True)} | {rng([100 * x['harm_G'] for x in rr], 0)}% |")
    L += ['', '## Per-Unit Confidence Intervals (Rule Choice Minus Alternative)', '']
    for ds in DS:
        for k in COND_NAME:
            rows = [r for r in R[ds] if k in r['cond'] and 'cmp' in r['cond'][k]]
            if not rows:
                continue
            L.append(f"- **{DS[ds]['name']} {COND_NAME[k]} (rule selects {RULE[k]})**: " + '; '.join((f"{r['base']}Seed {r['seed']} " + ', '.join((f"vs {c} {fmt_ci(r['cond'][k]['cmp'][c])}" for c in CAND if c in r['cond'][k]['cmp'])) for r in rows)))
    L += ['', f'Elapsed: {round(time.time() - t0)} seconds ({min(nw, len(jobs))} workers, parallelized by unit).']
    formal = out == _REPO / 'results/decision/results'
    ((HERE if formal else out) / 'decisions.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    C.write_json(out / 'rq3.json', J)
    if formal:
        (_REPO / 'results/decision/DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n', encoding='utf-8')
    print('Decision evaluation completed', flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
