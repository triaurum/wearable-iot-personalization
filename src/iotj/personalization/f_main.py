from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import os
import sys
from multiprocessing import Pool
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np
import mv_common as M
from mv_common import D
import f_core as F
C = D.C
NAME = 'CAPTURE-24'
BASES = os.environ.get('F_BASES', 'v3,central').split(',')
CLOCK_OFF = 0
NBOOT, NBOOT_R = (2000, 500)
NPROC = 28
ROW = ['S', 'G', 'head_sel', 'head_ref', 'sep', 'sep_prime']

def user_seed(users, user):
    return C.LOCAL_SEED * 1000003 + list(C.DS).index(NAME) * 10007 + users.index(user)

def pop_of(base, seed, users):
    tcs = np.stack([np.bincount(F.load(base, seed, u)['y_tr'].astype(int), minlength=6) for u in users]).astype(float)
    return tcs.sum(0) / tcs.sum()

def pick(table, users_res, key):
    means = {c: float(np.mean([r[key][c][0] for r in users_res])) for c in users_res[0][key]}
    order = sorted(means, key=lambda c: (-round(means[c], 10), int(c.split('|')[0]), float(c.split('|')[1])))
    return (order[0], means)

def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float))
    return float(np.corrcoef(ra, rb)[0, 1])

def d_stats(ev, seed):
    n = len(ev)
    rng = np.random.default_rng(20261103 + seed)
    boot = rng.integers(0, n, size=(NBOOT, n))
    ci = lambda v: [float(np.quantile(v[boot].mean(1), 0.025)), float(np.quantile(v[boot].mean(1), 0.975))]
    A = {c: {m: {nm: np.array([e['row'][c][nm][j] for e in ev]) for nm in ROW} for j, m in enumerate(('acc', 'bacc'))} for c in ('orig', 'rot60')}
    res = {}
    for m in ('acc', 'bacc'):
        o, r = (A['orig'][m], A['rot60'][m])
        look, lookr, habit, habitr = (o['sep'] - o['G'], r['sep'] - r['G'], o['G'] - o['S'], r['G'] - r['S'])
        lp, hb = (o['sep_prime'] - o['S'], o['sep'] - o['sep_prime'])
        e = dict(S=float(o['S'].mean()), G=float(o['G'].mean()), head_sel=float(o['head_sel'].mean()), head_ref=float(o['head_ref'].mean()), sep=float(o['sep'].mean()), sep_prime=float(o['sep_prime'].mean()), gain_head=float((o['head_sel'] - o['S']).mean()), gain_sep=float((o['sep'] - o['S']).mean()), gain_sep_ci=ci(o['sep'] - o['S']), habit=float(habit.mean()), look_sep=float(look.mean()), look_sep_ci=ci(look), look_prime=float(lp.mean()), habit_prime=float(hb.mean()), habit_main=float(((habit + hb) / 2).mean()), habit_main_ci=ci((habit + hb) / 2), look_main=float(((look + lp) / 2).mean()), look_main_ci=ci((look + lp) / 2), interaction=float((look - lp).mean()), interaction_ci=ci(look - lp), sep_vs_head=float((o['sep'] - o['head_sel']).mean()), sep_vs_head_ci=ci(o['sep'] - o['head_sel']), d_look_60=float((lookr - look).mean()), d_look_60_ci=ci(lookr - look), d_habit_60=float((habitr - habit).mean()), d_habit_60_ci=ci(habitr - habit), gain_sep_60=float((r['sep'] - r['S']).mean()), gain_head_60=float((r['head_sel'] - r['S']).mean()), sep_60=float(r['sep'].mean()), head_60=float(r['head_sel'].mean()), S_60=float(r['S'].mean()), G_60=float(r['G'].mean()))
        ben = o['sep'] - o['S']
        e['person'] = dict(frac_worse=float((ben < 0).mean()), frac_better_gt5=float((ben > 5).mean()), median=float(np.median(ben)))
        res[m] = e
    rows = np.array([x for e_ in ev for x in e_['rows']])
    res['rho_look_sep'] = spearman(rows[:, 0], rows[:, 1])
    res['rho_look_sep_b'] = spearman(rows[:, 0], rows[:, 2])
    res['n_units'] = len(rows)
    res['beta_res_median'] = float(np.median([e['beta_res'] for e in ev]))
    res['repro_head_ref'] = float(np.mean([e['repro'] for e in ev]))
    a = res['acc']
    d2 = 'Decoupled training better' if a['sep_vs_head'] >= 1 and a['sep_vs_head_ci'][0] > 0 else 'Decoupled training worse' if a['sep_vs_head'] <= -1 and a['sep_vs_head_ci'][1] < 0 else 'Equivalent'
    res['judge'] = dict(D1=bool(a['look_sep'] >= 1 and a['look_sep_ci'][0] > 0), D2=d2, D3=bool(a['d_look_60'] <= -3 and a['d_look_60_ci'][1] < 0), D4=bool(abs(res['rho_look_sep']) <= 0.1 and abs(res['rho_look_sep_b']) <= 0.1))
    return res

def t_stats(tm, seed):
    out = {}
    rng = np.random.default_rng(20261104 + seed)
    for name in ('late', 'early'):
        rs = [x[name] for x in tm if name in x]
        n = len(rs)
        boot = rng.integers(0, n, size=(NBOOT, n))
        ci = lambda v: [float(np.quantile(v[boot].mean(1), 0.025)), float(np.quantile(v[boot].mean(1), 0.975))]
        e = dict(n_people=n, n_train_median=float(np.median([r['n_train'] for r in rs])), n_test_median=float(np.median([r['n_test'] for r in rs])))
        for j, m in enumerate(('acc', 'bacc')):
            g = lambda k: np.array([r[k][j] for r in rs])
            S, Pn, Pf, Gn, Gf, Gh = (g('S'), g('P_near'), g('P_far'), g('G_near'), g('G_far'), g('Gpop_h'))
            e[m] = dict(S=float(S.mean()), P_near=float(Pn.mean()), P_far=float(Pf.mean()), G_near=float(Gn.mean()), G_far=float(Gf.mean()), Gpop_h=float(Gh.mean()), gain_near=float((Pn - S).mean()), gain_near_ci=ci(Pn - S), gain_far=float((Pf - S).mean()), gain_far_ci=ci(Pf - S), near_minus_far=float((Pn - Pf).mean()), near_minus_far_ci=ci(Pn - Pf), habit_near=float((Gn - S).mean()), habit_far=float((Gf - S).mean()), habit_drop_ci=ci(Gn - S - (Gf - S)), look_near=float((Pn - Gn).mean()), look_far=float((Pf - Gf).mean()), look_drop_ci=ci(Pn - Gn - (Pf - Gf)), Gh_minus_S=float((Gh - S).mean()), Gh_minus_S_ci=ci(Gh - S), Gh_minus_far=float((Gh - Pf).mean()), Gh_minus_far_ci=ci(Gh - Pf))
        a = e['acc']
        e['judge'] = dict(T1=bool(a['gain_far'] >= 2 and a['gain_far_ci'][0] > 0), T2=bool(a['near_minus_far'] >= 1 and a['near_minus_far_ci'][0] > 0))
        out[name] = e
    return out

def write_md(res, bases):
    yn = lambda b: 'Passed' if b else 'Failed'
    L = ['# Decoupled Training (D), Extended Grid (G), and Half-Day Gap (T): Summary', '', f'Generated: {M.now()}; three values correspond to seeds 0/1/2; a criterion passes when all three seeds pass.', '']
    for b in bases:
        r = [res[f'{b}|seed{s}'] for s in M.SEEDS]
        t3 = lambda fn: '/'.join((fn(x) for x in r))
        L += [f'## Global Model {b}', '', '### G Extended Head-Tuning Grid', '', '- Best in grid (epochs|lr, enrollment accuracy): ' + t3(lambda x: f"{x['grid']['head_best']} ({x['grid']['head_means'][x['grid']['head_best']]:.2f})"), '- Default (10|0.02) enrollment accuracy: ' + t3(lambda x: f"{x['grid']['head_means']['10|0.02']:.2f}") + '; selected: ' + t3(lambda x: x['grid']['head_use']), '- Verdict: ' + t3(lambda x: 'switch' if x['grid']['switch'] else 'keep default'), '', '### D Decoupled Training (P_sep = S + adj + h)', '', '- Selected configuration: ' + t3(lambda x: x['grid']['sep_best']) + '; prediction disagreement rate vs standard head tuning (10, 0.02): ' + t3(lambda x: f"{x['D']['repro_head_ref']:.4f}"), '', '| Metric | S | G | Head tuning | P_sep | P_prime_sep | Benefit (head) | Benefit P_sep (lower) | Prior component | Conditional_sep (lower) | P_sep - Head (CI) | Main effect prior | Main effect cond | Interaction (CI) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for m, nm in (('acc', 'Accuracy'), ('bacc', 'Balanced accuracy')):
            e = lambda x: x['D'][m]
            L.append(f'| {nm} | ' + ' | '.join([t3(lambda x: f"{e(x)['S']:.1f}"), t3(lambda x: f"{e(x)['G']:.1f}"), t3(lambda x: f"{e(x)['head_sel']:.1f}"), t3(lambda x: f"{e(x)['sep']:.1f}"), t3(lambda x: f"{e(x)['sep_prime']:.1f}"), t3(lambda x: f"{e(x)['gain_head']:+.1f}"), t3(lambda x: f"{e(x)['gain_sep']:+.1f} ({e(x)['gain_sep_ci'][0]:.1f})"), t3(lambda x: f"{e(x)['habit']:+.1f}"), t3(lambda x: f"{e(x)['look_sep']:+.1f} ({e(x)['look_sep_ci'][0]:.1f})"), t3(lambda x: f"{e(x)['sep_vs_head']:+.1f}[{e(x)['sep_vs_head_ci'][0]:.1f}, {e(x)['sep_vs_head_ci'][1]:.1f}]"), t3(lambda x: f"{e(x)['habit_main']:+.1f}"), t3(lambda x: f"{e(x)['look_main']:+.1f}"), t3(lambda x: f"{e(x)['interaction']:+.1f}[{e(x)['interaction_ci'][0]:.1f}, {e(x)['interaction_ci'][1]:.1f}]")]) + ' |')
        L += ['', '- Rotated 60 deg (accuracy): conditional_sep change ' + t3(lambda x: f"{x['D']['acc']['d_look_60']:+.1f} ({x['D']['acc']['d_look_60_ci'][1]:.1f})") + '; prior component change ' + t3(lambda x: f"{x['D']['acc']['d_habit_60']:+.1f}") + '; P_sep vs S ' + t3(lambda x: f"{x['D']['acc']['gain_sep_60']:+.1f}") + '; head tuning vs S ' + t3(lambda x: f"{x['D']['acc']['gain_head_60']:+.1f}"), '- rho(Delta, conditional_sep): ' + t3(lambda x: f"{x['D']['rho_look_sep']:+.2f}") + '; balanced accuracy ' + t3(lambda x: f"{x['D']['rho_look_sep_b']:+.2f}"), '- Residual prior in h (beta, training split, reference only): ' + t3(lambda x: f"{x['D']['beta_res_median']:+.2f}"), '- Per-participant P_sep: worse fraction ' + t3(lambda x: f"{100 * x['D']['acc']['person']['frac_worse']:.0f}%") + ', improved by >5 pp ' + t3(lambda x: f"{100 * x['D']['acc']['person']['frac_better_gt5']:.0f}%"), '- Verdict: D1 ' + yn(all((x['D']['judge']['D1'] for x in r))) + '; D2 ' + t3(lambda x: x['D']['judge']['D2']) + '; D3 ' + yn(all((x['D']['judge']['D3'] for x in r))) + '; D4 ' + yn(all((x['D']['judge']['D4'] for x in r))), '', '### T Half-Day Gap (Late Scoring Pool Windows)', '', '- Participants ' + t3(lambda x: str(x['T']['late']['n_people'])) + '; median training windows per participant ' + t3(lambda x: f"{x['T']['late']['n_train_median']:.0f}") + '; median evaluation windows ' + t3(lambda x: f"{x['T']['late']['n_test_median']:.0f}"), '', '| Metric | S | Benefit near (lower) | Benefit far (lower) | Near - Far (CI) | Prior near->far | Cond near->far | G_pop,h - S | G_pop,h - P_far |', '|---|---|---|---|---|---|---|---|---|']
        for m, nm in (('acc', 'Accuracy'), ('bacc', 'Balanced accuracy')):
            e = lambda x: x['T']['late'][m]
            L.append(f'| {nm} | ' + ' | '.join([t3(lambda x: f"{e(x)['S']:.1f}"), t3(lambda x: f"{e(x)['gain_near']:+.1f} ({e(x)['gain_near_ci'][0]:.1f})"), t3(lambda x: f"{e(x)['gain_far']:+.1f} ({e(x)['gain_far_ci'][0]:.1f})"), t3(lambda x: f"{e(x)['near_minus_far']:+.1f}[{e(x)['near_minus_far_ci'][0]:.1f}, {e(x)['near_minus_far_ci'][1]:.1f}]"), t3(lambda x: f"{e(x)['habit_near']:+.1f}→{e(x)['habit_far']:+.1f}"), t3(lambda x: f"{e(x)['look_near']:+.1f}→{e(x)['look_far']:+.1f}"), t3(lambda x: f"{e(x)['Gh_minus_S']:+.1f}"), t3(lambda x: f"{e(x)['Gh_minus_far']:+.1f}")]) + ' |')
        L += ['', '- Verdict: T1 ' + yn(all((x['T']['late']['judge']['T1'] for x in r))) + '; T2 ' + yn(all((x['T']['late']['judge']['T2'] for x in r))), '- Reverse direction (evaluate early, train late, reference only): benefit near ' + t3(lambda x: f"{x['T']['early']['acc']['gain_near']:+.1f}") + ', far ' + t3(lambda x: f"{x['T']['early']['acc']['gain_far']:+.1f}"), '']
    return '\n'.join(L) + '\n'

def main():
    test = '--test' in sys.argv
    users = M.eval_users()
    res = {}
    with Pool(NPROC) as pool:
        if test:
            lseed = [user_seed(users, u) for u in users[:8]]
            for u, ls in zip(users[:8], lseed):
                Z = F.load('v3', 0, u) if (F.FCACHE / 'v3' / 'fed0' / f'{u}.npz').exists() else None
                if Z is None:
                    continue
                W, b = F.train_linear(Z['F_tr'], Z['y_tr'].astype(int), Z['W'], Z['b'], None, ls, 0.02, (10,))[10]
                p = F.lin(Z['F_sc_identity'], W, b).argmax(1)
                A = np.load(F.SEL_DIR('v3', 0) / f'{u}.npz')
                sv = A['head__sc_src__identity'].argmax(1)
                y = A['y__sc_src'].astype(int)
                print(u, 'Mismatch', round(float((p != sv).mean()), 4), 'Accuracy', round(100 * float((p == y).mean()), 2), 'archived', round(100 * float((sv == y).mean()), 2), flush=True)
            return 0
        for b in BASES:
            for s in M.SEEDS:
                pop = pop_of(b, s, users)
                lseed = {u: user_seed(users, u) for u in users}
                g = pool.map(F.grid_person, [(b, s, u, lseed[u], pop) for u in users], chunksize=1)
                hb, hm = pick(None, g, 'head')
                sb, sm = pick(None, g, 'sep')
                lead = hm[hb] - hm['10|0.02']
                use = hb if lead >= 0.5 else '10|0.02'
                cfg = lambda c: (int(c.split('|')[0]), float(c.split('|')[1]))
                ev = pool.map(F.eval_person, [(b, s, u, lseed[u], pop, cfg(use), cfg(sb)) for u in users], chunksize=1)
                own = {u: F.hour_own((u, 6, CLOCK_OFF)) for u in users}
                tot = sum(own.values())
                tm = pool.map(F.time_person, [(b, s, u, lseed[u], pop, tot, own[u], CLOCK_OFF) for u in users], chunksize=1)
                res[f'{b}|seed{s}'] = dict(grid=dict(head_best=hb, head_means=hm, sep_best=sb, sep_means=sm, head_use=use, switch=bool(lead >= 0.5), lead=lead), D=d_stats(ev, s), T=t_stats(tm, s))
                print(b, s, 'done', M.now(), flush=True)
    M.write_json(M.RES / 'f_result.json', res)
    (M.RES.parent / 'results-DGT.md').write_text(write_md(res, BASES), encoding='utf-8')
    M.write_json(M.RES / 'f_done.json', dict(bases=BASES, finished=M.now()))
    return 0
if __name__ == '__main__':
    sys.exit(main())
