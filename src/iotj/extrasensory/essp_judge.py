from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import sys
import time
from pathlib import Path
HERE = _REPO / 'src/iotj/extrasensory'
LAST = _REPO / 'src/iotj/candidates'
sys.path.insert(0, str(LAST))
import numpy as np
import fin_core as FCo
CELLS = FCo.CELLS_CLOCK
EVN = {'orig': 'No shift (all evaluation windows)', 'rot60': 'Rotated 60 deg (within-block windows)', 'watch': 'Phone to watch (within-block windows)', 'same_late': 'Same block, post-cutoff windows', 'cut': 'Time-shifted, post-cutoff windows'}

def col(A, c, metric=0):
    return A[:, CELLS.index(c), 0, metric]

def diff_ci(x, seed):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return dict(FCo.vci(x, FCo.make_boot(len(x), seed)), n=int(len(x)))

def judge_seed(base, s):
    z = np.load(_REPO / 'results/extrasensory/results' / ('a1' if base == 'Ssp' else f'a1_{base}') / f'ExtraSensory__{base}__{s}.npz')
    ev = {k[:-3]: z[k] for k in z.files if k.endswith('__m')}
    r = dict(seed=s, events={})
    for e, A in ev.items():
        ok = np.isfinite(A[:, 0, 0, 0])
        B = A[ok]
        r['events'][e] = dict(n=int(ok.sum()), acc={c: float(col(B, c).mean()) for c in ('S', 'G', 'Gh', 'P')}, gain=diff_ci(col(B, 'P') - col(B, 'S'), 30261100 + s), gain_bacc=diff_ci(col(B, 'P', 1) - col(B, 'S', 1), 30261110 + s), habit=diff_ci(col(B, 'G') - col(B, 'S'), 30261120 + s), app=diff_ci(col(B, 'P') - col(B, 'G'), 30261130 + s), worse=float((col(B, 'P') < col(B, 'S')).mean()), gh_minus_s=diff_ci(col(B, 'Gh') - col(B, 'S'), 30261140 + s))
    J = {}
    if 'same_late' in ev and 'cut' in ev:
        a, b = (ev['same_late'], ev['cut'])
        d = diff_ci(col(a, 'P') - col(a, 'S') - (col(b, 'P') - col(b, 'S')), 30261200 + s)
        J['E1'] = dict(d=d, ok=bool(d['v'] >= 1.0 and d['ci'][0] > 0), opposite=bool(d['v'] <= -1.0 and d['ci'][1] < 0))
        d3 = diff_ci(col(b, 'G') - col(b, 'S') - (col(a, 'G') - col(a, 'S')), 30261300 + s)
        J['E3'] = dict(d=d3, ok=bool(d3['v'] <= -1.0 and d3['ci'][1] < 0))
    if 'rot60' in ev and 'orig' in ev:
        a, b = (ev['orig'], ev['rot60'])
        dap = diff_ci(col(b, 'P') - col(b, 'G') - (col(a, 'P') - col(a, 'G')), 30261400 + s)
        dha = diff_ci(col(b, 'G') - col(b, 'S') - (col(a, 'G') - col(a, 'S')), 30261410 + s)
        J['E2'] = dict(app=dap, habit=dha, ok=bool(dap['v'] <= -1.0 and dap['ci'][1] < 0 and (abs(dha['v']) < 1.0)))
    r['judge'] = J
    return r

def fmt(d):
    return f"{d['v']:+.1f}[{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]"

def main():
    args = sys.argv[1:]
    base = args[args.index('--base') + 1] if '--base' in args else 'Ssp'
    seeds = [int(x) for x in args[args.index('--seeds') + 1].split(',')] if '--seeds' in args else [0, 1, 2]
    R = [judge_seed(base, s) for s in seeds]
    allok = {k: all((r['judge'].get(k, {}).get('ok', False) for r in R)) for k in ('E1', 'E2', 'E3')}
    opp = all((r['judge'].get('E1', {}).get('opposite', False) for r in R))
    L = ['# ExtraSensory Within-Block Split: Results and Verdicts', '', f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}; three values for three seeds; unsmoothed; paired participant differences, 95% CI.", '']
    L += ['## Verdicts', '', f"- **E1 Time shift reduces benefit**: {('Passed' if allok['E1'] else 'Opposite direction' if opp else 'Failed')}; within-block benefit - time-shifted benefit (matched post-cutoff windows): " + '/'.join((fmt(r['judge']['E1']['d']) for r in R if 'E1' in r['judge'])), f"- **E2 Rotation degrades conditional component**: {('Passed' if allok['E2'] else 'Failed')}; conditional component change " + '/'.join((fmt(r['judge']['E2']['app']) for r in R if 'E2' in r['judge'])) + '; prior component change ' + '/'.join((fmt(r['judge']['E2']['habit']) for r in R if 'E2' in r['judge'])), f"- **E3 Time shift degrades prior component**: {('Passed' if allok['E3'] else 'Failed')}; prior component (time-shifted) - prior component (within-block): " + '/'.join((fmt(r['judge']['E3']['d']) for r in R if 'E3' in r['judge'])), '']
    L += ['## Cells (accuracy; benefit = P - S; prior component = G - S; conditional component = P - G)', '', '| Condition | Participants | S | G | Gh | P | Benefit | Balanced acc benefit | Prior component | Conditional component | Worse than S |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for e in ('orig', 'same_late', 'cut', 'rot60', 'watch'):
        rr = [r['events'][e] for r in R if e in r['events']]
        if not rr:
            continue
        j = lambda f: '/'.join((f(x) for x in rr))
        L.append(f"""| {EVN[e]} | {j(lambda x: str(x['n']))} | {j(lambda x: f"{x['acc']['S']:.1f}")} | {j(lambda x: f"{x['acc']['G']:.1f}")} | {j(lambda x: f"{x['acc']['Gh']:.1f}")} | {j(lambda x: f"{x['acc']['P']:.1f}")} | {j(lambda x: fmt(x['gain']))} | {j(lambda x: fmt(x['gain_bacc']))} | {j(lambda x: fmt(x['habit']))} | {j(lambda x: fmt(x['app']))} | {j(lambda x: f"{100 * x['worse']:.0f}%")} |""")
    old = []
    for s in seeds:
        f = _REPO / 'results/candidates/results/a1' / f'ExtraSensory__S__{s}.json'
        if f.exists():
            o = json.loads(f.read_text(encoding='utf-8'))['ev']
            old.append(o)
    if old:
        L += ['', '**Chronological split reference (multi-day gap, separate global model):** benefit ' + '/'.join((f"{o['orig']['pairs']['P-S']['none']['acc']['v']:+.1f}" for o in old)) + '; rotated 60 deg ' + '/'.join((f"{o['rot60']['pairs']['P-S']['none']['acc']['v']:+.1f}" for o in old if 'rot60' in o)) + '; phone to watch ' + '/'.join((f"{o['watch']['pairs']['P-S']['none']['acc']['v']:+.1f}" for o in old if 'watch' in o)) + '.']
    out = _REPO / 'results/extrasensory' / ('extrasensory_within_block.md' if base == 'Ssp' else f'extrasensory_within_block_{base}.md')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(L) + '\n', encoding='utf-8')
    FCo.write_json(_REPO / 'results/extrasensory/results' / ('judge.json' if base == 'Ssp' else f'judge_{base}.json'), dict(seeds=R, all_ok=allok, opposite_E1=opp, time=time.strftime('%Y-%m-%d %H:%M:%S')))
    print(out.name, allok, flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
