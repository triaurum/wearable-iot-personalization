from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import sys
import time
from multiprocessing import Pool
from pathlib import Path
HERE = _REPO / 'src/iotj/extrasensory'
LAST = _REPO / 'src/iotj/candidates'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LAST))
import numpy as np
import a1_main as A1
import essp_a1 as EA
import essp_judge as EJ
BASE = 'ffy'
SEEDS = (0, 1, 2)
OUTD = _REPO / 'results/extrasensory/results/a1_c24_unseen_replay'
EVN = {'orig': 'Same block, all evaluation windows (A1 same-block)', 'same_late': 'Same block, post-cutoff windows', 'cut': 'Time-shifted, post-cutoff windows (A1 enrollment before testing)', 'rot60': 'Rotated 60 deg'}

def check_same(s):
    a = np.load(OUTD / f'CAPTURE-24__{BASE}__{s}.npz')
    b = np.load(_REPO / 'results/candidates/results/a1' / f'CAPTURE-24__{BASE}__{s}.npz')
    assert list(a['users']) == list(b['users']), 'Participant order mismatch'
    out = {}
    for e in ('orig', 'rot60', 'cut'):
        x, y = (a[f'{e}__m'], b[f'{e}__m'])
        both = np.isfinite(x) & np.isfinite(y)
        assert np.array_equal(np.isfinite(x), np.isfinite(y)), f'{e} missing-value positions differ'
        out[e] = float(np.abs(x[both] - y[both]).max())
    return out

def summarize(s):
    z = np.load(OUTD / f'CAPTURE-24__{BASE}__{s}.npz')
    ev = {k[:-3]: z[k] for k in z.files if k.endswith('__m')}
    col, ci = (EJ.col, EJ.diff_ci)
    r = dict(events={})
    for e, A in ev.items():
        ok = np.isfinite(A[:, 0, 0, 0])
        B = A[ok]
        r['events'][e] = dict(n=int(ok.sum()), acc={c: float(col(B, c).mean()) for c in ('S', 'G', 'P')}, gain=ci(col(B, 'P') - col(B, 'S'), 41000 + s), habit=ci(col(B, 'G') - col(B, 'S'), 41100 + s), app=ci(col(B, 'P') - col(B, 'G'), 41200 + s), worse=float((col(B, 'P') < col(B, 'S')).mean()))
    a, b = (ev['same_late'], ev['cut'])
    ok = np.isfinite(a[:, 0, 0, 0]) & np.isfinite(b[:, 0, 0, 0])
    a, b = (a[ok], b[ok])
    r['d_gain'] = ci(col(a, 'P') - col(a, 'S') - (col(b, 'P') - col(b, 'S')), 41300 + s)
    r['d_habit'] = ci(col(b, 'G') - col(b, 'S') - (col(a, 'G') - col(a, 'S')), 41400 + s)
    r['d_app'] = ci(col(b, 'P') - col(b, 'G') - (col(a, 'P') - col(a, 'G')), 41500 + s)
    return r

def main():
    nw = next((int(x) for x in sys.argv[1:] if x.isdigit()), None)
    OUTD.mkdir(parents=True, exist_ok=True)
    A1.OUT = _REPO / 'results/extrasensory/results/a1_c24_unseen_replay'
    EA.init()
    A1.eval_person = EA.eval_sp
    t0 = time.time()
    with Pool(A1.workers(nw), initializer=EA.init) as pool:
        for s in SEEDS:
            A1.run_one(pool, 'CAPTURE-24', BASE, s)
    chk = {s: check_same(s) for s in SEEDS}
    bad = {s: c for s, c in chk.items() if max(c.values()) > 1e-09}
    if bad:
        raise SystemExit(f'Differs from archived A1 results: {bad}')
    R = [summarize(s) for s in SEEDS]
    fmt = EJ.fmt
    L = ['# CAPTURE-24 Matched Post-Cutoff Window Comparison', '', f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}; script `c24_same_late_ffy.py`; global model ffy (federated unseen users, 5-fold participant holdout), three values for three seeds; unsmoothed; paired participant differences, 2000 bootstrap samples, 95% CI.", f'Verification: max per-participant difference vs archived A1 across orig, rot60, cut is {max((max(c.values()) for c in chk.values())):.1e} (hyperparameter selection and scoring reproduced).', '', '## Same-Block vs Time-Shifted (Matched Post-Cutoff Windows)', '', '- Total benefit (same-block - time-shifted): ' + '/'.join((fmt(r['d_gain']) for r in R)), '- Prior-related component change (time-shifted - same-block): ' + '/'.join((fmt(r['d_habit']) for r in R)), '- Conditional component change (time-shifted - same-block): ' + '/'.join((fmt(r['d_app']) for r in R)), '', '## Cells (accuracy; benefit = P - S; prior component = G - S; conditional component = P - G)', '', '| Condition | Participants | S | G | P | Benefit | Prior component | Conditional component | Worse than S |', '|---|---|---|---|---|---|---|---|---|']
    for e in ('orig', 'same_late', 'cut', 'rot60'):
        rr = [r['events'][e] for r in R]
        j = lambda f: '/'.join((f(x) for x in rr))
        L.append(f"""| {EVN[e]} | {j(lambda x: str(x['n']))} | {j(lambda x: f"{x['acc']['S']:.1f}")} | {j(lambda x: f"{x['acc']['G']:.1f}")} | {j(lambda x: f"{x['acc']['P']:.1f}")} | {j(lambda x: fmt(x['gain']))} | {j(lambda x: fmt(x['habit']))} | {j(lambda x: fmt(x['app']))} | {j(lambda x: f"{100 * x['worse']:.0f}%")} |""")
    L += ['', f'Elapsed: {round(time.time() - t0)} seconds.']
    (_REPO / 'results/extrasensory/summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L), flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
