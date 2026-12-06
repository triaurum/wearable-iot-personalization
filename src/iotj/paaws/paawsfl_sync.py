from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path
HERE = _REPO / 'src/iotj/paaws'
sys.path.insert(0, str(HERE))
import numpy as np
import paawsfl_common as PC
BLOCK, NEAR, FAR = (6 * 3600, 600, 40 * 3600)
LBLOCK, LSTEP, LMAX = (24 * 3600, 12 * 3600, 2 * 3600)
ALIGN_LAG, ALIGN_R = (3, 0.2)

def activity(pid, pos):
    Y, bad, start = PC.load_raw(pid, pos)
    n = len(Y) // PC.HZ
    vm = np.sqrt((np.asarray(Y[:n * PC.HZ], np.float64) ** 2).sum(1))
    d = np.abs(np.diff(np.r_[vm[0], vm])).reshape(n, PC.HZ).mean(1)
    a = np.log1p(100 * d)
    b = bad[:n * PC.HZ].reshape(n, PC.HZ).any(1)
    a[b] = np.nan
    return (a, start)

def ncc(x, y):
    m, n = (len(x), len(y))
    if n < m:
        return np.zeros(0)
    x = x - x.mean()
    sx = np.sqrt((x * x).sum())
    L = 1 << int(np.ceil(np.log2(n + m)))
    sxy = np.fft.irfft(np.fft.rfft(y, L) * np.conj(np.fft.rfft(x, L)), L)[:n - m + 1]
    c1 = np.r_[0, np.cumsum(y)]
    c2 = np.r_[0, np.cumsum(y * y)]
    s1 = c1[m:] - c1[:-m]
    s2 = c2[m:] - c2[:-m]
    vy = np.maximum(s2 - s1 * s1 / m, 1e-12)
    return sxy / (sx * np.sqrt(vy) + 1e-12)

def search(blk, full, b0, maxlag):
    lo, hi = (max(0, b0 - maxlag), min(len(full), b0 + len(blk) + maxlag))
    c = ncc(blk, np.nan_to_num(full[lo:hi]))
    if len(c) == 0:
        return None
    j = int(np.argmax(c))
    j0 = b0 - lo
    return dict(lag_s=int(lo + j - b0), r=round(float(c[j]), 3), r0=round(float(c[j0]), 3) if 0 <= j0 < len(c) else None)

def person(pid):
    acts, starts = ({}, {})
    for p in PC.POS:
        acts[p], starts[p] = activity(pid, p)
    st = starts['LeftWrist']
    out = dict(pid=pid, pairs={}, labels={}, n_seconds={p: int(len(acts[p])) for p in PC.POS})
    aL = acts['LeftWrist']
    for p in PC.TARGETS:
        if starts[p] != st:
            raise ValueError(f'{pid} {p} start time differs from left wrist')
        rows = []
        for b0 in range(0, len(aL) - BLOCK + 1, BLOCK):
            blk = aL[b0:b0 + BLOCK]
            ok = np.isfinite(blk)
            if ok.mean() < 0.8 or np.nanstd(blk) < 1e-06:
                rows.append(dict(block_h=b0 / 3600, state='left_bad'))
                continue
            blk = np.where(ok, blk, np.nanmean(blk))
            near = search(blk, acts[p], b0, NEAR)
            if near is None:
                rows.append(dict(block_h=b0 / 3600, state='target_short'))
                continue
            aligned = abs(near['lag_s']) <= ALIGN_LAG and near['r'] >= ALIGN_R
            row = dict(block_h=b0 / 3600, state='aligned' if aligned else 'not_aligned', **near)
            if not aligned:
                far = search(blk, acts[p], b0, FAR)
                row['far'] = far
            rows.append(row)
        out['pairs'][p] = rows
    lab = PC.load_labels(pid)
    n = len(aL)
    w = np.full(n, np.nan)
    for s, e, k, kind in zip(lab.START_TIME, lab.STOP_TIME, lab.k, lab.kind):
        i0 = int(max(0, np.floor((s - st).total_seconds())))
        i1 = int(min(n, np.ceil((e - st).total_seconds())))
        if i1 > i0 and kind not in ('unavail', 'drop'):
            w[i0:i1] = 1.0 if k == PC.WALK else 0.0
    for p in ('RightAnkle', 'LeftWrist'):
        rows = []
        for b0 in range(0, n - LBLOCK // 2, LSTEP):
            wb = w[b0:b0 + LBLOCK]
            if np.isfinite(wb).sum() < 3600 or (wb == 1).sum() < 300:
                continue
            wb = np.where(np.isfinite(wb), wb, np.nanmean(wb))
            r = search(wb, acts[p], b0, LMAX)
            if r:
                rows.append(dict(block_h=b0 / 3600, date=str((st + timedelta(seconds=b0)).date()), **r))
        out['labels'][p] = rows
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    pids = PC.people()
    if a.only:
        pids = [p for p in pids if p in set(a.only.split(','))]
    with ProcessPoolExecutor(max_workers=min(a.workers, len(pids))) as pool:
        res = list(pool.map(person, pids))
    (_REPO / 'results/paaws/sync_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# Time Alignment Check (Signal and Labels Only)', '', f'Between placements: left wrist 6-hour segments, best lag within +/-{NEAR} s; |lag| <= {ALIGN_LAG} s and correlation >= {ALIGN_R} marked aligned. Unaligned segments also report best lag within +/-40 hours.', 'Labels: 24-hour segments (12-hour stride), best lag of walking indicator vs activity magnitude (+/-2 hours).', '']
    for r in res:
        L.append(f"## {r['pid']}")
        for p, rows in r['pairs'].items():
            al = [x for x in rows if x['state'] == 'aligned']
            na = [x for x in rows if x['state'] == 'not_aligned']
            sk = [x for x in rows if x['state'] not in ('aligned', 'not_aligned')]
            rr = [x['r'] for x in al]
            txt = ', '.join((f"{x['block_h']:.0f}h: near {x['lag_s']}s r={x['r']} (r0={x['r0']}), far {(x['far']['lag_s'] if x.get('far') else '—')}s r={(x['far']['r'] if x.get('far') else '—')}" for x in na))
            L.append(f"- {p}: aligned {len(al)} segments (median correlation {(np.median(rr) if rr else float('nan')):.2f}), unaligned {len(na)} segments, skipped {len(sk)} segments" + (f'; unaligned: {txt}' if na else ''))
        for p, rows in r['labels'].items():
            L.append(f'- Label alignment vs {p}: ' + '; '.join((f"{x['date']} {x['lag_s']}s r={x['r']}" for x in rows)))
        L.append('')
    (_REPO / 'results/paaws/sync_check.md').write_text('\n'.join(L), encoding='utf-8')
    print('ok', len(res), flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
