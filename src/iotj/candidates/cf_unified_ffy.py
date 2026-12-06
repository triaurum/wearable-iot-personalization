from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import sys
from multiprocessing import Pool
import numpy as np
import fin_core as C
from cf_unified import person
BASE = 'ffy'

def main():
    out = {}
    with Pool(28) as pool:
        for s in (0, 1, 2):
            cfg = json.load(open(C.RES / 'a1' / f'CAPTURE-24__{BASE}__{s}.cfg.json', encoding='utf8'))['cfg_cut']['P']
            us = C.users_of('CAPTURE-24', BASE, s)
            rows = [r for r in pool.map(person, [('CAPTURE-24', BASE, s, u, i, cfg) for i, u in enumerate(us)], chunksize=2) if r]
            out[str(s)] = {k: float(np.mean([r[k] for r in rows])) for k in ('obs', 'seen', 'std')} | dict(n=len(rows), tv_median=float(np.median([r['tv'] for r in rows])))
            ref = json.load(open(C.RES / 'a1' / f'CAPTURE-24__{BASE}__{s}.json', encoding='utf8'))['ev']['cut']['pairs']['P-S']['none']['acc']['v']
            diff = abs(out[str(s)]['obs'] - ref)
            print(s, out[str(s)], 'check diff', diff, flush=True)
            if diff > 1e-06:
                raise SystemExit(f'Seed  {s} Observed column differs from A1: {diff}')
    (C.RES / 'cf_unified_ffy.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# Counterfactual Standardization Table: Federated Unseen Users', '', 'Same algorithm as cf_unified.py; global model ffy (5-fold participant holdout); Observed column matches A1 time-shifted P - S per seed.', 'The prior reweighting step reflects class-proportion alignment; the residual measures conditional shifts.', '', '| Seed | Participants | Observed | Seen classes only | Prior matched | Median prior L1 diff |', '|---|---|---|---|---|---|']
    for s, v in out.items():
        L.append(f"| {s} | {v['n']} | {v['obs']:+.1f} | {v['seen']:+.1f} | {v['std']:+.1f} | {v['tv_median']:.2f} |")
    (C.RES.parent / 'unseen_standardization.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    return 0
if __name__ == '__main__':
    sys.exit(main())
