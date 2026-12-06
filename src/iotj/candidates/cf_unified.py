from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import sys
from multiprocessing import Pool
import numpy as np
import fin_core as C
from a1_main import cut_masks
from fin_core import lin
MINW = 5

def gain(pS, pP, y, tc, K):
    cl = [c for c in range(K) if (y == c).sum() >= MINW and tc[c] > 0]
    r = np.array([(pP[y == c] == c).mean() - (pS[y == c] == c).mean() for c in cl])
    q = np.array([(y == c).sum() for c in cl], float)
    pi = np.array([tc[c] for c in cl], float)
    return dict(obs=100 * float((pP == y).mean() - (pS == y).mean()), seen=100 * float((q / q.sum() * r).sum()), std=100 * float((pi / pi.sum() * r).sum()), tv=0.5 * float(np.abs(q / q.sum() - pi / pi.sum()).sum()))

def person(a):
    ds, base, seed, u, i, cfg = a
    Zu = C.Z(ds, base, seed, u)
    W0, b0, K = (Zu['W'], Zu['b'], Zu['W'].shape[0])
    F, y = (Zu['F_tr'], Zu['y_tr'].astype(int))
    ys, Fs = (Zu['y_sc'].astype(int), Zu['F_sc_identity'])
    ls = C.lseed(i)
    cm = cut_masks(ds, Zu, u) if ds != 'ExtraSensory' else (np.ones(len(y), bool), None, np.ones(len(ys), bool))
    if cm is None:
        return None
    m, _, l = cm
    e, lr = cfg
    W, b = C.train_linear(F[m], y[m], W0, b0, None, ls, lr, (e,))[e]
    return gain(lin(Fs, W0, b0).argmax(1)[l], lin(Fs, W, b).argmax(1)[l], ys[l], np.bincount(y[m], minlength=K), K)

def main():
    out = {}
    with Pool(5) as pool:
        for ds, base, key in (('CAPTURE-24', 'v3', 'cfg_cut'), ('ExtraSensory', 'S', 'cfg'), ('PAAWS', 'central', 'cfg_cut')):
            for s in (0, 1, 2):
                cfg = json.load(open(C.RES / 'a1' / f'{ds}__{base}__{s}.cfg.json', encoding='utf8'))[key]['P']
                us = C.users_of(ds, base, s)
                rows = [r for r in pool.map(person, [(ds, base, s, u, i, cfg) for i, u in enumerate(us)], chunksize=4) if r]
                out[f'{ds}|{s}'] = {k: float(np.mean([r[k] for r in rows])) for k in ('obs', 'seen', 'std')} | dict(n=len(rows), tv_median=float(np.median([r['tv'] for r in rows])))
                print(ds, s, out[f'{ds}|{s}'], flush=True)
    (C.RES / 'cf_unified.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# Counterfactual Standardization Table (Unified Protocol)', '', 'Read-only recomputation. The prior reweighting step reflects class-proportion alignment; the residual measures conditional shifts.', '', '| Dataset | Seed | Participants | Observed | Seen classes only | Prior matched | Median prior L1 diff |', '|---|---|---|---|---|---|---|']
    for k, v in out.items():
        d, s = k.split('|')
        L.append(f"| {d} | {s} | {v['n']} | {v['obs']:+.1f} | {v['seen']:+.1f} | {v['std']:+.1f} | {v['tv_median']:.2f} |")
    (C.RES.parent / 'standardization.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    return 0
if __name__ == '__main__':
    sys.exit(main())
