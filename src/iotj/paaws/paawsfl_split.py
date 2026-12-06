from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import argparse
import math
import sys
from pathlib import Path
HERE = _REPO / 'src/iotj/paaws'
sys.path.insert(0, str(HERE))
import numpy as np
import paawsfl_common as PC
FRAC_TR, FRAC_EN, BLOCK, PERIOD = (0.35, 0.25, 30, 4 * 3600)
FED_CAP, MIN_POOL, MIN_KEEP = (2000, 5, 16)
FOLD_SEED, NFOLD = (20261108, 5)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', action='store_true', help='allow isolated subset metadata and create at most one nonempty fold per user')
    args = ap.parse_args()
    meta = json.loads((PC.UNI / 'meta.json').read_text(encoding='utf-8'))
    if meta.get('subset') and not args.subset:
        ap.error('subset input requires --subset; it is not a full-cohort reproduction')
    users = sorted(meta['users'], key=lambda s: int(s[3:]))
    PC.SPL.mkdir(parents=True, exist_ok=True)
    cnt = {}
    eval_users, usable, info = ([], {}, {})
    for u in users:
        z = np.load(PC.UNI / f'{u}.npz')
        t, y = (z['t'], z['y'].astype(int))
        n = len(t)
        cnt[u] = np.bincount(y[y >= 0], minlength=PC.K).tolist()
        part = np.full(n, -1, np.int8)
        idx = np.where(y >= 0)[0]
        per = np.floor((t[idx] - t[idx].min()) / PERIOD).astype(int)
        for pk in np.unique(per):
            sub = idx[per == pk]
            o = sub[np.argsort(t[sub], kind='stable')]
            m = len(o)
            ntr, nen = (int(round(FRAC_TR * m)), int(round(FRAC_EN * m)))
            p = np.full(m, 2, np.int8)
            p[:ntr] = 0
            p[ntr:ntr + nen] = 1
            dep = np.where(p == 2)[0]
            b = np.arange(len(dep)) // BLOCK
            p[dep] = np.where(b % 2 == 0, 2, 3)
            part[o] = p
        tr = np.where(part == 0)[0]
        tr = tr[np.argsort(t[tr], kind='stable')]
        fed = np.zeros(n, bool)
        k = math.ceil(len(tr) / FED_CAP) if len(tr) > FED_CAP else 1
        fed[tr[::k]] = True
        day = np.floor((t - t.min()) / 86400).astype(np.int16)
        wd = ((np.floor(t / 86400).astype(np.int64) + 3) % 7).astype(np.int8)
        np.savez(PC.SPL / f'{u}.npz', part=part, yk=y.astype(np.int16), day=day, fed=fed, wd=wd)
        ok_cls = [c for c in range(PC.K) if ((part == 2) & (y == c)).sum() >= MIN_POOL and ((part == 3) & (y == c)).sum() >= MIN_POOL]
        if len(ok_cls) >= 2 and (part == 0).sum() >= 64:
            eval_users.append(u)
            usable[u] = ok_cls
        info[u] = dict(train=int((part == 0).sum()), fed=int(fed.sum()), enroll=int((part == 1).sum()), vis=int((part == 2).sum()), score=int((part == 3).sum()), days=int(day.max()) + 1, weekend_score=int(((part == 3) & (wd >= 5)).sum()))
    C = np.array([cnt[u] for u in users])
    keep = [c for c in range(PC.K) if (C[:, c] >= MIN_KEEP).mean() >= 0.8]
    if keep != list(range(PC.K)):
        raise SystemExit(f'Class retention rule excluded {[PC.CLASSES[c] for c in range(PC.K) if c not in keep]}, stopping as configured')
    perm = np.random.default_rng(FOLD_SEED).permutation(len(users))
    sizes = [len(x) for x in np.array_split(perm, min(NFOLD, len(users)))] if args.subset else [4, 4, 4, 4, 3]
    folds, s0 = ([], 0)
    for sz in sizes:
        folds.append([users[i] for i in sorted(perm[s0:s0 + sz])])
        s0 += sz
    sm = dict(dataset='PAAWSFL', classes=PC.CLASSES, keep_rule='>=80% of participants have >=16 windows (all 6 classes retained)', all_users=users, eval_users=eval_users, usable=usable, targets=PC.TARGETS, folds=folds, fold_seed=FOLD_SEED, fed_cap=FED_CAP, info=info, class_counts=cnt, rule='Same as split_v2 CAPTURE-24 branch: 4-hour blocks, 35% train, 25% enrollment, remaining alternating 30-window visible/scoring blocks; federated training samples up to 2000 training windows uniformly')
    if args.subset:
        sm.update(subset=True, purpose='workflow validation only', n_folds=len(folds))
    (PC.SPL / 'split_meta.json').write_text(json.dumps(sm, ensure_ascii=False, indent=1), encoding='utf-8')
    tot = {k: sum((v[k] for v in info.values())) for k in ('train', 'fed', 'enroll', 'vis', 'score')}
    print(json.dumps(dict(eval=len(eval_users), users=len(users), totals=tot, folds=folds), ensure_ascii=False), flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
