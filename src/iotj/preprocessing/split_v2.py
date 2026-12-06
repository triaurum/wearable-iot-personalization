from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import math
import sys
import numpy as np
import common as C

def even_keep(idx, k):
    return idx[::k]

def assign_block(order_idx, block, start_vis=True):
    b = np.arange(len(order_idx)) // block
    return np.where((b % 2 == 0) == start_vis, 2, 3).astype(np.int8)

def split_contiguous(idx, t):
    o = idx[np.argsort(t[idx], kind='stable')]
    n = len(o)
    ntr, nen = (int(round(C.FRAC_TR * n)), int(round(C.FRAC_EN * n)))
    part = np.full(n, 2, np.int8)
    part[:ntr] = 0
    part[ntr:ntr + nen] = 1
    return (o, part)

def run(name):
    cfg = C.DS[name]
    meta = C.read_json(C.UNI / name / 'meta.json')
    users = sorted(meta['users'])
    labels = meta['labels']
    Z = {u: dict(np.load(C.UNI / name / f'{u}.npz')) for u in users}
    for u in users:
        Z[u].pop('X')
    src = {u: Z[u]['dev'] == 0 if name == 'ExtraSensory' else np.ones(len(Z[u]['y']), bool) for u in users}
    cnt = np.stack([np.bincount(Z[u]['y'][src[u]], minlength=len(labels)) for u in users])
    keep = [c for c in range(len(labels)) if (cnt[:, c] >= cfg['min_keep']).mean() >= 0.8]
    kmap = np.full(len(labels), -1)
    kmap[keep] = np.arange(len(keep))
    out_dir = C.SPL / name
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_users, usable, tr_n, days_info = ([], {}, {}, {})
    for u in users:
        z = Z[u]
        t = z['t']
        n = len(t)
        yk = kmap[z['y'].astype(int)].astype(np.int16)
        part = np.full(n, -1, np.int8)
        stream = np.full(n, -1, np.int8)
        s_idx = np.where(src[u] & (yk >= 0))[0]
        stream[s_idx] = 0
        if name == 'ExtraSensory':
            o, p = split_contiguous(s_idx, t)
            dep = np.where(p == 2)[0]
            p[dep] = assign_block(o[dep], cfg['block'])
            part[o] = p
            w_idx = np.where((z['dev'] == 1) & (yk >= 0))[0]
            pos = {float(t[i]): part[i] for i in s_idx}
            for i in w_idx:
                if float(t[i]) in pos and pos[float(t[i])] >= 0:
                    part[i] = pos[float(t[i])]
                    stream[i] = 1
        else:
            per = np.floor((t[s_idx] - t[s_idx].min()) / cfg['period_s']).astype(int)
            for pk in np.unique(per):
                sub = s_idx[per == pk]
                o, p = split_contiguous(sub, t)
                dep = np.where(p == 2)[0]
                p[dep] = assign_block(o[dep], cfg['block'])
                part[o] = p
        tr = np.where((stream == 0) & (part == 0))[0]
        if len(tr) > C.TRAIN_CAP:
            tr = tr[np.argsort(t[tr], kind='stable')]
            k = math.ceil(len(tr) / C.TRAIN_CAP)
            part[np.setdiff1d(tr, tr[::k])] = -1
        day = np.floor((t - t.min()) / 86400).astype(np.int16)
        np.savez(out_dir / f'{u}.npz', part=part, stream=stream, yk=yk, day=day)
        src0 = stream == 0
        ok_cls = [c for c in range(len(keep)) if (src0 & (part == 2) & (yk == c)).sum() >= C.MIN_POOL and (src0 & (part == 3) & (yk == c)).sum() >= C.MIN_POOL]
        tr_n[u] = int(((stream == 0) & (part == 0)).sum())
        if len(ok_cls) >= 2 and tr_n[u] >= 64:
            eval_users.append(u)
            usable[u] = ok_cls
        if name == 'ExtraSensory':
            sc = src0 & (part == 3)
            days_info[u] = {int(d): int((sc & (day == d)).sum()) for d in np.unique(day[sc])}
    sm = dict(dataset=name, classes=[labels[c] for c in keep], labels_all=labels, keep_rule=f">=80% of participants have >={cfg['min_keep']} windows", all_users=users, eval_users=eval_users, usable=usable, targets=['watch'] if name == 'ExtraSensory' else [], train_windows=tr_n, class_counts={u: cnt[i].tolist() for i, u in enumerate(users)}, scoring_windows_per_day=days_info)
    C.atomic_json(out_dir / 'split_meta.json', sm)
    print(f"{name}: retained classes {sm['classes']}; evaluation {len(eval_users)}/{len(users)} participants; median training windows {np.median(list(tr_n.values())):.0f}", flush=True)
if __name__ == '__main__':
    for n in sys.argv[1:] or list(C.DS):
        run(n)
