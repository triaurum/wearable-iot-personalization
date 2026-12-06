from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import math
import os
import sys
from pathlib import Path
os.environ['V2_STORE'] = _iotj_path('processed/extrasensory_within_block')
os.environ['V2_UNIFIED'] = _iotj_path('processed/unified')
HERE = _REPO / 'src/iotj/extrasensory'
sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
import numpy as np
import common as C
import split_v2 as S2
PERIOD = 4 * 3600
NAME = 'ExtraSensory'

def run():
    assert str(C.STORE) == _iotj_path('processed/extrasensory_within_block'), C.STORE
    cfg = C.DS[NAME]
    meta = C.read_json(C.UNI / NAME / 'meta.json')
    users = sorted(meta['users'])
    labels = meta['labels']
    Z = {u: dict(np.load(C.UNI / NAME / f'{u}.npz')) for u in users}
    for u in users:
        Z[u].pop('X')
    src = {u: Z[u]['dev'] == 0 for u in users}
    cnt = np.stack([np.bincount(Z[u]['y'][src[u]], minlength=len(labels)) for u in users])
    keep = [c for c in range(len(labels)) if (cnt[:, c] >= cfg['min_keep']).mean() >= 0.8]
    kmap = np.full(len(labels), -1)
    kmap[keep] = np.arange(len(keep))
    out_dir = C.SPL / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_users, usable, tr_n, days_info, nper = ([], {}, {}, {}, {})
    for u in users:
        z = Z[u]
        t = z['t']
        n = len(t)
        yk = kmap[z['y'].astype(int)].astype(np.int16)
        part = np.full(n, -1, np.int8)
        stream = np.full(n, -1, np.int8)
        s_idx = np.where(src[u] & (yk >= 0))[0]
        stream[s_idx] = 0
        per = np.floor((t[s_idx] - t[s_idx].min()) / PERIOD).astype(int)
        nper[u] = int(len(np.unique(per)))
        for pk in np.unique(per):
            sub = s_idx[per == pk]
            o, p = S2.split_contiguous(sub, t)
            dep = np.where(p == 2)[0]
            p[dep] = S2.assign_block(o[dep], cfg['block'])
            part[o] = p
        w_idx = np.where((z['dev'] == 1) & (yk >= 0))[0]
        pos = {float(t[i]): part[i] for i in s_idx}
        for i in w_idx:
            if float(t[i]) in pos and pos[float(t[i])] >= 0:
                part[i] = pos[float(t[i])]
                stream[i] = 1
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
        sc = src0 & (part == 3)
        days_info[u] = {int(d): int((sc & (day == d)).sum()) for d in np.unique(day[sc])}
    sm = dict(dataset=NAME, rule='Within-block split: 4-hour blocks per participant, 35/25/40 within each block', classes=[labels[c] for c in keep], labels_all=labels, keep_rule=f">=80% of participants have >={cfg['min_keep']} windows", all_users=users, eval_users=eval_users, usable=usable, targets=['watch'], train_windows=tr_n, class_counts={u: cnt[i].tolist() for i, u in enumerate(users)}, scoring_windows_per_day=days_info, periods=nper)
    C.atomic_json(out_dir / 'split_meta.json', sm)
    print(f"{NAME} within-block: retained classes {sm['classes']}; evaluation {len(eval_users)}/{len(users)} participants; median training windows {np.median(list(tr_n.values())):.0f}; median block count {np.median(list(nper.values())):.0f}", flush=True)
if __name__ == '__main__':
    run()
