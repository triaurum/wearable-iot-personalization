from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import argparse
import os
import sys
import time
import traceback
import numpy as np
import torch
import fin_gpu as Gp
from fin_gpu import C, EM, FC, IV, SCRIPTED, SEEDS

def items(group, datasets=None):
    out = []
    if group == 'main':
        for ds in ['ExtraSensory'] + SCRIPTED:
            if datasets and ds not in datasets:
                continue
            for base in ('S', 'Sa'):
                for s in SEEDS:
                    out += [(ds, base, s, u) for u in Gp.users_of(ds)]
        if not datasets or 'CAPTURE-24' in datasets:
            for s in SEEDS:
                out += [('CAPTURE-24', 'Sa', s, u) for u in Gp.users_of('CAPTURE-24')]
    elif group == 'sc':
        for s in SEEDS:
            out += [('ExtraSensory', 'Sc', s, u) for u in Gp.users_of('ExtraSensory')]
    elif group == 'babu':
        for ds in ('CAPTURE-24', 'ExtraSensory'):
            if datasets and ds not in datasets:
                continue
            for s in SEEDS:
                out += [(ds, 'babu', s, u) for u in Gp.users_of(ds)]
    return out
_net = {}

def net(ds, base, s):
    k = (ds, base, s)
    if k not in _net:
        _net.clear()
        _net[k] = EM._net(Gp.model_state(ds, base, s), Gp.ncl(ds))
    return _net[k]

def check_S(ds, s, u, zsc):
    Zi = np.load(Gp.INF_ES(s) / f'{u}.npz' if ds == 'ExtraSensory' else Gp.INF_SC(s, ds) / f'{u}.npz')
    ref = Zi['S__sc_src__identity']
    bad = float((zsc.argmax(1) != ref.argmax(1)).mean())
    if bad > 0.001:
        raise ValueError(f'{ds} {s} {u} S predictions differ from archived inference cache {bad:.4f}')

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('group')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--datasets', default='', help='optional comma-separated dataset filter')
    ap.add_argument('--bases', default='', help='optional comma-separated model filter')
    ap.add_argument('--seeds', default='', help='optional comma-separated seed filter')
    a = ap.parse_args(argv)
    torch.set_num_threads(3)
    EM.DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = False
    n = failed = skipped_done = 0
    for ds, base, s, u in items(a.group, set(a.datasets.split(',')) if a.datasets else None):
        if a.datasets and ds not in a.datasets.split(','):
            continue
        if a.bases and base not in a.bases.split(','):
            continue
        if a.seeds and s not in [int(x) for x in a.seeds.split(',')]:
            continue
        d = FC / ds / base / f'fed{s}'
        if (d / f'{u}.done.json').exists() and (d / f'{u}.npz').exists():
            skipped_done += 1
            continue
        if not IV.claim(d, u):
            continue
        try:
            arrays, zsc = Gp.fc_arrays(net(ds, base, s), ds, u)
            if base == 'S':
                check_S(ds, s, u, zsc)
            tmp = d / f'{u}.tmp.npz'
            np.savez(tmp, **arrays)
            os.replace(tmp, d / f'{u}.npz')
            C.atomic_json(d / f'{u}.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
            n += 1
        except Exception as exc:
            failed += 1
            traceback.print_exc()
            C.atomic_json(Gp.FINAL / 'failures' / f'b0_{ds}_{base}_{s}_{u}.json', dict(error=repr(exc), pid=os.getpid()))
        finally:
            try:
                os.remove(d / f'{u}.lock')
            except OSError:
                pass
        if a.limit and n >= a.limit:
            break
    print(f'pid {os.getpid()} done {n} failed {failed}', flush=True)
    return 1 if (failed or (n == 0 and skipped_done == 0)) else 0
if __name__ == '__main__':
    sys.exit(main())
