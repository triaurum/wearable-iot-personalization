from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import sys
import time
from multiprocessing import Pool
from pathlib import Path
HERE = _REPO / 'src/iotj/extrasensory'
sys.path.insert(0, str(_REPO / 'src/iotj/candidates'))
import numpy as np
import a1_main as A1
import fin_core as FCo
SPL = Path(_iotj_path('processed/extrasensory_within_block/split/ExtraSensory'))
UNI = Path(_iotj_path('processed/unified/ExtraSensory'))
GAP = 3600
MIN_TUNE, MIN_TEST = (100, 50)
ORIG_CUT = A1.cut_masks
ORIG_EVAL = A1.eval_person
_tc = {}

def cut_time(user):
    if user not in _tc:
        s = np.load(SPL / f'{user}.npz')
        t = np.load(UNI / f'{user}.npz')['t']
        src = (s['stream'] == 0) & (s['yk'] >= 0)
        _tc[user] = float(np.median(t[src]))
    return _tc[user]

def cut_sp(ds, Zu, user):
    if ds != 'ExtraSensory':
        return ORIG_CUT(ds, Zu, user)
    tc = cut_time(user)
    m, e, l = (Zu['t_tr'] <= tc - GAP, Zu['t_enr'] <= tc - GAP, Zu['t_sc'] > tc)
    if m.sum() < MIN_TUNE or l.sum() < MIN_TEST:
        return None
    return (m, e, l)

def init():
    A1.cut_masks = cut_sp

def eval_sp(a):
    out = ORIG_EVAL(a)
    ds, base, seed, u, i, pop, tot, own, cfg, cfg_cut, al, al_cut, T = a
    Zu = FCo.Z(ds, base, seed, u)
    cm = A1.cut_masks(ds, Zu, u)
    if cm is None or not cfg_cut:
        return out
    W0, b0, K = (Zu['W'], Zu['b'], Zu['W'].shape[0])
    A = FCo.table(tot, own, pop)
    F, y, t = (Zu['F_tr'], Zu['y_tr'].astype(int), Zu['t_tr'])
    M = A1.fit_cells(F, y, t, W0, b0, pop, A, FCo.lseed(i), ds, K, cfg)
    Fv0 = Zu['F_vis_identity'] if Zu.has('F_vis_identity') else None
    out['ev']['same_late'] = A1.score(Zu['F_sc_identity'], Zu['t_sc'], Zu['y_sc'].astype(int), Fv0, Zu['t_vis'], cm[2], W0, b0, M, A, pop, al, T, ds, K, True, FCo.CELLS_CLOCK)
    return out

def main():
    args = sys.argv[1:]
    base = args[args.index('--base') + 1] if '--base' in args else 'Ssp'
    seeds = [int(x) for x in args[args.index('--seeds') + 1].split(',')] if '--seeds' in args else [0, 1, 2]
    nw = next((int(x) for x in args if x.isdigit() and (args.index(x) == 0 or args[args.index(x) - 1] not in ('--seeds', '--base'))), None)
    A1.OUT = _REPO / 'results/extrasensory/results' / ('a1' if base == 'Ssp' else f'a1_{base}')
    A1.OUT.mkdir(parents=True, exist_ok=True)
    init()
    A1.eval_person = eval_sp
    with Pool(A1.workers(nw), initializer=init) as pool:
        for s in seeds:
            A1.run_one(pool, 'ExtraSensory', base, s)
    if base == 'Ssp':
        FCo.write_json(_REPO / 'results/extrasensory/results/a1.done.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S')))
    return 0
if __name__ == '__main__':
    sys.exit(main())
