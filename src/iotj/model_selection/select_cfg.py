from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
HERE = _REPO / 'src/iotj/model_selection'
STORE = Path(os.environ.get('SEL_STORE', _iotj_path('derived/sel')))
SELDIR = Path(os.environ.get('SEL_SELDIR', str(_REPO / 'results/model_selection/selection')))
METHODS, SNAPS, LRS = (['head', 'full'], (1, 3, 10), [0.001, 0.005, 0.02])
N_USERS = 150

def order(k):
    _, e, lr = k.split('|')
    return (int(e), float(lr))

def select_group(base, seed, n_users=N_USERS):
    d = STORE / 'gridA' / base / f'fed{seed}'
    rs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(d.glob('*.done.json'))]
    if len(rs) != n_users or len({row['user'] for row in rs}) != n_users:
        raise RuntimeError(f'{base} seed {seed} requires {n_users} unique enrollment results')
    if any(row['base'] != base or row['seed'] != seed for row in rs):
        raise ValueError('Enrollment grid contains a different model or seed')
    bad = {k for r in rs for k in r['failed']}
    out = dict(base=base, seed=seed, n_users=len(rs), failed_settings=sorted(bad), table={}, pp={})
    for m in METHODS:
        keys = sorted([f'{m}|{e}|{lr}' for e in SNAPS for lr in LRS if f'{m}|{e}|{lr}' not in bad], key=order)
        tab = {k: dict(acc=float(np.mean([r['grid'][k][0] for r in rs])), bacc=float(np.mean([r['grid'][k][1] for r in rs]))) for k in keys}
        if not keys or not np.isfinite([[v['acc'], v['bacc']] for v in tab.values()]).all():
            raise ValueError(f'No complete finite enrollment grid for {m}')
        best = max((tab[k]['acc'] for k in keys))
        pick = [k for k in keys if tab[k]['acc'] == best][0]
        out['table'][m] = tab
        out[m] = list(order(pick))
        for r in rs:
            b = max((r['grid'][k][0] for k in keys))
            out['pp'].setdefault(r['user'], {})[m] = list(order([k for k in keys if r['grid'][k][0] == b][0]))
    out['S_enr'] = dict(acc=float(np.mean([r['S'][0] for r in rs])), bacc=float(np.mean([r['S'][1] for r in rs])))
    if base == 'v3':
        rep = {}
        for k in rs[0]['repro']:
            v = [r['repro'][k] for r in rs]
            rep[k] = None if any((x is None for x in v)) else float(np.mean(v))
        out['repro'] = rep
        out['repro_ok'] = all((v is not None and v <= 0.01 for v in rep.values()))
    out['selected_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    ok = base != 'v3' or out['repro_ok']
    dst = SELDIR / (f'{base}_seed{seed}.json' if ok else f'{base}_seed{seed}.blocked.json')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, dst)
    return out
def base_is_blocked(result):
    return result['base'] == 'v3' and not result['repro_ok']


if __name__ == '__main__':
    r = select_group(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else N_USERS)
    print({m: r[m] for m in METHODS}, r.get('repro'))
    sys.exit(1 if base_is_blocked(r) else 0)
