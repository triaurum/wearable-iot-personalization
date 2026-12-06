"""Select kNN-Per settings on enrollment windows with the original tie order."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from iotj_paths import DATA_ROOT, REPO_ROOT

STORE = Path(os.environ.get('KNN_STORE', str(DATA_ROOT / 'derived/knn')))
SELDIR = Path(os.environ.get('KNN_SELDIR', str(REPO_ROOT / 'results/knn/selection')))
KS, TS, LS = [5, 10, 20, 50], [0.5, 1.0, 2.0], [0.25, 0.5, 0.75, 1.0]


def gkey(k, temperature, weight):
    return f'{k}|{temperature}|{weight}'


def select_group(base, seed, n_users=150):
    directory = STORE / 'gridA' / base / f'fed{seed}'
    rows = [json.loads(path.read_text(encoding='utf-8')) for path in sorted(directory.glob('*.done.json'))]
    users = [row['user'] for row in rows]
    if len(rows) != n_users or len(set(users)) != n_users:
        raise RuntimeError(f'{base} seed {seed} requires {n_users} unique enrollment results, found {len(rows)}')
    if any(row['base'] != base or row['seed'] != seed for row in rows):
        raise ValueError('kNN enrollment results contain a different model or seed')
    order = [(weight, k, temperature) for weight in LS for k in KS for temperature in TS]
    keys = [gkey(k, temperature, weight) for weight, k, temperature in order]
    values = np.array([[row['grid'][key] for key in keys] for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite kNN enrollment grid')
    means = values.mean(axis=0)
    table = {key: dict(acc=float(value[0]), bacc=float(value[1])) for key, value in zip(keys, means)}
    weight, k, temperature = order[int(np.argmax(means[:, 0]))]
    personal_weights = {}
    for row in rows:
        scores = [row['grid'][gkey(k, temperature, value)][0] for value in LS]
        personal_weights[row['user']] = LS[int(np.argmax(scores))]
    result = dict(base=base, seed=seed, n_users=n_users, main=[k, temperature, weight],
                  pp=personal_weights, table=table,
                  S_enr=dict(acc=float(np.mean([row['S'][0] for row in rows])),
                             bacc=float(np.mean([row['S'][1] for row in rows]))),
                  dbar_median=float(np.median([row['dbar'] for row in rows])),
                  selected_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    destination = SELDIR / f'{base}_seed{seed}.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, destination)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', choices=('v3', 'central'))
    parser.add_argument('seed', type=int)
    parser.add_argument('n_users', type=int, nargs='?', default=150)
    args = parser.parse_args(argv)
    result = select_group(args.base, args.seed, args.n_users)
    print(result['main'], result['S_enr'])


if __name__ == '__main__':
    main()
