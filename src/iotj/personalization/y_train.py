"""Train centralized CAPTURE-24 references excluding each evaluation fold."""
from __future__ import annotations

import argparse
import sys

from iotj_paths import REPO_ROOT
import mv_common as M

sys.path.insert(0, str(REPO_ROOT / 'src/iotj/baselines'))
from train_central import fit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int)
    parser.add_argument('fold', type=int, choices=range(M.NFOLD))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    X, y = M.load_train_except(set(M.folds()[args.fold]))
    directory = M.STORE / f'y/models/seed{args.seed}/fold{args.fold}'
    return fit(args.seed, X, y, directory / 'ckpt.pt', directory / 'G_sbn.pt',
               M.RES / f'y/y_s{args.seed}_f{args.fold}', device=args.device, evaluate_every=10)


if __name__ == '__main__':
    sys.exit(main())
