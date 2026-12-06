from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import sys
from pathlib import Path
import numpy as np
import mv_common as M
from mv_common import D


def main(ck, f, out, export, seed=0):
    import torch
    import ccvr as CV
    from fed_unit2 import load_global, set_stats
    cl = M.clients_except(set(M.folds()[f]))
    expected = len(M.clients_except(())) - len(M.folds()[f])
    if len(cl) != expected:
        raise RuntimeError(f'Fold {f}: unexpected client count {len(cl)} (expected {expected})')
    _, net = load_global(ck)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    r = dict(ckpt=str(ck), fold=f, a=D.evaluate(net, dev))
    set_stats(net, np.concatenate([x for x, _ in cl]))
    r['b'] = D.evaluate(net, dev)
    stats = [CV.client_stats(net.base, x, y, D.K, dev=dev) for x, y in cl]
    net.head.load_state_dict(CV.refit_last(net.head, stats, seed=seed, dev=dev).state_dict())
    r['e'] = D.evaluate(net, dev)
    r['finished'] = M.now()
    Path(export).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(export).with_suffix('.tmp')
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp)
    os.replace(tmp, export)
    M.write_json(out, r)
    print(f"Fold {f}: kappa a {r['a']['kappa']:.3f} b {r['b']['kappa']:.3f} e {r['e']['kappa']:.3f}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 0))
