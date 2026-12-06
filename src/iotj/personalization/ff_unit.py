from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import os
import subprocess
import sys
import mv_common as M
from mv_common import D, G
import fl_seg as FS

def prep(f):
    dst = D.PFL_DS.parent / f'TB_C24v2_mvf{f}'
    if (dst / 'clients.json').exists():
        return (dst.name, json.loads((dst / 'clients.json').read_text(encoding='utf-8'))['num_clients'])
    meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
    excl = set(M.folds()[f])
    keep = [c for c in meta['clients'] if c['user'] not in excl]
    for sub in ('train', 'test'):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    new = []
    for i, c in enumerate(keep):
        for sub in ('train', 'test'):
            t = dst / sub / f'{i}.npz'
            if not t.exists():
                os.link(D.PFL_DS / sub / f"{c['cid']}.npz", t)
        new.append(dict(c, cid=i, orig_cid=c['cid']))
    out = dict(meta, clients=new, num_clients=len(new), left_out=sorted(excl))
    tmp = dst / 'clients.tmp'
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, dst / 'clients.json')
    return (dst.name, len(new))

def main(f, seed=0):
    nm = f'f{f}' if seed == 0 else f's{seed}f{f}'
    done = M.RES / 'ff' / f'{nm}.done.json'
    if done.exists():
        return 0
    data, nc = prep(f)
    meta = json.loads((D.PFL_DS / 'clients.json').read_text(encoding='utf-8'))
    expected_nc = len(meta['clients']) - len(M.folds()[f])
    if nc != expected_nc:
        raise RuntimeError(f'Fold {f}: client count {nc}, expected {expected_nc}')
    ck = FS.train(data, D.K, nc, M.STORE / 'ff' / 'train' / nm, f'ff{nm}', seed, M.RES / 'ff' / f'{nm}.progress.json')
    if ck is None:
        return 1
    export = M.STORE / 'ff' / 'models' / f'fold{f}' / 'G_sbn.pt' if seed == 0 else M.STORE / 'ff' / 'models' / f'seed{seed}' / f'fold{f}' / 'G_sbn.pt'
    pj = M.STORE / 'ff' / 'train' / nm / 'post.json'
    if not pj.exists() or not export.exists():
        q = subprocess.run([G.PYTHON, '-X', 'utf8', '-u', str(M.HERE / 'ff_post.py'), str(ck), str(f), str(pj), str(export), str(seed)], env=dict(os.environ, PYTHONIOENCODING='utf-8'), cwd=str(M.HERE), creationflags=G.NOWIN)
        if q.returncode or not pj.exists():
            print(f'Fold {f} post-processing failed (exit code {q.returncode})', flush=True)
            return 1
    r = M.read_json(pj)
    M.write_json(done, dict(fold=f, seed=seed, final=r['e'], a=r['a'], b=r['b'], finished=M.now()))
    return 0
if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0))
