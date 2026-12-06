from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import sys, hashlib, json, zipfile
from pathlib import Path
import run as R
H = R.H

def digest(path, fields):
    h = hashlib.sha256()
    if fields is None:
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1024 * 1024), b''):
                h.update(b)
    else:
        with zipfile.ZipFile(path) as z:
            for k in fields:
                h.update(k.encode())
                with z.open(k + '.npy') as f:
                    for b in iter(lambda: f.read(1024 * 1024), b''):
                        h.update(b)
    return h.hexdigest()

def build():
    paths = {}

    def add(p, fields=None):
        paths[str(Path(p).resolve())] = fields
    for kind, ds, base, s, u, i in R.tasks():
        p = R.C.folder(ds, base, s) / f'{u}.npz'
        with zipfile.ZipFile(p) as z:
            available = {x[:-4] for x in z.namelist() if x.endswith('.npy')}
        fields = [k for k in ('W', 'b', 'F_tr', 'y_tr', 't_tr', 't_enr', 'y_enr', 't_vis', 'F_sc_identity', 'F_sc', 'y_sc', 't_sc', 'F_w', 't_w', 'y_w') if k in available]
        add(p, fields)
        add(R.cfgpath(ds, base, s))
        add(R.cfgpath(ds, base, s).with_name(f'{ds}__{base}__{s}.npz'))
        if ds == 'CAPTURE-24':
            add(R.C.SPL / ds / f'{u}.npz', ['stream'])
            add(R.C.UNI / ds / f'{u}.npz', ['t'])
            if 't_enr' not in available:
                add(R.C.C24_ENR / f'{u}.npz', ['t__enr', 'y__enr'])
    for folder in ('sensing', 'paaws'):
        for p in (_REPO / 'results' / folder / 'results/units').glob('*.npz'):
            add(p)
    for name in ('cf_unified.json', 'cf_unified_ffy.json'):
        p = _REPO / 'results/candidates/results' / name
        if p.exists():
            add(p)
    for base in ('v3', 'ffy', 'ra_v3'):
        for s in range(3):
            p = R.cfgpath('CAPTURE-24', base, s)
            if p.exists():
                add(p)
    for cand in (_REPO / 'results/paaws/win_summary.json', _REPO / 'src/iotj/paaws/win_summary.json'):
        if cand.exists():
            add(cand)
            break
    rq3_p = _REPO / 'results/decision/results/rq3.json'
    if rq3_p.exists():
        add(rq3_p)
    p = Path(_iotj_path('processed/split/PAAWSFL/split_meta.json'))
    add(p)
    for u in R.read(p)['eval_users']:
        add(Path(_iotj_path('processed/unified/PAAWSFL')) / f'{u}.npz', ['t', 'y'])
    add(R.C.PDS / 'clients.json')
    rows = [dict(path=p, fields=f, sha256=digest(p, f)) for p, f in sorted(paths.items())]
    R.save(_REPO / 'results/standardization/inputs.json', rows)
    print('Input manifest saved', len(rows), flush=True)

def verify():
    manifest = _REPO / 'results/standardization/inputs.json'
    if not manifest.exists():
        build()
    for r in R.read(manifest):
        assert digest(r['path'], r['fields']) == r['sha256'], r['path']
if __name__ == '__main__':
    build()
