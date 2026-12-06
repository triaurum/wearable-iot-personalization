"""Reuse archived user-bootstrap intervals; no fitting, inference or resampling."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent
SPECS = [
    ('C24', 'ffy', 'all', 'identity', 'all', 'rot60'),
    ('C24', 'ffy', 'all', 'identity_late', 'cut', 'identity'),
    ('PA', 'fl', 'all', 'RightWrist_0', 'all', 'RightWrist_1'),
    ('PA', 'ffl', 'all', 'RightWrist_0', 'all', 'RightWrist_1'),
]

def canonicalize(existing, summary):
    data = deepcopy(existing)
    log = []
    def replace(entry, source, target, source_key):
        assert abs(entry['v'] - source['v']) < 1e-10, target
        old = list(entry['ci'])
        entry['ci'] = list(source['ci'])
        assert entry['ci'][0] <= entry['v'] <= entry['ci'][1]
        log.append(dict(target=target, source=source_key, mean=entry['v'],
                        old_ci=old, new_ci=entry['ci'],
                        rounded_endpoints_changed=[round(x, 1) for x in old] !=
                        [round(x, 1) for x in entry['ci']]))
    for i, (ds, base, p0, n0, p1, n1) in enumerate(SPECS):
        for role, phase, name in [('before', p0, n0), ('after', p1, n1)]:
            hits = [(j, r) for j, r in enumerate(summary['user_seed_mean'])
                    if (r['ds'], r['base'], r['phase'], r['condition']) == (ds, base, phase, name)]
            assert len(hits) == 1
            j, r = hits[0]
            assert r['n'] == data['benefit'][i]['n']
            replace(data['benefit'][i][role], r['pairs']['P-S'],
                    f'benefit/{i}/{role}', f'user_seed_mean/{j}/pairs/P-S')
        hits = [(j, r) for j, r in enumerate(summary['changes'])
                if (r['ds'], r['base'], r['seed'], r['before'], r['after']) ==
                (ds, base, 'mean', n0, n1)]
        assert len(hits) == 1
        j, r = hits[0]
        assert r['n'] == data['benefit'][i]['n']
        for group, field, key in [('benefit', 'drop', 'benefit_decrease'),
                                  ('shares', 'habit', 'habit_change'),
                                  ('shares', 'appearance', 'appearance_change')]:
            replace(data[group][i][field], r[key], f'{group}/{i}/{field}', f'changes/{j}/{key}')
    return data, log

