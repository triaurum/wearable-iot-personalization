"""Report differences from published values without stopping a new training run."""
import json
import os
from pathlib import Path
import sys

import numpy as np


class ReferenceChecks:
    def __init__(self, strict=None):
        self.strict = (
            '--strict-reference' in sys.argv[1:]
            or os.environ.get('IOTJ_STRICT_REFERENCE') == '1'
        ) if strict is None else strict
        self.records = []

    def check(self, name, observed, reference, atol=1e-10, decimals=None):
        actual = np.asarray(observed, dtype=float)
        expected = np.asarray(reference, dtype=float)
        assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
        assert np.isfinite(actual).all() and np.isfinite(expected).all(), name
        compared = np.round(actual, decimals) if decimals is not None else actual
        matches = bool(np.allclose(compared, expected, rtol=0, atol=atol))
        self.records.append(dict(
            name=name,
            observed=actual.tolist(),
            published_reference=expected.tolist(),
            difference=(actual - expected).tolist(),
            absolute_tolerance=atol,
            comparison_decimal_places=decimals,
            matches_reference=matches,
        ))
        return matches

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            mode='strict-reference' if self.strict else 'report',
            all_match=all(row['matches_reference'] for row in self.records),
            comparisons=self.records,
        )
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(tmp, path)
        self.enforce(self.records)
        return payload

    def enforce(self, records):
        if self.strict:
            failed = [row['name'] for row in records if not row['matches_reference']]
            assert not failed, f'Published reference differs: {failed}'
