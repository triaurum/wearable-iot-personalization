"""Regressions for the publisher's gzip labels and XYZ-only watch files."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/iotj/preprocessing'))
spec = importlib.util.spec_from_file_location('extrasensory_prep_check', ROOT / 'src/iotj/preprocessing/prep_v2.py')
PREP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PREP)


class ExtraSensoryRaw(unittest.TestCase):
    def test_timestamped_exports_keep_their_clock_and_xyz_requires_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'measurement.dat'
            path.write_text('1000 1 2 3\n1040 4 5 6\n', encoding='utf-8')
            np.testing.assert_array_equal(PREP.read_dat(path, sample_hz=25), [[1000, 1, 2, 3], [1040, 4, 5, 6]])
            path.write_text('1 2 3\nnan nan nan\n4 5 6\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                PREP.read_dat(path)
            np.testing.assert_allclose(PREP.read_dat(path, sample_hz=25), [[0, 1, 2, 3], [0.08, 4, 5, 6]])
            path.write_text('nan\n', encoding='utf-8')
            self.assertEqual(PREP.read_dat(path, sample_hz=25).shape, (0, 4))

    def test_public_raw_stage_accepts_original_gzip_labels_and_watch_xyz(self):
        with tempfile.TemporaryDirectory(prefix='extrasensory raw ') as folder:
            data = Path(folder)
            raw = data / 'raw/extrasensory'
            user, stamp = 'TEST-USER', 1444079161
            labels = raw / 'ExtraSensory.per_uuid_features_labels'
            labels.mkdir(parents=True)
            row = {key: 0 for key in PREP.ES_ACTS + PREP.ES_CTX}
            row.update(timestamp=stamp, **{'label:SITTING': 1})
            pd.DataFrame([row]).to_csv(labels / f'{user}.features_labels.csv.gz', index=False, compression='gzip')
            for kind in ('raw_acc', 'watch_acc'):
                directory = raw / f'ExtraSensory.raw_measurements.{kind}' / kind / user
                directory.mkdir(parents=True)
                xyz = np.tile([0.0, 0.0, 1000.0 if kind == 'watch_acc' else 9.80665], (500, 1))
                measurements = xyz if kind == 'watch_acc' else np.column_stack((np.arange(500) / 25, xyz))
                np.savetxt(directory / f'{stamp}.m_{kind}.dat', measurements)
            command = [sys.executable, '-X', 'utf8', str(ROOT / 'run.py'), '--data-root', str(data), 'script',
                       'src/iotj/preprocessing/prep_v2.py', 'ExtraSensory', '--workers', '1']
            env = dict(os.environ, PYTHONUTF8='1', CUDA_VISIBLE_DEVICES='')
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            unified = data / 'processed/unified/ExtraSensory'
            meta = json.loads((unified / 'meta.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['users'], {user: 2})
            with np.load(unified / f'{user}.npz') as windows:
                self.assertEqual(windows['X'].shape, (2, 250, 3))
                np.testing.assert_array_equal(windows['dev'], [0, 1])
                self.assertTrue(np.isfinite(windows['X']).all())
                np.testing.assert_allclose(windows['X'][:, :, 2], 1)


if __name__ == '__main__':
    unittest.main()
