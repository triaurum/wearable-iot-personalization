"""Keep bounded workflow artifacts distinct and their masks aligned."""
from pathlib import Path
import os
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src/iotj/paaws')]
import paawsfl_common as PC


class PaawsTrial(unittest.TestCase):
    def test_saved_mask_follows_feature_rows_and_legacy_mask_is_validated(self):
        split = {'part': np.array([0, 1, 0, 0]), 'fed': np.array([True, False, False, True])}
        trial = {'F_tr': np.ones((2, 64)), 'fed_tr': np.array([False, True])}
        np.testing.assert_array_equal(PC.feature_fed_mask(trial, split), [False, True])
        full = {'F_tr': np.ones((3, 64))}
        np.testing.assert_array_equal(PC.feature_fed_mask(full, split), [True, False, True])
        with self.assertRaises(ValueError):
            PC.feature_fed_mask({'F_tr': np.ones((2, 64))}, split)
        with self.assertRaises(ValueError):
            PC.feature_fed_mask({'F_tr': np.ones((2, 64)), 'fed_tr': np.array([0, 1])}, split)

    def run_guard(self, script, *args):
        env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='')
        result = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'src/iotj/paaws' / script), *args],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        return result.stderr

    def test_training_caps_require_trial_mode(self):
        self.assertIn('require --trial', self.run_guard('paawsfl_train.py', 'fl', '0', '--trial-max-samples', '128'))

    def test_bounded_features_require_separate_output_and_explicit_model(self):
        self.assertIn('require --model and a separate --out',
                      self.run_guard('paawsfl_feat.py', '--trial-max-windows', '512', '--model', 'trial.pt'))


if __name__ == '__main__':
    unittest.main()
