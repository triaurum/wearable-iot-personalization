"""Focused checks for restored centralized training and kNN selection."""
from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RestoredTraining(unittest.TestCase):
    def test_centralized_checkpoint_retry_and_failure(self):
        module = load('central_training_check', 'src/iotj/baselines/train_central.py')
        X = np.arange(24, dtype=np.float32).reshape(8, 3) / 100
        y = np.arange(8, dtype=np.int64) % 2
        configuration = dict(net='tb', opt='sgd', lr=0.005, bs=4, epochs=2)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            checkpoint, output, status = folder / 'ckpt.pt', folder / 'G_sbn.pt', folder / 'training'
            with patch.object(module, 'CFG', configuration), \
                 patch.object(module.D, 'make_net', side_effect=lambda _: torch.nn.Linear(3, 2)), \
                 patch.object(module.D, 'evaluate', return_value={'acc': 50.0}):
                self.assertEqual(module.fit(0, X, y, checkpoint, output, status, device='cpu'), 0)
                expected = torch.load(output, weights_only=True)
                status.with_suffix('.done.json').unlink()
                output.unlink()
                self.assertEqual(module.fit(0, X, y, checkpoint, output, status, device='cpu'), 0)
                for name, value in torch.load(output, weights_only=True).items():
                    self.assertTrue(torch.equal(value, expected[name]))
                self.assertEqual(json.loads(status.with_suffix('.done.json').read_text())['cfg'], configuration)
                with self.assertRaises(ValueError):
                    module.fit(1, X, y, checkpoint, output, status, device='cpu')
                bad_status = folder / 'bad'
                with self.assertRaises(FloatingPointError):
                    module.fit(0, np.full_like(X, np.nan), y, folder / 'bad.pt', folder / 'bad_model.pt',
                               bad_status, device='cpu')
                self.assertFalse(bad_status.with_suffix('.done.json').exists())

    def test_knn_ties_and_missing_grid(self):
        module = load('knn_selection_check', 'src/iotj/knn/select_knn.py')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            directory = folder / 'gridA/v3/fed0'
            directory.mkdir(parents=True)
            keys = [module.gkey(k, t, weight) for weight in module.LS for k in module.KS for t in module.TS]
            for user in ('a', 'b'):
                row = dict(base='v3', seed=0, user=user, grid={key: [55.0, 50.0] for key in keys},
                           S=[50.0, 50.0], dbar=2.0)
                (directory / f'{user}.done.json').write_text(json.dumps(row))
            with patch.object(module, 'STORE', folder), patch.object(module, 'SELDIR', folder / 'selection'):
                selected = module.select_group('v3', 0, 2)
                self.assertEqual(selected['main'], [5, 0.5, 0.25])
                self.assertEqual(selected['pp'], {'a': 0.25, 'b': 0.25})
                self.assertTrue((folder / 'selection/v3_seed0.json').is_file())
                with self.assertRaises(RuntimeError):
                    module.select_group('v3', 0, 3)
                row['grid'].pop(keys[-1])
                (directory / 'b.done.json').write_text(json.dumps(row))
                with self.assertRaises(KeyError):
                    module.select_group('v3', 0, 2)


if __name__ == '__main__':
    unittest.main()
