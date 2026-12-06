"""Regression checks for fresh-run reference reports and shared input paths."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'revision_reference_checks', ROOT / 'src/iotj/revision/reference_checks.py')
REFERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REFERENCE)


class RevisionInvariants(unittest.TestCase):
    def test_r23_summary_uses_current_method_results_after_training_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            current = Path(folder)
            a1 = current / 'results/candidates/results/a1'
            wrist = current / 'results/revision/wrist'
            (wrist / 'r23_units').mkdir(parents=True)
            a1.mkdir(parents=True)
            method_rows = [dict(seed=s, benefit_before=10.0, benefit_after=4.0,
                                decrease=6.0, ci_lower=5.0, ci_upper=7.0) for s in range(3)]
            table = current / 'results/table_vi'
            table.mkdir()
            (table / 'summary.json').write_text(json.dumps(dict(methods={
                key: dict(seeds=method_rows) for key in ('head', 'knn', 'full')})))
            for seed in range(3):
                (a1 / f'CAPTURE-24__Sa__{seed}.json').write_text(json.dumps(dict(cells=['S', 'P'])))
                scores = np.zeros((150, 2, 1, 1))
                scores[:, 0] = 60
                scores[:, 1] = 70
                np.savez(a1 / f'CAPTURE-24__Sa__{seed}.npz', users=np.arange(150),
                         orig__m=scores, rot60__m=scores - 1)
                values = {key: [value] * 150 for key, value in dict(
                    g_before=60, g_after=50, p_before=70, p_after=55,
                    g_before_bal=50, g_after_bal=40, p_before_bal=60, p_after_bal=45,
                    s_common_before=60, s_common_after=50).items()}
                for algo in ('Ditto', 'FedROD'):
                    (wrist / 'r23_units' / f'{algo}_seed{seed}.json').write_text(json.dumps(
                        dict(values, fingerprint='synthetic', max_p001_personal_logit_diff=0)))
            command = (
                'import sys; from pathlib import Path; '
                'sys.path.insert(0, sys.argv[1]); import r23_global as R; '
                'R.ROOT=Path(sys.argv[2]); R.HERE=R.ROOT/"results/revision/wrist"; '
                'R.summarize_r23("synthetic")'
            )
            env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                       IOTJ_STRICT_REFERENCE='0')
            result = subprocess.run([sys.executable, '-c', command,
                                     str(ROOT / 'src/iotj/revision/wrist'), str(current)],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((wrist / 'r23_results.json').read_text())
            self.assertEqual(summary['FedAvg_Sa_head_ft']['global_before_mean'], 60)
            self.assertEqual(summary['common_S_own_global_methods'][
                'kNN-Per (own global = S)']['benefit_before_mean'], 10)
            self.assertTrue(any(not row['matches_reference'] for row in summary['reference_comparisons']))

    def test_reference_drift_is_reported_and_strict_mode_rejects_it(self):
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / 'reference.json'
            checks = REFERENCE.ReferenceChecks(strict=False)
            checks.check('benefit', 5.00000001, 5.0)
            checks.write(report)
            saved = json.loads(report.read_text())
            self.assertFalse(saved['all_match'])
            self.assertAlmostEqual(saved['comparisons'][0]['difference'], 1e-8)
            checks.strict = True
            with self.assertRaisesRegex(AssertionError, 'benefit'):
                checks.write(report)
            self.assertTrue(report.is_file())
        with self.assertRaises(AssertionError):
            REFERENCE.ReferenceChecks(strict=False).check('bad_input', float('nan'), 5.0)

    def test_within_block_conversion_reads_shared_unified_and_can_run_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            unified = data / 'processed/unified/ExtraSensory'
            split = data / 'processed/extrasensory_within_block/split/ExtraSensory'
            unified.mkdir(parents=True)
            split.mkdir(parents=True)
            n = 8
            np.savez(unified / 'synthetic.npz', X=np.zeros((n, 250, 3), np.float32),
                     t=np.arange(n) * 60, y=np.arange(n) % 2)
            np.savez(split / 'synthetic.npz', yk=np.arange(n) % 2,
                     stream=np.zeros(n, np.int8), part=[0, 0, 0, 0, 1, 1, 3, 3])
            (split / 'split_meta.json').write_text(json.dumps(dict(
                all_users=['synthetic'], eval_users=['synthetic'], classes=['a', 'b'])))
            env = dict(os.environ, IOTJ_DATA_ROOT=str(data), PYTHONPATH=str(ROOT),
                       PYTHONDONTWRITEBYTECODE='1')
            script = ROOT / 'src/iotj/extrasensory/to_pfl_essp.py'
            for _ in range(2):
                result = subprocess.run([sys.executable, str(script)], env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((data / 'processed/extrasensory_within_block/unified').exists())
            clients = json.loads((data / 'clients/TB_ESsp/clients.json').read_text())
            self.assertEqual(clients['num_clients'], 1)
            self.assertEqual(clients['clients'][0]['n_train'], 4)
            with np.load(data / 'clients/TB_ESsp/train/0.npz', allow_pickle=True) as train:
                self.assertEqual(train['data'].item()['x'].shape, (4, 3, 1, 250))


if __name__ == '__main__':
    unittest.main()
