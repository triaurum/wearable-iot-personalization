"""Regression checks for fresh-result Table VI export."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("export_table_vi", ROOT / "scripts/export_table_vi.py")
VI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VI)


class TableVIExportTests(unittest.TestCase):
    def build_run(self, root, n_users=150, seeds=None):
        results, data = root / "results", root / "data"
        users = [f"user{i:03d}" for i in range(n_users)]
        a1 = results / "candidates/results/a1"
        decomp = results / "decomposition/units"
        a1.mkdir(parents=True)
        decomp.mkdir(parents=True)
        labels = np.array([0, 1], dtype=np.int16)
        before = np.array([[2., 0.], [2., 0.]])
        after = np.array([[0., 2.], [2., 0.]])
        predictions = dict(y__sc_src=labels, t__sc_src=np.array([0., 10.]), y__enr=labels)
        for prefix in ["pers", "knn", "full"]:
            predictions[prefix + "__sc_src__identity"] = before
            predictions.update({prefix + "__sc_src__" + axis: after for axis in VI.ROTATIONS})
        for ep in (1, 3, 10):
            for lr in (0.001, 0.005, 0.02):
                prefix = f"z_{ep}_{lr}"
                predictions[prefix + "__enr__identity"] = before
                predictions[prefix + "__sc_src__identity"] = before
                predictions.update({prefix + "__sc_src__" + axis: after for axis in VI.ROTATIONS})
        # Enrollment alone favors (3, 0.005). Another configuration could have
        # arbitrarily good scoring accuracy without changing that selection.
        predictions["z_3_0.005__enr__identity"] = np.array([[2., 0.], [0., 2.]])
        template = root / "predictions.npz"
        np.savez(template, **predictions)
        for seed in VI.SEEDS if seeds is None else seeds:
            metrics = np.zeros((len(users), 2, 5, 3))
            metrics[:, 0, 0, 0], metrics[:, 1, 0, 0] = 50 + seed, 45 + seed
            metrics[:, 0, 4, 0], metrics[:, 1, 4, 0] = 70 + seed, 60 + seed
            np.savez(decomp / f"C24__v3__{seed}__all.npz", users=users,
                     names=["identity", "rot60"], cells=["S", "G", "Sh", "Sah", "P"], m=metrics)
            for base in [base for base, _ in VI.GLOBALS] + ["babu"]:
                path = a1 / f"CAPTURE-24__{base}__{seed}"
                path.with_suffix(".json").write_text(json.dumps(dict(cells=["S", "G", "Sh", "Sah", "P"])))
                np.savez(path.with_suffix(".npz"), users=users,
                         orig__m=metrics[:, 0, :, None, :].repeat(3, axis=2),
                         rot60__m=metrics[:, 1, :, None, :].repeat(3, axis=2))
            folders = {data / "derived/infer/fedavg" / f"fed{seed}/CAPTURE-24"}
            for method, _ in VI.METHODS:
                if method not in ("head", "babu_head"):
                    folders.add(VI.method_path(data, method, seed, (3, 0.005))[0])
            for folder in folders:
                folder.mkdir(parents=True, exist_ok=True)
                local_template = folder / "template.npz"
                shutil.copyfile(template, local_template)
                for user in users:
                    os.link(local_template, folder / f"{user}.npz")
        return results, data, users

    def test_complete_run_uses_computed_values_and_enrollment_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, data, _ = self.build_run(root)
            output = results / "table_vi"
            payload = VI.export(results, data, output, workers=2)
            self.assertEqual(payload["status"], "complete")
            self.assertEqual(payload["participants"], 150)
            self.assertEqual(payload["seeds"], [0, 1, 2])
            self.assertEqual(len(payload["methods"]), 13)
            self.assertEqual(len(payload["globals"]), 6)
            self.assertEqual(payload["methods"]["head"]["summary"]["benefit_before"]["mean"], 20.)
            self.assertEqual(payload["methods"]["knn"]["summary"]["benefit_before"]["mean"], -1.)
            self.assertEqual(payload["methods"]["knn"]["summary"]["decrease"]["mean"], 45.)
            self.assertEqual(payload["selection"]["0"]["setting"], [3, 0.005])
            self.assertIn("+20.0", (output / "methods.tex").read_text())
            self.assertEqual(len((output / "seed_metrics.csv").read_text().splitlines()), 58)

    def test_missing_run_does_not_use_bundled_reference_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, "Missing computed input"):
                VI.export(root / "results", root / "data", root / "output")
            self.assertFalse((root / "output").exists())

    def test_explicit_trial_accepts_only_the_requested_real_cohort_and_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, data, users = self.build_run(root, n_users=1, seeds=[0])
            with self.assertRaisesRegex(ValueError, "explicit trial mode"):
                VI.export(results, data, root / "rejected", seeds=[0], users=users)
            with self.assertRaisesRegex(ValueError, "explicit seeds and users"):
                VI.export(results, data, root / "rejected", trial=True)
            with self.assertRaisesRegex(ValueError, "formal results-root/table_vi"):
                VI.export(results, data, results / "table_vi", trial=True,
                          seeds=[0], users=users, babu_settings=[(1, .005)])
            with self.assertRaisesRegex(FileNotFoundError, "Missing computed input"):
                VI.export(results, data, root / "rejected")
            result = VI.export(results, data, root / "trial", workers=1, trial=True,
                               seeds=[0], users=users, babu_settings=[(1, .005)])
            self.assertEqual(result["status"], "trial_complete")
            self.assertEqual(result["participants"], 1)
            self.assertEqual(result["seeds"], [0])
            self.assertIsNone(result["paired_interval"])
            self.assertEqual(len(result["methods"]), 13)
            self.assertEqual(len(result["globals"]), 6)
            self.assertEqual(len(result["selection"]["0"]["grid"]), 1)
            self.assertEqual(len((root / "trial/seed_metrics.csv").read_text().splitlines()), 20)
            self.assertIn("not paper estimates", (root / "trial/table-06ab.tex").read_text())

    def test_mismatched_windows_and_nonfinite_logits_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, data, users = self.build_run(root)
            folder, _ = VI.method_path(data, "knn", 0)
            path = folder / f"{users[0]}.npz"
            path.unlink()
            np.savez(path, y__sc_src=np.array([1, 0]), t__sc_src=np.array([0., 10.]))
            with self.assertRaisesRegex(ValueError, "Scoring windows differ"):
                VI.logits_metrics(data, "knn", 0, users[:1], 1)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                VI.accuracy(np.array([[np.nan, 0.]]), np.array([0]), "bad logits")
            with self.assertRaisesRegex(ValueError, "Participant set differs"):
                VI.user_order(["same", "same"], ["same", "other"], "duplicate users")


if __name__ == "__main__":
    unittest.main()
