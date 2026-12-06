"""Workflow ordering, reference-free inputs and failure reporting regressions."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Workflow(unittest.TestCase):
    def test_full_plan_has_ordered_dependencies_and_real_sources(self):
        module = load("reproduction_plan", "scripts/reproduce.py")
        steps = module.build_plan(2)
        for step in steps:
            self.assertTrue((ROOT / step["script"]).is_file(), step)
        order = [module.STAGES.index(s["stage"]) for s in steps]
        self.assertEqual(order, sorted(order))
        def index(target, marker):
            return next(i for i, s in enumerate(steps) if s["script"].endswith(target) and marker in s["arguments"])
        self.assertLess(index("knn_worker.py", "A"), index("select_knn.py", "v3"))
        self.assertLess(index("select_knn.py", "v3"), index("knn_worker.py", "B"))
        self.assertLess(index("export_table_vi.py", "--workers"), index("run.py", "wrist"))
        self.assertLess(index("export_reproduction.py", "--prepare"), index("run.py", "computed"))

    def test_failure_stops_and_records_pending_steps(self):
        module = load("reproduction_failure", "scripts/reproduce.py")
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp)
            target = stage / "dummy.py"
            target.write_text("pass\n")
            steps = [dict(stage="export", script="dummy.py", arguments=[], environment={}) for _ in range(2)]
            with patch.object(module, "ROOT", stage), patch.object(module, "build_plan", return_value=steps), \
                    patch.object(module.subprocess, "run", return_value=SimpleNamespace(returncode=7)) as run:
                with self.assertRaises(SystemExit) as caught:
                    module.main(["--from-stage", "export"])
            self.assertEqual(caught.exception.code, 7)
            self.assertEqual(run.call_count, 1)
            state = json.loads((stage / "results/reproduction/status.json").read_text())
            self.assertFalse(state["complete"])
            self.assertEqual([s["state"] for s in state["steps"]], ["failed", "waiting"])

    def test_paaaws_calibration_caps_and_candidate_prior_pools(self):
        module = load("runtime_priors", "scripts/build_priors.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "clients"
            (folder / "train").mkdir(parents=True)
            (root / "processed/split/PAAWSFL").mkdir(parents=True)
            clients = [dict(cid=0, user="synthetic", eval=True)]
            (folder / "clients.json").write_text(json.dumps(dict(clients=clients, num_classes=2)))
            np.savez(folder / "train/0.npz", data={"y": np.array([0, 1])})
            np.savez(root / "processed/split/PAAWSFL/synthetic.npz",
                     yk=np.array([0, 0, 0, 1]), part=np.zeros(4, dtype=int))
            with patch.object(module, "DATA_ROOT", root):
                record = module.build_record("PAAWSFL", "fl", 0, folder)
            self.assertEqual(record["fitting_counts"], [1, 1])
            self.assertEqual(record["reference_counts"], [3, 1])
            np.testing.assert_allclose(record["used_prior"], [2/3, 1/3])


if __name__ == "__main__":
    unittest.main()
