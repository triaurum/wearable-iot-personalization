"""Run raw PAAWS conversion through the public CLI in an empty output checkout."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ColdRawConversion(unittest.TestCase):
    def test_raw_zip_conversion_creates_status_and_is_repeatable(self):
        with tempfile.TemporaryDirectory(prefix="cold raw checkout ") as temp:
            checkout = Path(temp)
            for name in ("run.py", "iotj_paths.py", "src/iotj/paaws/paawsfl_raw.py"):
                target = checkout / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            header = ["Data at 80 Hz", "Start Time 00:00:00", "Start Date 01/01/2020",
                      "Serial Number: SYNTHETIC", "", "", "", "", "", ""]
            samples = np.stack([np.sin(np.arange(160) / 9), np.cos(np.arange(160) / 7),
                                np.ones(160)], axis=1)
            csv = "\n".join(header) + "\nX,Y,Z\n"
            csv += "\n".join(",".join(map(str, row)) for row in samples) + "\n"
            archive = checkout / "FreeLiving.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("PAAWS_FreeLiving/DS_1/accel/DS_1-Free-LeftWrist.csv", csv)
            command = [sys.executable, "-X", "utf8", "run.py", "script",
                       "src/iotj/paaws/paawsfl_raw.py", str(archive), str(checkout / "raw30"),
                       "--pos", "LeftWrist", "--workers", "1"]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
            for _ in range(2):
                result = subprocess.run(command, cwd=checkout, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                status = json.loads((checkout / "results/paaws/raw_status.json").read_text())
                self.assertEqual((status["stage"], status["done"], status["failed"]), ("raw_done", 1, 0))
                self.assertTrue((checkout / "results/paaws/RAW_DONE").is_file())
            signals = np.load(checkout / "raw30/DS_1_LeftWrist.npy")
            self.assertEqual(signals.shape, (60, 3))
            self.assertTrue(np.isfinite(signals).all())


if __name__ == "__main__":
    unittest.main()
