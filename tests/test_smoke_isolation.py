"""Protect existing analysis artifacts before a functional trial can load data."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class SmokeIsolation(unittest.TestCase):
    def test_existing_analysis_is_rejected_before_missing_inputs_are_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'scripts').mkdir()
            shutil.copyfile(ROOT/'scripts/smoke_analyses.py',root/'scripts/smoke_analyses.py')
            protected=root/'results/controlled_comparisons/result.json'
            protected.parent.mkdir(parents=True)
            protected.write_bytes(b'{"preserve":"existing scientific result"}')
            original=protected.read_bytes()
            result=subprocess.run([sys.executable,str(root/'scripts/smoke_analyses.py'),
                                   '--prior-run',str(root/'absent-inputs'),'--disposable-clone'],
                                  capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn('Fresh checkout required',result.stderr)
            self.assertNotIn('FileNotFoundError',result.stderr)
            self.assertEqual(protected.read_bytes(),original)
            self.assertFalse((root/'results/gap-smoke').exists())

if __name__=='__main__':unittest.main()
