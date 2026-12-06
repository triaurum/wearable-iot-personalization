from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import os
import sys
from pathlib import Path
os.environ['V2_STORE'] = _iotj_path('processed/extrasensory_within_block')
os.environ['V2_UNIFIED'] = _iotj_path('processed/unified')
HERE = _REPO / 'src/iotj/extrasensory'
sys.path.insert(0, str(_REPO / 'src/iotj/preprocessing'))
import common as C
import to_pfllib_v2 as T
def main():
    assert str(C.STORE) == _iotj_path('processed/extrasensory_within_block'), C.STORE
    C.DS['ExtraSensory'] = dict(C.DS['ExtraSensory'], tb='TB_ESsp')
    T.convert('ExtraSensory')
    return 0


if __name__ == '__main__':
    sys.exit(main())
