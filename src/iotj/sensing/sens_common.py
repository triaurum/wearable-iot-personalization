from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import numpy as np
AX = 'xyz'
NAMES = ['identity'] + [f'{a}{g}' for a in AX for g in (15, 30, 45, 60, 90, 180)] + ['mx', 'my', 'mz', 'neg'] + ['rs20', 'rs15', 'rs10', 'clip4', 'clip2', 'q10', 'q8', 'off05', 'off10', 'gain05', 'gain10', 'n001', 'n003', 'n01', 'n03']
assert len(NAMES) == 38 and NAMES[0] == 'identity'
LINES = {'forearm_rotation': ['x15', 'x30', 'x45', 'x60', 'x90'], 'sampling_rate': ['rs20', 'rs15', 'rs10'], 'clipping': ['clip4', 'clip2'], 'quantization': ['q10', 'q8'], 'offset': ['off05', 'off10'], 'gain': ['gain05', 'gain10'], 'noise': ['n001', 'n003', 'n01', 'n03']}
SINGLE = {'inverted_x': 'x180', 'inverted_z': 'z180', 'inverted_y': 'y180', 'wrist_reflection': 'my'}
CATEGORY = {'Rotation': ['forearm_rotation'], 'Inversion': ['inverted_x', 'inverted_z', 'inverted_y'], 'Reflection': ['wrist_reflection'], 'Sensor parameters': ['sampling_rate', 'clipping', 'quantization', 'offset', 'gain', 'noise']}
DOSE_LINES = ['forearm_rotation', 'sampling_rate', 'noise']
STRESS = [f'{a}{g}' for a in 'yz' for g in (15, 30, 45, 60, 90, 180)] + ['mx', 'mz', 'neg']
ORIENT = ['x180', 'y180', 'z180', 'my', 'mx', 'mz', 'neg']
R_THR, CHG_THR = (0.5, 0.05)
TGRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 25))
MAIN_UNITS = [('CAPTURE-24', b, s) for b in ('v3', 'ffy') for s in (0, 1, 2)]
EXTRA_UNITS = [('CAPTURE-24', 'ra_v3', s) for s in (0, 1, 2)]
UNITS = MAIN_UNITS + EXTRA_UNITS
SENS_FC = _iotj_path('derived/sensor/fc')
LABEL = {'identity': 'Identity', 'mx': 'Reflection x', 'my': 'Wrist reflection y', 'mz': 'Reflection z', 'neg': 'Negate all axes', 'rs20': 'Downsampled to 20 Hz', 'rs15': 'Downsampled to 15 Hz', 'rs10': 'Downsampled to 10 Hz', 'clip4': 'clipping ±4 g', 'clip2': 'clipping ±2 g', 'q10': 'Quantized to 10-bit', 'q8': 'Quantized to 8-bit', 'off05': 'Offset 0.05 g', 'off10': 'Offset 0.1 g', 'gain05': 'gain ±5%', 'gain10': 'gain ±10%', 'n001': 'noise 0.001 g', 'n003': 'noise 0.003 g', 'n01': 'noise 0.01 g', 'n03': 'noise 0.03 g'}
for _a in AX:
    for _g in (15, 30, 45, 60, 90, 180):
        LABEL[f'{_a}{_g}'] = f'Rotate around {_a} axis by {_g}°'
LABEL.update({'x180': 'Rotate 180 deg around x-axis (inner wrist)', 'z180': 'Rotate 180 deg around z-axis (upside down)', 'y180': 'Rotate 180 deg around y-axis (both inverted)'})
