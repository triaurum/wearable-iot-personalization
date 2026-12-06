from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import ctypes
import json
import os
import subprocess
import time
from pathlib import Path
HERE = _REPO / 'src/iotj/preprocessing'
EXP = _REPO / 'src/iotj'
RAW = _DATA / 'raw'
STORE = Path(os.environ.get('V2_STORE', _iotj_path('processed')))
UNI = Path(os.environ.get('V2_UNIFIED', str(STORE / 'unified')))
SPL = STORE / 'split'
INFER = Path(os.environ.get('V2_INFER', str(STORE / 'infer')))
SYS = _REPO / 'vendor/pfllib/system'
PFLDS = _DATA / 'clients'
TRAIN = Path(os.environ.get('V2_TRAIN', str(_REPO / 'results/preprocessing/train')))
MODELS = Path(os.environ.get('V2_MODELS', str(_REPO / 'results/preprocessing/models')))
LOGS = _REPO / 'results/preprocessing/logs'
STATUS = _REPO / 'results/preprocessing/status.json'
DONE = _REPO / 'results/preprocessing/DONE'
DS = {'CAPTURE-24': dict(tb='TB_C24v2', hz=30, win=300, block=30, min_keep=16, period_s=4 * 3600), 'ExtraSensory': dict(tb='TB_ESv2', hz=25, win=250, block=5, min_keep=9, period_s=None)}
FRAC_TR, FRAC_EN = (0.35, 0.25)
TRAIN_CAP, MIN_POOL = (2000, 5)
CAP_ENR, CAP_POOL = (600, 1500)
FED_SEEDS = [0, 1, 2]
ALGO_SEEDS = [0, 1, 2]
ALGOS = ['FedROD', 'FedALA', 'Ditto']
EXTRA = {'Ditto': ['-mu', '1']}
LOCAL_SEED = 27
VARIANTS = [('full', (10, 0.005), 'full'), ('head', (10, 0.005), 'head'), ('bias', (10, 0.005), 'bias'), ('full_light', (1, 0.001), 'full'), ('head_light', (1, 0.001), 'head')]
ANGLES, AXES = ([15, 30, 60], ['x', 'y', 'z'])

def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    try:
        tmp.unlink()
    except OSError:
        pass

def read_json(path: Path, default=None):
    for _ in range(5):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return default
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.1)
    return default

class _FT(ctypes.Structure):
    _fields_ = [('lo', ctypes.c_uint32), ('hi', ctypes.c_uint32)]

def cpu_times():
    idle, kern, user = (_FT(), _FT(), _FT())
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    f = lambda t: t.hi << 32 | t.lo
    return (f(idle), f(kern) + f(user))

def gpu():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, creationflags=134217728)
        u, m, t, p = [x.strip() for x in r.stdout.strip().split(',')]
        return (int(u), int(m), int(t), float(p))
    except Exception:
        return (-1, -1, -1, -1.0)

def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    h = ctypes.windll.kernel32.OpenProcess(4096, False, int(pid))
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return bool(ok) and code.value == 259

def procs_matching(*needles):
    ps = 'Get-CimInstance Win32_Process -Filter "Name=\'python.exe\'" | ForEach-Object { "$($_.ProcessId)|$($_.CommandLine)" }'
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=60, encoding='utf-8', errors='replace', creationflags=134217728)
    except Exception:
        return {}
    out = {}
    for line in r.stdout.splitlines():
        if '|' not in line:
            continue
        pid, cmd = line.split('|', 1)
        if all((n in cmd for n in needles)):
            try:
                out[int(pid)] = cmd
            except ValueError:
                pass
    return out

def rotation(axis, angle):
    import numpy as np
    t = np.deg2rad(angle)
    c, s = (np.cos(t), np.sin(t))
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def transforms():
    import numpy as np
    return [('identity', np.eye(3))] + [(a + str(g), rotation(a, g)) for g in ANGLES for a in AXES]
