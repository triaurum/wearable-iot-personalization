from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
from iotj_paths import external_path as _iotj_path, project_path as _iotj_project, interpreter_path as _iotj_python
import ctypes
import base64
import json
import os
import subprocess
import time
from pathlib import Path
PYTHON = _iotj_python('python.exe')
PYTHONW = _iotj_python('pythonw.exe')
NOWIN = 134217728

def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    for _ in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    try:
        tmp.unlink()
    except OSError:
        pass

def read_json(path, default=None):
    for _ in range(5):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return default
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.1)
    return default

def pid_alive(pid) -> bool:
    if not pid:
        return False
    h = ctypes.windll.kernel32.OpenProcess(4096, False, int(pid))
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return bool(ok) and code.value == 259

class _FT(ctypes.Structure):
    _fields_ = [('lo', ctypes.c_uint32), ('hi', ctypes.c_uint32)]

def cpu_times():
    idle, kern, user = (_FT(), _FT(), _FT())
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    f = lambda t: t.hi << 32 | t.lo
    return (f(idle), f(kern) + f(user))

def gpu():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, creationflags=NOWIN)
        u, m, t, p = [x.strip() for x in r.stdout.strip().split(',')]
        return (int(u), int(m), int(t), float(p))
    except Exception:
        return (-1, -1, -1, -1.0)

def _ps(script: str) -> str:
    enc = base64.b64encode(('[Console]::OutputEncoding=[Text.Encoding]::UTF8; ' + script).encode('utf-16-le')).decode()
    r = subprocess.run(['powershell', '-NoProfile', '-EncodedCommand', enc], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60, creationflags=NOWIN)
    return r.stdout.strip()

def wmi_start(cmdline: str, cwd: str) -> int:
    esc = lambda s: s.replace("'", "''")
    ps = f'''$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{CommandLine='{esc(cmdline)}'; CurrentDirectory='{esc(cwd)}'}}; Write-Output "$($r.ReturnValue) $($r.ProcessId)"'''
    out = _ps(ps).split()
    if len(out) < 2 or out[0] != '0':
        raise RuntimeError(f'WMI launch failed: {out}')
    return int(out[1])

def parent_name(pid: int) -> str:
    ps = f"""$p = Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}'; if ($p) {{ (Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)").Name }}"""
    return _ps(ps) or ' (parent process exited)'
