"""Shared repository, dataset and generated-output locations."""
from pathlib import Path
import os
import sys

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get('IOTJ_DATA_ROOT', str(REPO_ROOT / 'data'))).expanduser().resolve()
CLIENT_DATA = DATA_ROOT / 'clients'


def external_path(relative):
    return str(DATA_ROOT / relative.replace('\\', '/'))


def project_path(relative):
    return str(REPO_ROOT / relative.replace('src/iotj/PFLlib', 'vendor/pfllib').replace('\\', '/'))


def interpreter_path(name='python.exe'):
    if name.lower() == 'pythonw.exe' and os.name == 'nt':
        candidate = Path(sys.executable).with_name('pythonw.exe')
        if candidate.exists(): return str(candidate)
    return sys.executable
