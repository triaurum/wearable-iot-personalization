from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import math
import numpy as np
import torch

def random_rotations(n, gen, device='cpu', max_deg=90.0):
    a = torch.randn(n, 3, generator=gen, device=device)
    a = a / a.norm(dim=1, keepdim=True)
    t = (torch.rand(n, generator=gen, device=device) * 2 - 1) * math.radians(max_deg)
    K = torch.zeros(n, 3, 3, device=device)
    K[:, 0, 1], K[:, 0, 2] = (-a[:, 2], a[:, 1])
    K[:, 1, 0], K[:, 1, 2] = (a[:, 2], -a[:, 0])
    K[:, 2, 0], K[:, 2, 1] = (-a[:, 1], a[:, 0])
    s, c = (torch.sin(t)[:, None, None], torch.cos(t)[:, None, None])
    return torch.eye(3, device=device)[None] + s * K + (1 - c) * (K @ K)

def rotate_in(x, R):
    return (R @ x[:, :, 0, :])[:, :, None, :]

def axis_rotation(axis, deg):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    t = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
_AX = np.random.default_rng(20261104).standard_normal((3, 3))
AXES = [(_AX[i] / np.linalg.norm(_AX[i])).tolist() for i in range(3)]
_XYZ = (('x', (1, 0, 0)), ('y', (0, 1, 0)), ('z', (0, 0, 1)))
HOLD = {f'{a}{d}': axis_rotation(v, d) for d in (45, 90) for a, v in _XYZ}
HOLD.update({f'a{i + 1}': axis_rotation(AXES[i], 60) for i in range(3)})
CURVE = {f'{a}{d}': axis_rotation(v, d) for d in (15, 30) for a, v in _XYZ}
EXTRA = dict(CURVE, **HOLD)
CONDS = {'15': ['x15', 'y15', 'z15'], '30': ['x30', 'y30', 'z30'], '60': ['x60', 'y60', 'z60'], '45': ['x45', 'y45', 'z45'], '90': ['x90', 'y90', 'z90'], 'axis': ['a1', 'a2', 'a3']}
