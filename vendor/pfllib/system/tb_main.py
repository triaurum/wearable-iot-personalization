from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import json
import os
import random
import runpy
import sys
import time
import numpy as np
import torch
import torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import main as _pfl_main
import utils.data_utils as _du
import flcore.clients.clientbase as _cb
from flcore.servers.serverbase import Server
torch.backends.cudnn.benchmark = os.environ.get('TB_CUDNN_BENCH', '0') == '1'
_SEED = int(os.environ.get('TB_SEED', '0'))
_orig_manual_seed = torch.manual_seed
torch.manual_seed = lambda s: _orig_manual_seed(int(s) + 1000 * _SEED)
np.random.seed(_SEED)
random.seed(_SEED)
_orig_read = _du.read_client_data
_cache = {}

def _cached_read(dataset, idx, is_train=True, few_shot=0):
    key = (dataset, idx, is_train, few_shot)
    if key not in _cache:
        _cache[key] = _orig_read(dataset, idx, is_train, few_shot)
    return _cache[key]
for _m in list(sys.modules.values()):
    if getattr(_m, 'read_client_data', None) is _orig_read:
        _m.read_client_data = _cached_read
_gpu = {}

class _FastLoader:

    def __init__(self, X, Y, bs, drop_last):
        self.X, self.Y, self.bs, self.drop_last = (X, Y, bs, drop_last)

    def __len__(self):
        n = len(self.Y)
        return n // self.bs if self.drop_last else -(-n // self.bs)

    def __iter__(self):
        idx = torch.randperm(len(self.Y), device=self.Y.device)
        for b in range(len(self)):
            i = idx[b * self.bs:(b + 1) * self.bs]
            yield (self.X[i], self.Y[i])

def _tensors(client, is_train):
    key = (client.dataset, client.id, is_train, client.few_shot if is_train else 0)
    if key not in _gpu:
        lst = _cached_read(client.dataset, client.id, is_train=is_train, few_shot=key[3])
        _gpu[key] = (torch.stack([a for a, _ in lst]).to(client.device), torch.stack([b for _, b in lst]).to(client.device))
    return _gpu[key]

def _load_train(self, batch_size=None):
    return _FastLoader(*_tensors(self, True), batch_size or self.batch_size, True)

def _load_test(self, batch_size=None):
    return _FastLoader(*_tensors(self, False), batch_size or self.batch_size, False)
if os.environ.get('TB_FASTLOADER', '1') == '1':
    _cb.Client.load_train_data = _load_train
    _cb.Client.load_test_data = _load_test
_ints = lambda name: {int(x) for x in os.environ.get(name, '').split(',') if x.strip()}
_CKPT, _CKPT_C = (_ints('TB_CKPT'), _ints('TB_CKPT_CLIENTS'))
_OUT = os.environ.get('TB_OUT')
_FP16 = os.environ.get('TB_FP16', '0') == '1'

def _sd(module, half):
    return {n: p.detach().cpu().half() if half and p.is_floating_point() else p.detach().cpu().clone() for n, p in module.state_dict().items()}

def _client_state(c):
    st = {}
    for k, v in vars(c).items():
        if isinstance(v, nn.Module) and len(v.state_dict()) > 0:
            st[k] = _sd(v, _FP16)
        elif k == 'alpha' and isinstance(v, (float, int, torch.Tensor)):
            st[k] = float(v)
    return st
_orig_eval = Server.evaluate

def _eval_hook(self, *a, **kw):
    r = getattr(self, '_tb_eval_n', 0) * self.eval_gap
    self._tb_eval_n = getattr(self, '_tb_eval_n', 0) + 1
    if _OUT and (r in _CKPT or r in _CKPT_C):
        item = dict(round=r, algorithm=self.algorithm, dataset=self.dataset, seed=_SEED, global_model=_sd(self.global_model, False))
        if r in _CKPT_C:
            item['clients'] = {c.id: _client_state(c) for c in self.clients}
        torch.save(item, os.path.join(_OUT, f'ckpt_r{r}.pt'))
    if r % 100 == 0:
        print(f"[tb] round {r}  {time.strftime('%H:%M:%S')}", flush=True)
    return _orig_eval(self, *a, **kw)
Server.evaluate = _eval_hook
if _OUT:
    os.makedirs(_OUT, exist_ok=True)
    with open(os.path.join(_OUT, 'args.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(argv=sys.argv[1:], ckpt=sorted(_CKPT), ckpt_clients=sorted(_CKPT_C), seed=_SEED, fp16=_FP16), f)
sys.argv[0] = os.path.join(HERE, 'main.py')
runpy.run_path(os.path.join(HERE, 'main.py'), run_name='__main__')
