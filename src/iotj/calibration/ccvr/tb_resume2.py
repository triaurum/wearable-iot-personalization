from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import runpy
import sys
SYS = str(_REPO / 'vendor/pfllib/system')
sys.path.insert(0, SYS)
os.chdir(SYS)
import main as _pfl_main
import torch
import torch.nn as nn
from flcore.servers.serveravg import FedAvg
from flcore.servers.serverbase import Server
_INIT = os.environ.get('TB_INIT_CKPT', '')
_INIT_MOM = os.environ.get('TB_INIT_MOM', '')
_BETA = float(os.environ.get('TB_SERVER_MOM', '0') or 0)
_FREEZE = os.environ.get('TB_FREEZE_BN', '0') == '1'
_OUT = os.environ.get('TB_OUT')
_CKPT = {int(x) for x in os.environ.get('TB_CKPT', '').split(',') if x.strip()}
_orig_train = FedAvg.train

def _train(self):
    if _INIT:
        self.global_model.load_state_dict(torch.load(_INIT, map_location='cpu', weights_only=False)['global_model'])
        print(f'[resume] global model loaded from {_INIT}', flush=True)
    self._mom = None
    if _BETA > 0 and _INIT_MOM:
        dev = next(self.global_model.parameters()).device
        self._mom = [t.to(dev) for t in torch.load(_INIT_MOM, map_location='cpu', weights_only=False)]
        print(f'[resume] server momentum loaded from {_INIT_MOM}', flush=True)
    return _orig_train(self)

def _aggregate(self):
    old = [p.detach().clone() for p in self.global_model.parameters()]
    old_buf = {n: b.detach().clone() for n, b in self.global_model.named_buffers()}
    Server.aggregate_parameters(self)
    if _BETA > 0:
        if self._mom is None:
            self._mom = [torch.zeros_like(o) for o in old]
        for p, o, m in zip(self.global_model.parameters(), old, self._mom):
            m.mul_(_BETA).add_(p.data - o)
            p.data.copy_(o + m)
    if _FREEZE:
        for n, b in self.global_model.named_buffers():
            b.data.copy_(old_buf[n])
_orig_eval = Server.evaluate

def _eval(self, *a, **kw):
    r = (getattr(self, '_tb_eval_n', 1) - 1) * self.eval_gap
    if _OUT and _BETA > 0 and (r in _CKPT) and (getattr(self, '_mom', None) is not None):
        torch.save([m.detach().cpu() for m in self._mom], os.path.join(_OUT, f'mom_r{r}.pt'))
    return _orig_eval(self, *a, **kw)
FedAvg.train = _train
FedAvg.aggregate_parameters = _aggregate
Server.evaluate = _eval
Server.save_global_model = lambda self: None
if _FREEZE:
    _bn_train = nn.modules.batchnorm._BatchNorm.train
    nn.modules.batchnorm._BatchNorm.train = lambda self, mode=True: _bn_train(self, False)
sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
