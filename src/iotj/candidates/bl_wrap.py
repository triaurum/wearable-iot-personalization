from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import copy
import os
import runpy
import sys
SYS = str(_REPO / 'vendor/pfllib/system')
sys.path.insert(0, SYS)
os.chdir(SYS)
import main as _pfl_main
import torch
from flcore.clients.clientbabu import clientBABU
from flcore.clients.clientper import clientPer
from flcore.clients.clientrep import clientRep
from flcore.servers.serverbabu import FedBABU
from flcore.servers.serverbase import Server
from flcore.servers.serverlg import LG_FedAvg
from flcore.servers.serverlocal import Local
from flcore.servers.serverper import FedPer
from flcore.servers.serverrep import FedRep
_INIT = os.environ.get('TB_INIT_CKPT', '')

def _set_base(self, base):
    for new_param, old_param in zip(base.parameters(), self.model.base.parameters()):
        old_param.data = new_param.data.clone()
    for new_buf, old_buf in zip(base.buffers(), self.model.base.buffers()):
        old_buf.data.copy_(new_buf.data)
clientRep.set_parameters = _set_base
clientBABU.set_parameters = _set_base
clientPer.set_parameters = _set_base

def _restore(self):
    st = torch.load(_INIT, map_location='cpu', weights_only=False)
    gm = st['global_model']
    if isinstance(self, (FedRep, FedBABU, FedPer)) and (not any((k.startswith('base.') for k in gm))):
        self.global_model = copy.deepcopy(self.global_model.base)
    self.global_model.load_state_dict(gm)
    n = 0
    for c in self.clients:
        for k, sd in st['clients'][c.id].items():
            m = getattr(c, k, None)
            if isinstance(m, torch.nn.Module):
                m.load_state_dict({a: b.float() if b.is_floating_point() else b for a, b in sd.items()})
                n += 1
    print(f'[resume] global model and {n} client submodels loaded from {_INIT}', flush=True)

def _wrap_train(cls):
    orig = cls.train

    def train(self):
        if _INIT:
            _restore(self)
        return orig(self)
    cls.train = train
for _cls in (FedRep, FedBABU, FedPer, Local, LG_FedAvg):
    _wrap_train(_cls)
Server.save_global_model = lambda self: None
sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
