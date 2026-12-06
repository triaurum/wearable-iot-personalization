from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import runpy
import sys

SYS = str(_REPO / 'vendor/pfllib/system')
sys.path.insert(0, SYS)
os.chdir(SYS)

import main as _pfl_main  # noqa: E402,F401
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from flcore.clients.clientavg import clientAVG  # noqa: E402
from flcore.servers.serveravg import FedAvg  # noqa: E402
from flcore.servers.serverbase import Server  # noqa: E402

_INIT = os.environ.get('TB_INIT_CKPT', '')
_BETA = float(os.environ.get('TB_MOMENTUM', '0') or 0)
_orig_train = FedAvg.train


def _train(self):
    if _INIT:
        sd = torch.load(_INIT, map_location='cpu', weights_only=False)['global_model']
        self.global_model.load_state_dict(sd)
        print(f'[resume] global model loaded from {_INIT}', flush=True)
    return _orig_train(self)


FedAvg.train = _train
Server.save_global_model = lambda self: None

if _BETA > 0:
    def _agg(self):
        old = [p.data.clone() for p in self.global_model.parameters()]
        Server.aggregate_parameters(self)
        if not hasattr(self, '_v'):
            init = os.environ.get('TB_MOM_INIT', '')
            self._v = torch.load(init, map_location=old[0].device, weights_only=False) if init else [torch.zeros_like(o) for o in old]
            self._nagg = 0
        self._nagg += 1
        for p, o, v in zip(self.global_model.parameters(), old, self._v):
            v.mul_(_BETA).add_(o - p.data)
            p.data.copy_(o - v)
        if self._nagg == int(os.environ['TB_CKPT']):
            torch.save(self._v, os.path.join(os.environ['TB_OUT'], 'momentum.pt'))

    FedAvg.aggregate_parameters = _agg

if os.environ.get('TB_LOCAL_LA') == '1':
    _orig_client_train = clientAVG.train

    def _client_train(self):
        if not getattr(self, '_la_ready', False):
            c = torch.zeros(self.num_classes, device=self.device)
            for _, y in self.load_train_data():
                c += torch.bincount(y.to(self.device).long(), minlength=self.num_classes)
            la = torch.log((c + 1) / (c + 1).sum())
            ce = nn.CrossEntropyLoss()
            self.loss = lambda out, y: ce(out + la, y)
            self._la_ready = True
        return _orig_client_train(self)

    clientAVG.train = _client_train

sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
