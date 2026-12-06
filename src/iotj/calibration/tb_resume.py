from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import runpy
import sys
SYS = str(_REPO / 'vendor/pfllib/system')
sys.path.insert(0, SYS)
os.chdir(SYS)
import main as _pfl_main
import torch
from flcore.servers.serveravg import FedAvg
from flcore.servers.serverbase import Server
_INIT = os.environ.get('TB_INIT_CKPT', '')
_orig_train = FedAvg.train

def _train(self):
    if _INIT:
        sd = torch.load(_INIT, map_location='cpu', weights_only=False)['global_model']
        self.global_model.load_state_dict(sd)
        print(f'[resume] global model loaded from {_INIT}', flush=True)
    return _orig_train(self)
FedAvg.train = _train
Server.save_global_model = lambda self: None
sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
