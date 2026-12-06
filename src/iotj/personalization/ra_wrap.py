from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import runpy
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
SYS = str(_REPO / 'vendor/pfllib/system')
sys.path.insert(0, HERE)
sys.path.insert(0, SYS)
os.chdir(SYS)
import main as _pfl_main
import torch
from flcore.clients.clientavg import clientAVG
from flcore.clients.clientbase import Client
from flcore.servers.serveravg import FedAvg
from flcore.servers.serverbase import Server
import ra_core as RA
_INIT = os.environ.get('TB_INIT_CKPT', '')
_GEN = torch.Generator(device='cpu').manual_seed(int(os.environ['TB_SEED']))
_orig_train = FedAvg.train
_SEEN = []

def _train(self):
    if _INIT:
        sd = torch.load(_INIT, map_location='cpu', weights_only=False)['global_model']
        self.global_model.load_state_dict(sd)
        print(f'[resume] global model loaded from {_INIT}', flush=True)
    return _orig_train(self)

class _RotLoader:

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for x, y in self.loader:
            if not _SEEN:
                _SEEN.append(1)
                print(f'[ra] training batch rotation, shape {tuple(x.shape)}', flush=True)
            yield (RA.rotate_in(x, RA.random_rotations(len(x), _GEN).to(x.device)), y)

def _load(self, batch_size=None):
    return _RotLoader(Client.load_train_data(self, batch_size))
FedAvg.train = _train
clientAVG.load_train_data = _load
Server.save_global_model = lambda self: None
sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
