from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import os
import runpy
import sys
SYS = str(_REPO / 'vendor/pfllib/system')
sys.path.insert(0, SYS)
os.chdir(SYS)
import main as _pfl_main
import torch
from flcore.servers.serverbase import Server
from flcore.servers.serverlg import LG_FedAvg
_INIT = os.environ.get('TB_INIT_CKPT', '')
_orig_train = LG_FedAvg.train

def _train(self):
    if _INIT:
        st = torch.load(_INIT, map_location='cpu', weights_only=False)
        self.global_model.load_state_dict(st['global_model'])
        n = 0
        for c in self.clients:
            for k, sd in st['clients'][c.id].items():
                m = getattr(c, k, None)
                if isinstance(m, torch.nn.Module):
                    m.load_state_dict({a: b.float() if b.is_floating_point() else b for a, b in sd.items()})
                    n += 1
        print(f'[resume] final layer and {n} client submodels loaded from {_INIT}', flush=True)
    return _orig_train(self)
LG_FedAvg.train = _train
Server.save_global_model = lambda self: None
sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
