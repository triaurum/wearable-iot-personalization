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
from flcore.servers.serverrod import FedROD
from flcore.servers.serverala import FedALA
from flcore.servers.serverditto import Ditto
_INIT = os.environ.get('TB_INIT_CKPT', '')
_OUT = os.environ.get('TB_OUT', '')
_CK = {int(x) for x in os.environ.get('TB_CKPT', '').split(',') if x.strip()}

def _restore(self):
    st = torch.load(_INIT, map_location='cpu', weights_only=False)
    self.global_model.load_state_dict(st['global_model'])
    n = 0
    for c in self.clients:
        for k, sd in st['clients'][c.id].items():
            m = getattr(c, k, None)
            if isinstance(m, torch.nn.Module):
                m.load_state_dict({a: b.float() if b.is_floating_point() else b for a, b in sd.items()})
                n += 1
    if isinstance(self, FedALA):
        ala = torch.load(_INIT[:-3] + '_ala.pt', map_location='cpu', weights_only=False)
        for c in self.clients:
            w, sp = ala[c.id]
            c.ALA.weights = None if w is None else [x.to(c.ALA.device) for x in w]
            c.ALA.start_phase = sp
        self._tb_skip_ala = True
    print(f'[resume] global model and {n} client submodels loaded from {_INIT}', flush=True)

def _wrap_train(cls):
    orig = cls.train

    def train(self):
        if _INIT:
            _restore(self)
        return orig(self)
    cls.train = train
for _cls in (FedROD, FedALA, Ditto):
    _wrap_train(_cls)
_orig_send_ala = FedALA.send_models

def _send_ala(self):
    if getattr(self, '_tb_skip_ala', False):
        self._tb_skip_ala = False
        print('[resume] skipping adaptive aggregation on first resumed round', flush=True)
        return
    return _orig_send_ala(self)
FedALA.send_models = _send_ala
_orig_eval = Server.evaluate

def _eval(self, *a, **kw):
    r = getattr(self, '_tb_ala_n', 0) * self.eval_gap
    self._tb_ala_n = getattr(self, '_tb_ala_n', 0) + 1
    if _OUT and r in _CK and isinstance(self, FedALA):
        item = {c.id: (None if c.ALA.weights is None else [w.detach().cpu().clone() for w in c.ALA.weights], bool(c.ALA.start_phase)) for c in self.clients}
        tmp = os.path.join(_OUT, f'ckpt_r{r}_ala.tmp')
        torch.save(item, tmp)
        os.replace(tmp, os.path.join(_OUT, f'ckpt_r{r}_ala.pt'))
    return _orig_eval(self, *a, **kw)
Server.evaluate = _eval
Server.save_global_model = lambda self: None
sys.argv[0] = os.path.join(SYS, 'tb_main_sbn.py')
runpy.run_path(os.path.join(SYS, 'tb_main_sbn.py'), run_name='__main__')
