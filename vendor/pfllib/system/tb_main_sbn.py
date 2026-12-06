from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import copy
import os
import runpy
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import main as _pfl_main
import flcore.clients.clientbase as _cb
from flcore.servers.serverbase import Server

def _float_buffers(model):
    return [(n, b) for n, b in model.named_buffers() if b.is_floating_point()]

def _aggregate(self):
    assert len(self.uploaded_models) > 0
    self.global_model = copy.deepcopy(self.uploaded_models[0])
    for param in self.global_model.parameters():
        param.data.zero_()
    for _, buf in _float_buffers(self.global_model):
        buf.zero_()
    for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
        self.add_parameters(w, client_model)
        src = dict(client_model.named_buffers())
        for name, buf in _float_buffers(self.global_model):
            buf += src[name].detach() * w

def _set_parameters(self, model):
    for new_param, old_param in zip(model.parameters(), self.model.parameters()):
        old_param.data = new_param.data.clone()
    src = dict(model.named_buffers())
    for name, buf in self.model.named_buffers():
        buf.data.copy_(src[name].data)
Server.aggregate_parameters = _aggregate
_cb.Client.set_parameters = _set_parameters
sys.argv[0] = os.path.join(HERE, 'tb_main.py')
runpy.run_path(os.path.join(HERE, 'tb_main.py'), run_name='__main__')
