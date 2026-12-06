from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
import torch.nn as nn
HERE = _REPO / 'results/candidates/edge'
EXP = _REPO
sys.path.insert(0, str(_REPO / 'src/iotj/testbed/evaluation'))
import eval_models as EM
EM.DEV = 'cpu'
MODELS = {'C24': dict(ds='CAPTURE-24', L=300, onnx='tb_capture24.onnx', step_s=10, ckpt=_REPO / 'results/model_selection/models/v3/seed0/CAPTURE-24/G_sbn.pt'), 'ES': dict(ds='ExtraSensory', L=250, onnx='tb_extrasensory.onnx', step_s=60, ckpt=_REPO / 'results/baselines/models/seed0/ExtraSensory/G_sbn.pt')}

class TwoOut(nn.Module):

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.split = hasattr(net, 'base')

    def forward(self, x):
        if self.split:
            f = self.net.base(x)
            return (self.net.head(f), f)
        f = self.net.body(x.squeeze(2))
        return (self.net.fc(f), f)

def num_classes(sd):
    for k, v in sd.items():
        if k.endswith('fc.weight') or k.endswith('head.weight'):
            return int(v.shape[0])
    raise KeyError('Final classifier layer not found')

def main():
    HERE.mkdir(parents=True, exist_ok=True)
    info = {}
    tmpd = Path(tempfile.mkdtemp())
    for key, m in MODELS.items():
        sd = torch.load(m['ckpt'], map_location='cpu', weights_only=False)
        K = num_classes(sd)
        net = EM._net(sd, K).cpu().eval()
        wrap = TwoOut(net).eval()
        g = torch.Generator().manual_seed(20261104)
        x = torch.randn(8, 3, 1, m['L'], generator=g)
        with torch.no_grad():
            z, f = wrap(x)
            diff = float((z - net(x)).abs().max())
        if diff != 0:
            raise ValueError(f'{key} two-output wrapper differs from original model by {diff}')
        out = tmpd / m['onnx']
        torch.onnx.export(wrap, x[:1], str(out), input_names=['x'], output_names=['z', 'f'], dynamic_axes={'x': {0: 'n'}, 'z': {0: 'n'}, 'f': {0: 'n'}}, opset_version=13, dynamo=False)
        shutil.copy(out, HERE / m['onnx'])
        np.savez(HERE / f'check_{key}.npz', x=x.numpy(), z=z.numpy(), f=f.numpy())
        info[key] = dict(ds=m['ds'], ckpt=str(m['ckpt'].relative_to(EXP)), ckpt_sha256=hashlib.sha256(m['ckpt'].read_bytes()).hexdigest(), L=m['L'], K=K, dim=int(f.shape[1]), step_s=m['step_s'], onnx=m['onnx'], onnx_bytes=(HERE / m['onnx']).stat().st_size, params=sum((p.numel() for p in net.parameters())), buffers_float=sum((b.numel() for b in net.buffers() if b.is_floating_point())), h_params=K * int(f.shape[1]) + K, table_cells=24 * K, torch=torch.__version__)
        print(key, info[key], flush=True)
    (_REPO / 'results/candidates/edge/model_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    main()
