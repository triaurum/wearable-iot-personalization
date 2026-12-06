from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import copy
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
HERE = _REPO / 'src/iotj/testbed/evaluation'
SYS = _REPO / 'vendor/pfllib/system'
sys.path.insert(0, str(SYS))
from flcore.trainmodel.models import BaseHeadSplit
from flcore.trainmodel.tb_models import TBResNet1D, TBResNet1DBN
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FT_EPOCHS, FT_LR, FT_BS = (10, 0.005, 64)
GLOBAL_ALGOS = ['FedAvg', 'FedROD', 'Ditto', 'APFL', 'FedALA']
ALL_ALGOS = ['FedAvg', 'FedPer', 'FedRep', 'FedBABU', 'FedROD', 'Ditto', 'APFL', 'FedALA', 'Local', 'FedBN', 'FedAMP']
BN_BUF = ('running_mean', 'running_var', 'num_batches_tracked')

class RODPersonal(nn.Module):

    def __init__(self, split, phead):
        super().__init__()
        self.base, self.head, self.phead = (split.base, split.head, phead)

    def forward(self, x):
        r = self.base(x)
        return self.head(r) + self.phead(r)

def _net(sd, ncl):
    sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
    cls = TBResNet1DBN if any(('.bn1.' in k for k in sd)) else TBResNet1D
    if any((k.startswith('base.') for k in sd)):
        m = cls(ncl)
        head = copy.deepcopy(m.fc)
        m.fc = nn.Identity()
        m = BaseHeadSplit(m, head)
    elif any((k.startswith('fc.') for k in sd)):
        m = cls(ncl)
    else:
        return None
    m.load_state_dict(sd)
    return m.to(DEV).eval()

def _body(m):
    return m.base if hasattr(m, 'base') else lambda x: m.body(x.squeeze(2))

def _with_own_bn(global_sd, own_sd):
    sd = dict(global_sd)
    for k, v in own_sd.items():
        kk = k if k in sd else k.replace('base.', '', 1).replace('head.', 'fc.', 1)
        if k.endswith(BN_BUF) and kk in sd:
            sd[kk] = v
    return sd

def global_module(algo, ck, ncl, cid):
    if algo not in GLOBAL_ALGOS:
        return None
    return _net(_with_own_bn(ck['global_model'], ck['clients'][cid]['model']), ncl)

def finetune(model, X, y, seed):
    m = copy.deepcopy(model).to(DEV).train()
    for p in m.parameters():
        p.requires_grad = True
    opt = torch.optim.SGD(m.parameters(), lr=FT_LR)
    Xt, yt = (torch.from_numpy(X).to(DEV), torch.from_numpy(y.astype(np.int64)).to(DEV))
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    for _ in range(FT_EPOCHS):
        perm = torch.randperm(len(Xt), generator=g)
        for b in range(len(Xt) // FT_BS):
            i = perm[b * FT_BS:(b + 1) * FT_BS].to(DEV)
            opt.zero_grad()
            nn.functional.cross_entropy(m(Xt[i]), yt[i]).backward()
            opt.step()
    return m.eval()

def personal_module(algo, ck, cid, ncl, Xtr=None, ytr=None, ft_seed=0):
    c = ck['clients'][cid]
    if algo == 'FedAvg':
        return finetune(global_module('FedAvg', ck, ncl, cid), Xtr, ytr, ft_seed)
    if algo == 'FedBABU':
        return finetune(_net(c['model'], ncl), Xtr, ytr, ft_seed)
    if algo == 'FedROD':
        split = _net(c['model'], ncl)
        ph = nn.Linear(split.head.in_features, split.head.out_features)
        ph.load_state_dict({k: v.float() for k, v in c['head'].items()})
        return RODPersonal(split, ph).to(DEV).eval()
    if algo in ('Ditto', 'APFL'):
        return _net(c['model_per'], ncl)
    return _net(c['model'], ncl)

@torch.no_grad()
def proba(m, X, bs=8192):
    m.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.softmax(m(torch.from_numpy(X[i:i + bs]).to(DEV)), 1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

@torch.no_grad()
def feats(m, X, bs=8192):
    m.eval()
    f = _body(m)
    out = []
    for i in range(0, len(X), bs):
        out.append(f(torch.from_numpy(X[i:i + bs]).to(DEV)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

def head_wb(m):
    if isinstance(m, RODPersonal):
        return ((m.head.weight + m.phead.weight).detach().cpu().numpy(), (m.head.bias + m.phead.bias).detach().cpu().numpy())
    h = m.head if hasattr(m, 'head') else m.fc
    return (h.weight.detach().cpu().numpy(), h.bias.detach().cpu().numpy())

def interpolate(m_old, m_new, alpha):
    so, sn = (m_old.state_dict(), m_new.state_dict())
    if type(m_old) is not type(m_new) or so.keys() != sn.keys():
        return None
    m = copy.deepcopy(m_new)
    m.load_state_dict({k: ((1 - alpha) * so[k].float() + alpha * sn[k].float()).to(sn[k].dtype) if sn[k].is_floating_point() else sn[k] for k in sn})
    return m.eval()
