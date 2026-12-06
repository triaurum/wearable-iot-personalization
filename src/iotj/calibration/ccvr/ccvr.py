from __future__ import annotations
from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import copy
import numpy as np
import torch
import torch.nn as nn
N_VIRT = 200000

def client_stats(body, X, y, k, dev='cuda', bs=4096):
    with torch.no_grad():
        F = torch.cat([body(torch.from_numpy(X[i:i + bs]).to(dev)).double() for i in range(0, len(X), bs)])
    yt = torch.from_numpy(y).to(dev)
    n = torch.bincount(yt, minlength=k).double()
    s = torch.zeros(k, F.shape[1], dtype=torch.float64, device=dev).index_add_(0, yt, F)
    q = torch.zeros(k, F.shape[1], F.shape[1], dtype=torch.float64, device=dev)
    for c in range(k):
        Fc = F[yt == c]
        if len(Fc):
            q[c] = Fc.T @ Fc
    return (n, s, q)

def refit_last(last, stats, seed=0, dev='cuda'):
    n = sum((x[0] for x in stats))
    s = sum((x[1] for x in stats))
    q = sum((x[2] for x in stats))
    k, d = s.shape
    g = torch.Generator(device='cpu').manual_seed(seed)
    feats, labels = ([], [])
    m_c = np.floor(N_VIRT * (n / n.sum()).cpu().numpy()).astype(int)
    for c in range(k):
        if n[c] < 2 or m_c[c] == 0:
            continue
        mu = s[c] / n[c]
        cov = (q[c] - n[c] * torch.outer(mu, mu)) / (n[c] - 1)
        cov = cov + 1e-06 * torch.eye(d, dtype=cov.dtype, device=cov.device)
        L = torch.linalg.cholesky(cov).cpu()
        z = torch.randn(int(m_c[c]), d, generator=g, dtype=torch.float64)
        feats.append((mu.cpu() + z @ L.T).float())
        labels.append(torch.full((int(m_c[c]),), c, dtype=torch.long))
    F = torch.cat(feats).to(dev)
    y = torch.cat(labels).to(dev)
    fc = copy.deepcopy(last).train()
    opt = torch.optim.LBFGS(fc.parameters(), lr=1, max_iter=100, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(fc(F), y)
        loss.backward()
        return loss
    opt.step(closure)
    return fc.eval()
