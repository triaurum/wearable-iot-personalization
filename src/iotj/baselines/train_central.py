"""Train the CAPTURE-24 centralized reference with the study's fixed settings."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn

from iotj_paths import REPO_ROOT, DATA_ROOT

sys.path.insert(0, str(REPO_ROOT / 'src/iotj/calibration'))
import diag_common as D

CFG = dict(net='tb', opt='sgd', lr=0.005, bs=64, epochs=40)


def fit(seed, X, y, checkpoint, output, status, *, device='cuda', evaluate_every=5):
    """Fit pooled training windows, saving a complete resumable epoch at a time."""
    checkpoint, output, status = map(Path, (checkpoint, output, status))
    done = status.with_suffix('.done.json')
    if done.exists() and output.is_file():
        metadata = D.G.read_json(done)
        if metadata['seed'] != seed or metadata.get('cfg', CFG) != CFG:
            raise ValueError('Completed centralized run has different settings')
        return 0
    if len(y) < CFG['bs'] or len(X) != len(y):
        raise ValueError('Centralized training requires at least one complete batch')
    torch.manual_seed(seed)
    model = D.make_net(CFG['net']).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=CFG['lr'])
    Xg, yg = torch.from_numpy(X).to(device), torch.from_numpy(y).to(device)
    steps = len(y) // CFG['bs']
    start, metrics = 0, []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved['seed'] != seed or saved['cfg'] != CFG or saved.get('n_train', len(y)) != len(y):
            raise ValueError('Centralized checkpoint has different inputs or settings')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['opt'])
        start, metrics = saved['epoch'], saved['metrics']
        if 'rng' in saved:
            torch.set_rng_state(saved['rng'].cpu())
        if device.startswith('cuda') and 'cuda_rng' in saved:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start, CFG['epochs']):
        began = time.time()
        generator = torch.Generator(device=device).manual_seed(seed * 1000 + epoch)
        permutation = torch.randperm(len(y), device=device, generator=generator)
        model.train()
        total = 0.0
        for batch in range(steps):
            indices = permutation[batch * CFG['bs']:(batch + 1) * CFG['bs']]
            loss = nn.functional.cross_entropy(model(Xg[indices]), yg[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite centralized loss at epoch {epoch + 1}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        record = dict(epoch=epoch + 1, train_loss=total / steps, sec=round(time.time() - began, 1))
        if (epoch + 1) % evaluate_every == 0 or epoch + 1 == CFG['epochs']:
            record.update(D.evaluate(model, device))
        metrics.append(record)
        state = dict(model=model.state_dict(), opt=optimizer.state_dict(), epoch=epoch + 1,
                     metrics=metrics, cfg=CFG, seed=seed, n_train=len(y), rng=torch.get_rng_state())
        if device.startswith('cuda'):
            state['cuda_rng'] = torch.cuda.get_rng_state_all()
        temporary = checkpoint.with_suffix('.tmp')
        torch.save(state, temporary)
        os.replace(temporary, checkpoint)
        D.write_json(status.with_suffix('.progress.json'),
                     dict(done=epoch + 1, total=CFG['epochs'], updated=D.now()))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    os.replace(temporary, output)
    D.write_json(done, dict(seed=seed, cfg=CFG, n_train=len(y), final=metrics[-1], finished=D.now()))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    args = parser.parse_args(argv)
    X, y = D.load_train()
    return fit(args.seed, X, y,
               DATA_ROOT / f'derived/central_c24/seed{args.seed}/ckpt.pt',
               REPO_ROOT / f'results/model_selection/models/central/seed{args.seed}/CAPTURE-24/G_sbn.pt',
               REPO_ROOT / f'results/model_selection/units/central_{args.seed}', device=args.device)


if __name__ == '__main__':
    sys.exit(main())
