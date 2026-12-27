"""Fit radius HOMP on the non-toroidal training and model-selection surfaces."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .attention_data import FAMILIES, deformed, sample
from .radius import RADII, RadiusHOMP, neighborhoods

SEEDS = (47, 53, 71)


def dataset(split, radii):
    count = {"fit": 12, "selection": 4}[split]
    groups = []
    for slot, family in enumerate(FAMILIES):
        group = []
        for q in range(count):
            # All 1,023 other points, including the more distant disk neighbors.
            if family == "deformed":
                ids, d, y = deformed(split, 2*q + slot - 4, 1024, 1023)
            else:
                ids, d, y = sample(family, split, q, 1024, 1023)
            group.append((neighborhoods(ids, d, radii), torch.tensor(y, dtype=torch.float32)))
        groups.append(group)
    return groups


@torch.no_grad()
def evaluate(model, groups):
    model.eval()
    return np.array([[(model(g) - y).square().mean().item() for g, y in group]
                     for group in groups])


def fit(name, train, val, seed, epochs, out):
    path = out / f"{name}_{seed}.pt"
    if path.exists():
        raise FileExistsError(f"{path} exists. Choose a new --out directory.")
    torch.manual_seed(seed)
    net = RadiusHOMP(RADII[name])
    sampler = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
    best, history = np.inf, []
    print(name, seed, sum(p.numel() for p in net.parameters()), "parameters", flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        orders = [torch.randperm(len(g), generator=sampler) for g in train]
        for batch in zip(*orders):
            graphs, targets = zip(*(g[j] for g, j in zip(train, batch)))
            opt.zero_grad(set_to_none=True)
            pred = net.batch(graphs)
            loss = (torch.cat(pred) - torch.cat(targets)).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        err = evaluate(net, val)
        score = float(np.sqrt(err.mean()))
        if not np.isfinite(score):
            raise ValueError("Validation failed")
        history.append(dict(epoch=epoch, train=float(np.sqrt(np.mean(losses))), selection=score,
                            groups=np.sqrt(err.mean(1)).tolist()))
        if score < best:
            best, chosen, state = score, epoch, copy.deepcopy(net.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"{name} {seed} epoch {epoch} val {score:.5f} best {best:.5f} at {chosen}", flush=True)
    torch.save(dict(experiment="radius_v1", model=name, radii=net.radii, seed=seed,
                    epochs=epochs, families=FAMILIES, history=history, chosen=chosen, state=state), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RADII, nargs="+", default=list(RADII))
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path("outputs/radius-refit"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Need at least one epoch")
    torch.set_num_threads(4)
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.model:
            train = dataset("fit", RADII[name])
            val = dataset("selection", RADII[name])
            for seed in args.seed:
                fit(name, train, val, seed, args.epochs, args.out)


if __name__ == "__main__":
    main()
