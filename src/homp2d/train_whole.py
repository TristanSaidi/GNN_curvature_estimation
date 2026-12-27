"""Fit one full-graph HOMP with a family-level holdout and no pretrained weights."""

import argparse
import copy
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from .surfaces import graph
from .whole import WholeHOMP, graph_tensors

# No toroidal surfaces or fits from the archive.
# In secondary folds the torus remains excluded as well as the named family.
BASE = ("quadratic", "wave")
FOLDS = {"torus": BASE + ("sphere", "disk"), "sphere": BASE + ("disk",),
         "disk": BASE + ("sphere",), "all": BASE}


def height_field(rng, uv, family):
    """Return the height, gradient and Hessian of an open graph z=f(u,v)."""
    if family == "quadratic":
        a, b = rng.uniform(0.4, 1.65, 2)
        h = np.diag([a, rng.choice([-1, 1]) * b])
        return ((uv @ h * uv).sum(1) / 2, uv @ h, np.broadcast_to(h, (len(uv), 2, 2)))
    angle = rng.uniform(0, 2 * np.pi, 6)
    freq = rng.uniform(0.45, 2.45, 6)
    w = freq[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    a = rng.normal(0, 0.48, 6) / freq**2
    phase = uv @ w.T + rng.uniform(0, 2 * np.pi, 6)
    g = np.cos(phase) * a
    return g.sum(1), -(np.sin(phase) * a) @ w, -np.einsum("ni,ij,ik->njk", g, w, w)


def sample(family, split, index, n, degree=256):
    """One independently sampled, fully labeled graph. All folds share the same draws."""
    number = (*BASE, "sphere", "disk").index(family)
    rng = np.random.default_rng([17293, number, ("fit", "selection").index(split), index])
    if family == "disk":
        # Hyperbolic disk of unit coordinate radius with K = -1/R^2.
        r = rng.uniform(0.7, 1.8)
        angle = rng.uniform(0, 2 * np.pi, n)
        u = rng.uniform(0, 1, n) * np.sinh(rng.uniform(0.65, 1.1))**2
        xy = np.sqrt(u / (1 + u))[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
        distances = 2 * r * np.arcsinh(cdist(xy, xy) * np.sqrt(1 + u[:, None]) * np.sqrt(1 + u))
        ids = distances.argsort(1)[:, 1:degree + 1]
        return ids, np.take_along_axis(distances, ids, axis=1), np.full(n, -2 / r**2)
    if family == "sphere":
        r = rng.uniform(0.95, 2.1)
        xyz = rng.standard_normal((n, 3))
        xyz *= r / np.linalg.norm(xyz, axis=1, keepdims=True)
        y = np.full(n, 2 / r**2)
    else:
        uv = rng.uniform(-1, 1, (n, 2))
        uv += rng.uniform(-0.10, 0.10) * np.sin(np.pi * uv)
        uv *= rng.uniform(1.35, 2.6)
        f, grad, hess = height_field(rng, uv, family)
        xyz = np.column_stack([uv, f])
        y = 2 * np.linalg.det(hess) / (1 + (grad * grad).sum(1))**2
    if index % 3 == 1:
        noise = rng.uniform(0.002, 0.025) * (1 + 0.5 * np.sin(xyz[:, 0]))
        xyz += noise[:, None] * rng.standard_normal(xyz.shape)
    return *graph(xyz, degree), y


def dataset(fold, split, count, nodes):
    result = []
    for family in FOLDS[fold]:
        for index in range(count):
            # Entire directed graphs at several resolutions, including degree 256.
            degrees = (40, 64, 96, 256, 64, 40) if split == "fit" else (64, 40, 256, 96)
            ids, lengths, truth = sample(family, split, index, nodes, degrees[index % len(degrees)])
            result.append((family, *graph_tensors(ids, lengths), torch.tensor(truth, dtype=torch.float32)))
    return result


def fit(fold, seed, epochs, nodes, count, out):
    path = out / f"{fold}_{seed}.pt"
    if path.exists():
        raise FileExistsError(f"{path} exists. Supply a new directory with --out.")
    print(f"{fold=} {seed=} families={FOLDS[fold]} {nodes=} {count=}", flush=True)
    train = dataset(fold, "fit", count, nodes)
    val = dataset(fold, "selection", 4, nodes)
    torch.manual_seed(seed)
    model = WholeHOMP()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = np.inf
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = []
        per_family = [torch.randperm(count) + i * count for i in range(len(FOLDS[fold]))]
        for batch in zip(*per_family):
            graphs = [train[idx] for idx in batch]
            opt.zero_grad(set_to_none=True)
            pred = model.batch([(i, d) for _, i, d, _ in graphs])
            loss = (torch.cat(pred) - torch.cat([g[-1] for g in graphs])).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            train_loss.append(loss.item())
        schedule.step()
        model.eval()
        with torch.no_grad():
            errors = [(model(ids, d) - y).square().mean().item() for _, ids, d, y in val]
        score = np.sqrt(np.mean(errors)).item()
        history.append([epoch, np.sqrt(np.mean(train_loss)).item(), score])
        if score < best:
            best = score
            chosen = epoch
            state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            by_family = np.sqrt(np.mean(np.array(errors).reshape(-1, 4), axis=1))
            print(f"{fold} epoch {epoch}: train {history[-1][1]:.5f} selection {score:.5f} "
                  f"best {best:.5f} per family {by_family.round(3)}", flush=True)
    torch.save(dict(kind="whole", seed=seed, fold=fold, families=FOLDS[fold], nodes=nodes,
                    count=count, epochs=epochs, history=history, chosen=chosen, state=state), path)
    print(f"Saved {path} epoch {chosen}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=FOLDS, nargs="+", default=["torus"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--nodes", type=int, default=1024)
    parser.add_argument("--count", type=int, default=12, help="Training graphs per included family")
    parser.add_argument("--out", type=Path, default=Path("outputs/whole-refit"))
    args = parser.parse_args()
    if args.nodes < 257 or args.count < 1 or args.epochs < 1:
        parser.error("Use at least 257 nodes, one graph per family and one epoch")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    for fold in args.fold:
        fit(fold, args.seed, args.epochs, args.nodes, args.count, args.out)


if __name__ == "__main__":
    main()
