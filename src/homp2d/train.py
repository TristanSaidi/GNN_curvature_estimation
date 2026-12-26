"""Fit the two-stage surface model from the original synthetic training distribution."""

import argparse
import copy
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import surfaces
from .model import Multiscale, Rich, encode, summarize

LOCAL = [*range(24), *range(40, 88)]
LOCAL_VAL = range(24, 28)
SMOOTH = [*range(28, 36), *range(88, 104)]
SMOOTH_VAL = range(36, 40)
EXTRA = range(80, 104)


def simulate(job):
    kind, j = job
    torch.set_num_threads(1)
    rows = {}
    smooth = kind != "local"

    def save(tag, ids, lengths, truth, candidates):
        # Repeat the same roots across the four views of each surface.
        rng = np.random.default_rng([46181, j])
        roots = rng.choice(candidates, 12 if smooth else 128, replace=False)
        x, d = encode(ids, lengths, roots, smooth=smooth)
        rows[tag] = x.numpy(), d.numpy(), truth[roots]

    with threadpool_limits(limits=1, user_api="blas"):
        if kind == "extra":
            ids, lengths, truth = surfaces.sample(j)
            x, d = encode(ids, lengths, np.arange(len(truth)))
            rows[f"extra{j}"] = x.numpy(), d.numpy(), truth
        else:
            surfaces.train_case(j, save)
    return rows


def dataset(pool, indices, stage, extra=()):
    jobs = [(stage, j) for j in indices] + [("extra", j) for j in extra]
    records = {}
    for i, result in enumerate(pool.map(simulate, jobs), 1):
        records.update(result)
        if i % 10 == 0 or i == len(jobs):
            print(f"{stage}: {i}/{len(jobs)} surfaces", flush=True)
    keys = [f"tr{j}_{c}" for c in "CGXD" for j in indices] + [f"extra{j}" for j in extra]
    return tuple(torch.as_tensor(np.concatenate(values), dtype=torch.float32)
                 for values in zip(*(records[key] for key in keys)))


def fit_local(seed, train, validation):
    X, _, y = train
    V, _, vy = validation
    torch.manual_seed(seed)
    net = Rich()
    net.mean.copy_(X[:, :, 13:].mean((0, 1)))
    net.spread.copy_(X[:, :, 13:].std((0, 1)).clamp_min(0.01))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0001)
    best = float("inf")
    hist = []
    gen = torch.Generator().manual_seed(seed * 641)
    epochs = 64
    for e in range(epochs):
        if e % 4 == 0:
            # Preserve the original generator state, even with just one scale.
            phase = torch.randint(1, (len(y),), generator=gen)
        opt.param_groups[0]["lr"] = (
            0.00006 + 0.002 * (1 + math.cos(math.pi * e / epochs)) / 2
        )
        for b in torch.randperm(len(y), generator=gen).split(512):
            u = net.compiled(X[b, phase[b]])
            loss = torch.nn.functional.smooth_l1_loss(u, y[b], beta=0.015)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            err = net.compiled(V.flatten(0, 1)).reshape(4, -1, 1) - vy.view(4, -1, 1)
            scores = err.square().mean(1).sqrt()
            rmse = err.square().mean().sqrt().item()
            hist.append([e + 1, rmse, scores.tolist()])
            val_score = scores.mean().item()
            if val_score < best:
                best = val_score
                state = copy.deepcopy(net.state_dict())
                pick = e + 1

    print(f"Local validation score {best:.6f}", flush=True)
    return dict(kind="r", seed=seed, state=state, validation=hist, epoch=pick)


@torch.no_grad()
def evaluate(net, data):
    x, d, y = data
    p = torch.cat([net.compiled(z) for z in x.flatten(0, 1).split(4096)]).reshape(
        len(x), -1
    )
    return *summarize(p, x, d), y


def fit_smoother(item, train_graphs, val_graphs):
    s = item["seed"]
    torch.manual_seed(9242 + s)
    model = Rich()
    model.load_state_dict(item["state"])
    b, x, y = evaluate(model, train_graphs)
    c, v, t = evaluate(model, val_graphs)
    m = Multiscale()
    m.mu.copy_(x.mean(0))
    m.sd.copy_(x.std(0).clamp_min(1.0e-4))
    opt = torch.optim.AdamW(m.parameters(), lr=0.006, weight_decay=0.003)
    hist = []
    best = 1.0e9
    for e in range(56):
        for row in torch.randperm(len(b)).split(128):
            pred = m(b[row], x[row])
            loss = torch.nn.functional.smooth_l1_loss(pred, y[row], beta=0.018)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = (m(c, v) - t).reshape(4, -1)
            ms = err.square().mean(1)
            score = float(ms.sqrt().mean())
            hist.append([e + 1, score, ms.tolist()])
            if score < best:
                state = copy.deepcopy(m.state_dict())
                pick = e + 1
                best = score
    item.update(average=state, avg_epoch=pick, avg_history=hist, k=256, kind="wide")
    print(f"Smoothing validation score {best:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("outputs/homp2d-fit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"wide_{args.seed}.pt"
    if path.exists():
        parser.error(f"{path} already exists. Choose another --out directory.")
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        item = fit_local(args.seed, dataset(pool, LOCAL, "local"),
                         dataset(pool, LOCAL_VAL, "local"))
        fit_smoother(item, dataset(pool, SMOOTH, "smooth", EXTRA),
                     dataset(pool, SMOOTH_VAL, "smooth"))
    torch.save(item, path)
    print(f"Saved {path} (local epoch {item['epoch']}, smoothing epoch {item['avg_epoch']})")


if __name__ == "__main__":
    main()
