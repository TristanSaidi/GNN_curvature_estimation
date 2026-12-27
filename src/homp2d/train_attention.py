"""Controlled whole-graph experiments. Model selection sees no toroidal data."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from .attention_data import FAMILIES, make_graphs
from .whole import WholeHOMP

MODELS = ("control", "gat", "pair_gat")
WEIGHTS = Path(__file__).with_name("weights") / "attention"


def build(name):
    if name == "control":
        return WholeHOMP()
    from .attention import GraphAttention
    if name not in MODELS:
        raise ValueError(name)
    return GraphAttention(pair_messages=name == "pair_gat")


def load(path, expected=None):
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["experiment"] != "attention_v1" or item["families"] != FAMILIES:
        raise ValueError("Wrong experiment or training families")
    if expected is not None and item["model"] != expected:
        raise ValueError(f"Expected {expected} checkpoint, got {item['model']}")
    net = build(item["model"])
    net.load_state_dict(item["state"])
    return net.eval()


@torch.no_grad()
def evaluate(model, groups):
    model.eval()
    return np.array([[(model(i, d) - y).square().mean().item() for i, d, y in group]
                     for group in groups])


def fit(name, train, val, seed, epochs, out):
    path = out / f"{name}_{seed}.pt"
    if path.exists():
        raise FileExistsError(f"{path} exists. Choose a new --out directory.")
    torch.manual_seed(seed)
    model = build(name)
    sampler = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best, history = np.inf, []
    print(f"{name} seed {seed}, {sum(p.numel() for p in model.parameters())} parameters", flush=True)
    for epoch in range(1, epochs+1):
        model.train()
        losses = []
        orders = [torch.randperm(len(g), generator=sampler) for g in train]
        for batch in zip(*orders):
            graphs = [g[j] for g, j in zip(train, batch)]
            opt.zero_grad(set_to_none=True)
            pred = model.batch([(ids, d) for ids, d, _ in graphs])
            loss = (torch.cat(pred) - torch.cat([y for _, _, y in graphs])).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        scheduler.step()
        err = evaluate(model, val)
        score = float(np.sqrt(err.mean()))
        history.append(dict(epoch=epoch, train=float(np.sqrt(np.mean(losses))), selection=score,
                            groups=np.sqrt(err.mean(1)).tolist()))
        if score < best:
            best, chosen, state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"{name} {epoch} train {history[-1]['train']:.4f} selection {score:.4f} "
                  f"best {best:.4f} groups {np.sqrt(err.mean(1)).round(3)}", flush=True)
    torch.save(dict(experiment="attention_v1", model=name, seed=seed, epochs=epochs,
                    families=FAMILIES, history=history, chosen=chosen, state=state), path)
    print(f"Saved {path} epoch {chosen} RMSE {best:.5f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, nargs="+", default=list(MODELS))
    p.add_argument("--seed", type=int, nargs="+", default=[47, 53, 71])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--out", type=Path, default=Path("outputs/attention-refit"))
    args = p.parse_args()
    if args.epochs < 1:
        p.error("Need at least one epoch")
    torch.set_num_threads(4)
    args.out.mkdir(exist_ok=True, parents=True)
    train, val = make_graphs("fit"), make_graphs("selection")
    for seed in args.seed:
        for name in args.model:
            fit(name, train, val, seed, args.epochs, args.out)


if __name__ == "__main__":
    main()
