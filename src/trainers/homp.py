from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.baselines import hickok, jones
from src.models.homp import HOMP, encode


def graphs(folder):
    files = sorted(folder.glob('*.pt'))
    if not files:
        raise FileNotFoundError(f'No graphs in {folder}. Run generate_data.py first.')
    for path in files:
        print(f'Encoding {path}', flush=True)
        data = torch.load(path, map_location='cpu', weights_only=False)
        graph = data['graph']
        edges = graph.edge_index.numpy()
        src, dst = edges.T if edges.shape[1] == 2 else edges
        r = graph.edge_attr.numpy().ravel()
        if not np.all(np.bincount(src, minlength=graph.num_nodes) == 256):
            raise ValueError(f'{path} needs 256 outgoing edges per node. Regenerate with --k 256.')
        order = np.lexsort((r, src)).reshape(-1, 256)
        ids, lengths = dst[order], r[order]
        yield path.stem, graph.y.float().flatten(), ids, lengths, data


def load(folder):
    for name, truth, ids, lengths, data in graphs(folder):
        x, scale = encode(ids, lengths)
        yield name, x, scale, truth, ids, lengths, data


def save_predictions(out, name, truth, pred, ids, lengths, data):
    with threadpool_limits(limits=1, user_api='blas'):
        scores = dict(homp=pred, hickok=hickok(ids, lengths))
        if 'coords' in data and not data.get('geodesic', name.startswith('poincare')):
            scores['jones'] = jones(data['coords'])
        else:
            print(f'{name}: Jones requires a Euclidean embedding')
    np.savez(out / (name + '.npz'), truth=truth.numpy(), coords=data.get('coords', []), **scores)
    print(name, 'MSE', {k: float(np.mean((v - truth.numpy())**2)) for k, v in scores.items()}, flush=True)


def run_surface(args):
    if args.architecture in ('edge_gat', 'pair_gat', 'homp_control'):
        from src.homp2d.train_attention import WEIGHTS, load as load_attention

        torch.set_num_threads(4)
        name = {'edge_gat': 'gat', 'homp_control': 'control'}.get(args.architecture, 'pair_gat')
        checkpoint = args.checkpoint or WEIGHTS / f'{name}_53.pt'
        net = load_attention(checkpoint, expected=name)
        print(f'{name} on the full graph, checkpoint {checkpoint}', flush=True)
    elif args.architecture == 'whole':
        from src.homp2d.whole import DEFAULT, WholeHOMP

        torch.set_num_threads(4)
        checkpoint = args.checkpoint or DEFAULT
        net = WholeHOMP.load(checkpoint)
        print(f'Whole-graph HOMP, single forward pass, checkpoint {checkpoint}', flush=True)
    else:
        from src.homp2d.model import SELECTED, SurfaceHOMP

        torch.set_num_threads(1)
        net = SurfaceHOMP(args.checkpoint or SELECTED)
        print(f'Archived surface HOMP, seed {net.seed}, frozen weights (CPU)', flush=True)

    out = Path(args.save_dir) / args.exp_name
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, truth, ids, lengths, data in graphs(Path(args.data_dir) / 'val'):
        pred = net.predict(ids, lengths)
        errors.append((pred - truth.numpy()) ** 2)
        save_predictions(out, name, truth, pred, ids, lengths, data)
    print(f'Pooled validation RMSE {np.sqrt(np.mean(np.concatenate(errors))):.6g}')


def run(args):
    root = Path(args.data_dir)
    out = Path(args.save_dir) / args.exp_name
    (out / 'nn').mkdir(parents=True, exist_ok=True)
    device = args.device
    net = HOMP().to(device)
    val = list(load(root / 'val'))

    @torch.no_grad()
    def predict(x, scale):
        return net(x.to(device), scale.to(device))[0].cpu()

    # Epoch zero is the bundled fit. Keep it if validation never improves.
    if args.epochs:
        train = [batch[1:4] for batch in load(root / 'train')]
        x, scale, y = [torch.cat(t).to(device) for t in zip(*train)]
        opt = torch.optim.AdamW(net.parameters(), lr=args.learning_rate, weight_decay=.003)
    best = float('inf')
    for epoch in range(args.epochs + 1):
        if epoch:
            net.train()
            for idx in torch.randperm(len(y)).split(args.batch_size):
                s = scale[idx]
                pred, _ = net(x[idx], s)
                loss = torch.nn.functional.smooth_l1_loss(pred, y[idx], beta=.45)
                loss += .28 * torch.nn.functional.smooth_l1_loss(pred*s, y[idx]*s, beta=.55)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
        net.eval()
        preds = [predict(v, s) for _, v, s, *_ in val]
        mse = torch.cat([p - b[3] for p, b in zip(preds, val)]).square().mean().item()
        print(f'Epoch {epoch} validation MSE {mse:.6g}', flush=True)
        if mse < best:
            best, selected = mse, preds
            torch.save({'model': net.state_dict(), 'epoch': epoch}, out / 'nn/best_val.pt')

    for pred, (name, _, _, truth, ids, lengths, data) in zip(selected, val):
        save_predictions(out, name, truth, pred.numpy(), ids, lengths, data)
