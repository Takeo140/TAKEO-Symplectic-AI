"""Train + honestly evaluate TAKEO New-Type AI seed 1.

Same five synthetic systems and same held-out protocol as TAKEO Unified
Physical AI (250 trajectories, seed 999, window 16, 36,000 windows), so
RMSE is directly comparable with the Unified baseline 0.000664.
Synthetic systems only; no real-world validation.
"""
import argparse, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from physics import make_dataset
from model import (NewTypePhysicalAI, Ensemble, count_parameters,
                   resolve_device, ensure_fp32, warm_start_from_unified)

torch.set_num_threads(4)
WINDOW = 16


def windows(data, stride=1, horizon=1):
    xs, ys = [], []
    for t in range(WINDOW, data.shape[1] - horizon + 1, stride):
        xs.append(data[:, t - WINDOW:t])
        ys.append(data[:, t:t + horizon])
    x = np.stack(xs, 1).reshape(-1, WINDOW, 4)
    y = np.stack(ys, 1).reshape(-1, horizon, 4)
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32))


def evaluate(model, x, y, bs=1024):
    model.eval(); se = 0.0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            se += F.mse_loss(model(x[i:i+bs]), y[i:i+bs], reduction='sum').item()
    mse = se / y.numel()
    return mse, math.sqrt(mse)


def rollout_rmse(model, data, horizon=10):
    model.eval()
    device = next(model.parameters()).device
    seq = torch.tensor(data[:, :WINDOW].copy(), dtype=torch.float32, device=device)
    preds = []
    with torch.no_grad():
        for _ in range(horizon):
            p = model(seq)
            preds.append(p.cpu().numpy())
            seq = torch.cat((seq[:, 1:], p.unsqueeze(1)), 1)
    pred = np.stack(preds, 1)
    true = data[:, WINDOW:WINDOW + horizon]
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def train_one(seed, epochs, x_tr, y_tr, x_va, y_va, device, cfg, rollout_w, warm=None, lr=8e-4):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    model = ensure_fp32(NewTypePhysicalAI(**cfg))
    if warm is not None:
        print(f'warm-start copied {warm_start_from_unified(model, warm)} tensors '
              'from TAKEO Unified (Takeo140 repo weights)')
    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    n = len(x_tr); bs = 512
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, best_state = 1e9, None
    g = torch.Generator().manual_seed(seed)
    horizon = y_tr.shape[1]
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            seq, target = x_tr[idx], y_tr[idx]
            pred, reg = model(seq, return_reg=True)
            loss = F.mse_loss(pred, target[:, 0]) + 1e-4 * reg
            if rollout_w > 0 and horizon > 1:
                # rollout-consistency on a subset (compute budget)
                # detached rollout (DAgger-style): train one-step on the
                # model's own predicted states without backprop through
                # time, which destabilizes the warm-started model
                s, w = seq[:64].detach(), rollout_w
                for hstep in range(1, horizon):
                    with torch.no_grad():
                        nxt = model(s)
                    s = torch.cat((s[:, 1:], nxt.unsqueeze(1)), 1).detach()
                    loss = loss + w * F.mse_loss(model(s), target[:64, hstep])
                    w *= 0.7
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        _, va = evaluate(model, x_va, y_va)
        if va < best:
            best = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"seed {seed} epoch {ep+1}/{epochs} val_rmse {va:.6f} best {best:.6f}", flush=True)
    model.load_state_dict(best_state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--trajectories', type=int, default=1200)
    ap.add_argument('--members', type=int, default=2)
    ap.add_argument('--d', type=int, default=48)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--qlayers', type=int, default=3)
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--rollout-weight', type=float, default=0.3)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out-prefix', default='')
    ap.add_argument('--warm-start', default='', help='path to TAKEO Unified unified_weights.pt (Takeo140/TAKEO-Discrete-Physical-AI) for warm-start; empty = from scratch')
    ap.add_argument('--lr', type=float, default=2.0)
    args = ap.parse_args()
    device = resolve_device(args.device)
    print(f'device: {device} dtype: float32')
    t0 = time.time()
    train_data = make_dataset(args.trajectories, 160, seed=7)
    val_data = make_dataset(250, 160, seed=1234)
    test_data = make_dataset(250, 160, seed=999)
    x_tr, y_tr = windows(train_data, stride=args.stride, horizon=3)
    x_va, y_va = windows(val_data)
    x_te, y_te = windows(test_data)
    y_va, y_te = y_va[:, 0], y_te[:, 0]
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_va, y_va = x_va.to(device), y_va.to(device)
    x_te, y_te = x_te.to(device), y_te.to(device)
    print(f"train windows {len(x_tr)} test windows {len(x_te)}")
    cfg = dict(d=args.d, layers=args.layers, qlayers=args.qlayers, heads=4)

    warm_states = []
    if args.warm_start:
        ck = torch.load(args.warm_start, map_location='cpu', weights_only=True)
        warm_states = ck['state_dicts']
    members, member_metrics = [], []
    for seed in range(args.members):
        warm = warm_states[seed % len(warm_states)] if warm_states else None
        m, best_va = train_one(seed, args.epochs, x_tr, y_tr, x_va, y_va,
                               device, cfg, args.rollout_weight, warm=warm, lr=args.lr)
        mse, rmse = evaluate(m, x_te, y_te)
        member_metrics.append(dict(seed=seed, val_rmse=best_va, test_mse=mse,
                                   test_rmse=rmse,
                                   rollout10_rmse=rollout_rmse(m, test_data)))
        members.append(m)
        print(member_metrics[-1], flush=True)

    ens = Ensemble(members)
    ens_mse, ens_rmse = evaluate(ens, x_te, y_te)
    last, p1, p2, p3 = x_te[:, -1], x_te[:, -2], x_te[:, -3], x_te[:, -4]
    baselines = {}
    for name, p in [('persistence', last),
                    ('linear_extrapolation', 2 * last - p1),
                    ('quadratic_extrapolation', 3 * last - 3 * p1 + p2),
                    ('cubic_extrapolation', 4 * last - 6 * p1 + 4 * p2 - p3)]:
        mse = F.mse_loss(p, y_te).item()
        baselines[name] = dict(mse=mse, rmse=math.sqrt(mse))

    metrics = dict(
        model="TAKEO New-Type AI seed 1 (derivative-jet + quantum-discrete "
              "re-uploading + physical transformer + symplectic latent "
              "integrator + cubic residual, rollout-consistency loss)",
        parameters_per_member=count_parameters(members[0]),
        members=args.members, config=cfg,
        train_trajectories=args.trajectories, epochs=args.epochs,
        stride=args.stride, rollout_weight=args.rollout_weight,
        test="250 trajectories, seed 999, window 16, 36000 windows "
             "(same held-out set as TAKEO Unified Physical AI)",
        member_metrics=member_metrics,
        ensemble=dict(test_mse=ens_mse, test_rmse=ens_rmse,
                      rollout10_rmse=rollout_rmse(ens, test_data)),
        baselines=baselines,
        unified_baseline_rmse=0.000664, warm_start=args.warm_start,
        unified_baseline_rollout10_rmse=0.0458,
        device=str(device), dtype='float32',
        train_seconds=round(time.time() - t0, 1),
        limits="Synthetic systems only; no real-world or out-of-distribution "
               "validation; no comparison with large industrial physical AI.",
    )
    with open(args.out_prefix + 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    torch.save(dict(state_dicts=[{k: v.detach().cpu() for k, v in m.state_dict().items()}
                                 for m in members], config=cfg),
               args.out_prefix + 'new_ai_weights.pt')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
