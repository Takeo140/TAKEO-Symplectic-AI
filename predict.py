"""Predict next state with TAKEO New-Type AI seed 1 (CPU/GPU auto-switch)."""
import argparse
import numpy as np
import torch
from physics import simulate, SYSTEMS
from model import NewTypePhysicalAI, Ensemble, resolve_device, ensure_fp32


def load_ensemble(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    members = []
    for sd in ckpt['state_dicts']:
        m = ensure_fp32(NewTypePhysicalAI(**ckpt['config']))
        m.load_state_dict(sd)
        members.append(m.to(device).eval())
    return Ensemble(members).to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='new_ai_weights.pt')
    ap.add_argument('--system', default='pendulum', choices=SYSTEMS)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    device = resolve_device(args.device)
    model = load_ensemble(args.weights, device)
    traj = simulate(args.system, steps=17, rng=np.random.default_rng(0))
    seq = torch.tensor(traj[:16][None], dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = model(seq)[0].cpu().numpy()
    print(f'device: {device} system: {args.system}')
    print('predicted:', np.round(pred, 4).tolist())
    print('actual   :', np.round(traj[16], 4).tolist())


if __name__ == '__main__':
    main()
