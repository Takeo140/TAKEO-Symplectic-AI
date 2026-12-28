# TAKEO Symplectic AI

Symplectic Quantum-Complex Physical AI. A new seed started 2026-12-20,
building on the Takeo140 repositories as base material:

- **TAKEO-Discrete-Physical-AI / TAKEO Unified Physical AI** — discrete
  complex algebra, gated complex scan, and warm-start weights
  (`unified_weights.pt` from that repo; shared tensors copied, new
  channels zero/near-identity initialized, then fine-tuned).
- **tiny-physical-transformer** — quantum-discrete data re-uploading
  form and physical Transformer attention.
- **tiny-physical-ai / tiny-english-transformer** — the same five
  synthetic physical systems and held-out evaluation protocol.

## What is new

1. **Derivative-jet encoding** — state + 1st/2nd/3rd finite differences
   as complex channels (Unified used state + 1st difference only).
2. **Symplectic latent integrator** — split latent (q, p) advanced by
   learned leapfrog kick-drift-kick steps after the gated complex scan.
   A structure prior from Hamiltonian mechanics, not a conservation proof.
3. **Cubic residual term** — learnable correction toward cubic
   extrapolation on top of Unified's quadratic-blend baseline.
4. **Rollout-consistency loss** — multi-step autoregressive loss during
   training, aimed at Unified's weak 10-step rollout (RMSE 0.0458).

Quantum-discrete layers are ordinary complex linear algebra on classical
hardware; no quantum hardware is used. FP32 throughout. CPU and a single
NVIDIA CUDA GPU are both supported with automatic switching
(`--device auto|cpu|cuda`; requesting CUDA without a GPU errors rather
than silently falling back).

## Results

Measured on the same held-out set as TAKEO Unified (250 trajectories,
seed 999, window 16, 36,000 windows, five synthetic systems), CPU FP32,
2-member ensemble, 137,822 parameters/member, warm-started from Unified
weights and fine-tuned 4 epochs (SGD, detached rollout-consistency loss):

| Model | Test RMSE | Rollout-10 RMSE |
|---|---:|---:|
| **Symplectic AI seed 1 (ensemble)** | **0.000615** | **0.0428** |
| TAKEO Unified Physical AI (ensemble) | 0.000664 | 0.0458 |
| Cubic extrapolation | 0.007844 | — |
| Quadratic extrapolation | 0.011298 | — |
| Persistence | 0.066586 | — |

Member test RMSE: 0.000713 / 0.000781. Full record in `metrics.json`.
Single-GPU size: ~1.1 MB FP32 weights for the 2-member ensemble;
`benchmark.py --device cuda` measures batch speed and GPU memory on a
real NVIDIA GPU (not measured here — this environment has no GPU).

**Limits:** synthetic systems only; no real-world or out-of-distribution
validation; no comparison with large industrial physical AI. Warm-started
from Unified weights, so this seed's numbers are not from-scratch.

## Run

```bash
pip install torch numpy   # CPU or CUDA build
python train.py --device auto --warm-start /path/to/unified_weights.pt  # as trained
# (omit --warm-start to train from scratch)
python predict.py --device auto --system pendulum
python benchmark.py --device auto
python -m pytest tests -q
```

## License

Apache-2.0. Author: Takeo Yamamoto.

## Proof
Machine-checked invariants of the arithmetic core are in [proof/](proof/README.md). Learning and accuracy are measured, not proved.




## Maintenance Status & Disclaimer

This repository is published **as-is for archival and reference purposes only**. It is not actively maintained and will not receive future updates.

- **Issues & Pull Requests:** Not accepted. Bug reports, feature requests, and PRs will not be reviewed or merged.
- **Provenance & Verification:** Code and documentation in this repository include AI-generated content. Real-world physical behavior and safety constraints have not been verified.
- **Liability:** Provided "AS IS" without warranty of any kind. Use, modify, and redistribute at your own risk. You are free to fork this repository and continue development independently.
- **License:** Apache License 2.0
