"""Per-batch inference speed + GPU memory (FP32, single GPU or CPU)."""
import argparse, json, time
import torch
from model import NewTypePhysicalAI, Ensemble, resolve_device, ensure_fp32
from predict import load_ensemble


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='new_ai_weights.pt')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--batches', default='1,8,32,128,512')
    ap.add_argument('--repeats', type=int, default=50)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    device = resolve_device(args.device)
    try:
        model = load_ensemble(args.weights, device)
    except FileNotFoundError:
        model = ensure_fp32(Ensemble([NewTypePhysicalAI()])).to(device).eval()
    rows = []
    for bs in [int(x) for x in args.batches.split(',')]:
        x = torch.randn(bs, 16, 4, device=device)
        with torch.no_grad():
            for _ in range(5):
                model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.repeats
        row = dict(batch=bs, ms_per_batch=round(dt * 1e3, 3),
                   samples_per_sec=round(bs / dt, 1))
        if device.type == 'cuda':
            row['gpu_memory'] = dict(
                device=torch.cuda.get_device_name(0),
                allocated_mib=round(torch.cuda.memory_allocated() / 2**20, 2),
                reserved_mib=round(torch.cuda.memory_reserved() / 2**20, 2),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))
        else:
            row['gpu_memory'] = None
        rows.append(row); print(row)
    result = dict(device=str(device), dtype='float32', rows=rows)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
