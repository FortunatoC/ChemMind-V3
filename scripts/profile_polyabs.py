"""Profile the V3.6 vectorized PolyabsAdapter branch at batch=64 (Lever 3).

V3.5 ran the residual adapter on ALL rows then masked it; V3.6 runs it on
POLYABS ROWS ONLY (index_select -> adapter -> index_copy). This times the
adapter computation both ways across polyabs fractions, plus the full-forward
latency / samples-per-second of the vectorized model.

CPU sanity run:
    uv run --no-sync python scripts/profile_polyabs.py --device cpu --t 96 --repeats 5

Real RTX 4060 numbers (the ones that map to the sps metric):
    uv run --no-sync python scripts/profile_polyabs.py --device cuda --batch 64 --t 256
"""

from __future__ import annotations

import argparse
import sys
import time


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="profile_polyabs",
        description="V3.6 vectorized PolyabsAdapter branch profiler.",
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--t", type=int, default=256, help="sequence length axis")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args(argv)

    import torch

    from chemmind.config import ModelConfig
    from chemmind.model import ChemMindNet

    device = torch.device(
        args.device if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = ModelConfig(use_polyabs_head=True)
    net = ChemMindNet(cfg).to(device).eval()
    assert net.polyabs_head is not None
    B, T = args.batch, args.t
    torch.manual_seed(0)
    buckets = torch.randint(1, cfg.num_buckets, (B, T, 6), device=device)
    byte_ids = torch.randint(1, 257, (B, T, cfg.max_bytes), device=device)
    seq_len = torch.full((B,), T, dtype=torch.long, device=device)

    with torch.no_grad():
        h = net.encode(buckets, byte_ids)
        span_feats, _ = net.spans(h, seq_len, None)
    K = span_feats.shape[1]

    def timeit(fn) -> float:
        with torch.no_grad():
            for _ in range(args.warmup):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / args.repeats * 1000.0  # ms

    print(f"device={device} batch={B} T={T} K={K} d_span={cfg.d_span} "
          f"repeats={args.repeats}")
    print("adapter forward (the vectorized part): ALL rows (V3.5) vs "
          "POLYABS-only (V3.6)")
    t_all = timeit(lambda: net.polyabs_head(span_feats))
    for f in (0.25, 0.5, 0.75, 1.0):
        P = max(1, int(B * f))
        poly_idx = torch.arange(P, device=device)
        t_poly = timeit(
            lambda: net.polyabs_head(span_feats.index_select(0, poly_idx))
        )
        print(f"  polyabs_frac={f:.2f} (P={P:>2}): all={t_all:7.2f}ms "
              f"polyabs-only={t_poly:7.2f}ms  speedup={t_all / max(t_poly, 1e-9):.2f}x")

    poly = torch.zeros(B, dtype=torch.bool, device=device)
    poly[: B // 2] = True
    t_fwd = timeit(lambda: net(buckets, byte_ids, seq_len, None, polyabs_mask=poly))
    t_gen = timeit(lambda: net(buckets, byte_ids, seq_len, None, polyabs_mask=None))
    sps_fwd = B / (t_fwd / 1000.0) if t_fwd > 0 else 0.0
    sps_gen = B / (t_gen / 1000.0) if t_gen > 0 else 0.0
    print(f"full forward (50% polyabs): {t_fwd:.2f}ms -> {sps_fwd:.0f} samples/s")
    print(f"full forward (general only): {t_gen:.2f}ms -> {sps_gen:.0f} samples/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())