"""Supplementary measurement: per-step cost of each sampler, without the LM.

On the shared cluster node, per-step times measured inside exp1 at top-p = 1.0
were disturbed by CPU thread contention (even plain random sampling took
10-100 ms/step there). This script times the samplers alone, single-threaded,
on Zipf-shaped distributions of a given candidate-set size.

    python -m analysis.method_bench --out results/summary/method_bench.csv
"""
import argparse
import csv
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stego import methods as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000, 151643])
ap.add_argument("--methods", nargs="+", default=["random", "hc", "discop_base", "discop", "sparsamp", "ads"])
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--zipf", type=float, default=1.1)
ap.add_argument("--out", default="results/summary/method_bench.csv")
a = ap.parse_args()

torch.set_num_threads(1)
KW = {"hc": {"k": 3}, "sparsamp": {"block_size": 32}, "ads": {"length": 9}}
rows = []
for n in a.sizes:
    base = 1.0 / torch.arange(1, n + 1, dtype=torch.float64) ** a.zipf
    dists = []
    g = torch.Generator().manual_seed(n)
    for _ in range(a.steps):
        # random multiplicative noise, then sort descending, as the LM wrapper does
        q = base * torch.exp(0.3 * torch.randn(n, generator=g, dtype=torch.float64))
        q = torch.sort(q / q.sum(), descending=True).values
        dists.append(q.to(torch.float32) if n > 0 else q)
    H = float(sum(-(d.double() * torch.log2(d.double().clamp_min(1e-300))).sum() for d in dists) / len(dists))
    for m in a.methods:
        bits = "".join(random.Random(1).choice("01") for _ in range(20000))
        enc, _ = M.make(m, bits, seed=12345, **KW.get(m, {}))
        enc.step(dists[0])  # warm-up
        t0 = time.perf_counter()
        for d in dists[1:]:
            enc.step(d)
        ms = (time.perf_counter() - t0) * 1000 / (len(dists) - 1)
        rows.append({"candidates": n, "entropy": round(H, 3), "method": m, "ms_per_step": round(ms, 4)})
        print(rows[-1], flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
