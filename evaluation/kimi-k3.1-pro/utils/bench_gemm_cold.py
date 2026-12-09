#!/usr/bin/env python3
"""BF16 GEMMs of one Kimi-K3.1-Pro TP8 rank at decode batch sizes, on cold weights:
torch (hipBLASLt, what AITER's tgemm falls back to without a tuned row) against tgemm
reading candidate rows.

    AITER_CONFIG_GEMM_BF16=/path/candidate.csv HIP_VISIBLE_DEVICES=0 \
        python3 utils/bench_gemm_cold.py [--shapes 7168x3584 ...] [--m 1 2 4 8] [--repeat 5]

Without AITER_CONFIG_GEMM_BF16, tgemm reads the rows AITER ships.

A decode step reads every weight of the model once, so none is in the GPU's 256 MB
cache when its GEMM runs. Here every call reads another copy of the weight, and the
copies of one shape total at least 1 GiB. Columns: GPU microseconds per call (AITER's
run_perftest), the library tgemm picked, and the largest difference of the two results
relative to the largest value.

Roughly one run_perftest in ten comes out 20% to 35% high on this host, whichever
kernel it times. So torch and tgemm are timed alternately --repeat times; the table has
the median and, after it, the highest of the repeats.
"""

import argparse
import math
import statistics

import torch
from aiter.test_common import run_perftest
from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config, tgemm

SHAPES = (
    (7168, 3584),
    (7168, 1536),
    (2112, 7168),
    (2304, 1536),
    (4096, 1536),
    (6144, 7168),
    (1536, 7168),
    (163840, 7168),
)
POOL_BYTES = 1 << 30
BF16 = str(torch.bfloat16)


def rotating(fn, x: torch.Tensor, weights: list):
    calls = 0

    def call():
        nonlocal calls
        calls += 1
        return fn(x, weights[calls % len(weights)])

    return call


def tgemm_mm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return tgemm.mm(x, weight, None, otype=x.dtype)


def timed(x: torch.Tensor, weights: list, repeat: int) -> tuple:
    torch_us, tgemm_us = [], []
    for _ in range(repeat):
        torch_us.append(
            run_perftest(rotating(torch.nn.functional.linear, x, weights))[1]
        )
        tgemm_us.append(run_perftest(rotating(tgemm_mm, x, weights))[1])
    return torch_us, tgemm_us


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", nargs="+", default=[f"{n}x{k}" for n, k in SHAPES])
    parser.add_argument("--m", type=int, nargs="+", default=[1, 2, 3, 4, 5, 8])
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(0)
    print(
        "| N | K | M | copies | torch us (max) | tgemm us (max) | tgemm / torch "
        "| tgemm library | max rel diff |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|:---|---:|")
    for shape in args.shapes:
        n, k = (int(v) for v in shape.split("x"))
        copies = max(2, math.ceil(POOL_BYTES / (n * k * 2)))
        weights = [
            torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
            for _ in range(copies)
        ]
        for m in args.m:
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            config = get_GEMM_A16W16_tuned_config(m, n, k, False, BF16, BF16)
            library = "default" if config is None else config["libtype"]
            torch_runs, tgemm_runs = timed(x, weights, args.repeat)
            torch_us = statistics.median(torch_runs)
            tgemm_us = statistics.median(tgemm_runs)
            ref = torch.nn.functional.linear(x, weights[0]).float()
            out = tgemm_mm(x, weights[0]).float()
            diff = float((out - ref).abs().max() / ref.abs().max())
            print(
                f"| {n} | {k} | {m} | {copies} | {torch_us:.1f} ({max(torch_runs):.1f}) "
                f"| {tgemm_us:.1f} ({max(tgemm_runs):.1f}) | {tgemm_us / torch_us:.2f} "
                f"| {library} | {diff:.1e} |",
                flush=True,
            )
        del weights


if __name__ == "__main__":
    main()
