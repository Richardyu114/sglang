#!/usr/bin/env python3
"""The latent MoE tail of a prefill chunk on one TP rank: the replicated up projection
against the column split (KimiK3MoEHipMixin._column_split_tail), without the all-reduces.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_colsplit_tail.py [--tokens 16384]

Replicated: [T, 3584] x [7168, 3584], then up + shared + residual in one kernel.
Column split: [T, 3584] x [7168 / TP, 3584], added into this rank's columns of the
shared partial sum; after the all-reduce, + residual. GPU microseconds (AITER's
run_perftest); the RMSNorm in front is the same in both and left out.
"""

import argparse

import torch
from aiter.test_common import run_perftest

HIDDEN = 7168
LATENT = 3584


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[2048, 4096, 8192, 16384]
    )
    args = parser.parse_args()

    from sglang.srt.models.kimi_k3 import _add3

    torch.manual_seed(0)
    weight = torch.randn((HIDDEN, LATENT), dtype=torch.bfloat16, device="cuda") * 0.02
    cols = slice(0, HIDDEN // args.tp_size)
    print(f"TP{args.tp_size}: this rank's columns {cols.stop} of {HIDDEN}")
    print(
        "| tokens | replicated GEMM | add3 | column GEMM | add into columns "
        "| + residual | replicated tail | column tail | saved |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tokens in args.tokens:
        latent = torch.randn((tokens, LATENT), dtype=torch.bfloat16, device="cuda")
        shared = torch.randn((tokens, HIDDEN), dtype=torch.bfloat16, device="cuda")
        prefix = torch.randn((tokens, HIDDEN), dtype=torch.bfloat16, device="cuda")
        up = torch.nn.functional.linear(latent, weight)
        part = torch.nn.functional.linear(latent, weight[cols])

        def add_columns():
            shared[:, cols] += part

        _, full_us = run_perftest(torch.nn.functional.linear, latent, weight)
        _, add3_us = run_perftest(_add3, up, shared, prefix, prefetch_bc=True)
        _, part_us = run_perftest(torch.nn.functional.linear, latent, weight[cols])
        _, cols_us = run_perftest(add_columns)
        _, res_us = run_perftest(torch.add, shared, prefix)
        replicated = full_us + add3_us
        column = part_us + cols_us + res_us
        print(
            f"| {tokens} | {full_us:.0f} | {add3_us:.0f} | {part_us:.0f} | {cols_us:.0f} "
            f"| {res_us:.0f} | {replicated:.0f} | {column:.0f} | {replicated - column:.0f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
