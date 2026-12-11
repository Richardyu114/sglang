#!/usr/bin/env python3
"""One TP rank's kernels of a latent MoE layer on a prefill chunk: on every row, as the
column split runs them, against the 1/TP of the rows that the row-sharded tail keeps
on the rank (KimiK3MoEHipMixin._row_sharded_tail and its FFN read, attn_bank_hip).
Without the collectives.

    SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=0 python3 utils/bench_rowshard_tail.py [--tokens 16384]

FFN read: attention output + residual, the aggregation over the banked snapshots and
the RMSNorm, one kernel (attn_res_hip); a layer has 1 to 8 snapshots. Tail: the
latent's RMSNorm, the up projection and the add of the shared sum and the residual.
GPU microseconds, the median of five timings (AITER's run_perftest).
"""

import argparse
import statistics

import torch
from aiter.test_common import run_perftest

HIDDEN = 7168
LATENT = 3584
# 93 layers in blocks of attn_res_block_size 12
SNAPSHOTS = 8
EPS = 1e-6


def median_us(func, *args, **kwargs) -> float:
    return statistics.median(run_perftest(func, *args, **kwargs)[1] for _ in range(5))


def bf16(*shape) -> torch.Tensor:
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


def read_us(rows: int, snapshots: int) -> float:
    from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

    attn_out, residual = bf16(rows, HIDDEN), bf16(rows, HIDDEN)
    bank = bf16(rows, SNAPSHOTS, HIDDEN)
    score_weight = torch.randn(HIDDEN, dtype=torch.float32, device="cuda")
    norm_weight = torch.ones(HIDDEN, dtype=torch.bfloat16, device="cuda")
    return median_us(
        attn_res_hip,
        attn_out,
        bank,
        score_weight,
        norm_weight,
        torch.empty_like(attn_out),
        snapshots,
        EPS,
        EPS,
        addend=residual,
        prefix_out=torch.empty_like(attn_out),
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--snapshots", type=int, nargs="+", default=[1, 4, 8])
    args = parser.parse_args()

    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models.kimi_k3 import _add3

    torch.manual_seed(0)
    tp = args.tp_size
    weight = bf16(HIDDEN, LATENT) * 0.02
    cols = slice(0, HIDDEN // tp)
    norm = RMSNorm(LATENT, eps=EPS).to(device="cuda", dtype=torch.bfloat16)

    print(f"FFN read, TP{tp}: every row against this rank's 1/{tp} of the rows")
    print("| tokens | snapshots | every row | this rank's rows | saved |")
    print("|---:|---:|---:|---:|---:|")
    for tokens in args.tokens:
        for snapshots in args.snapshots:
            every, shard = read_us(tokens, snapshots), read_us(tokens // tp, snapshots)
            print(
                f"| {tokens} | {snapshots} | {every:.0f} | {shard:.0f} | {every - shard:.0f} |",
                flush=True,
            )

    print(f"\nTail, TP{tp}: column split on every row against the row-sharded tail")
    print(
        "| tokens | norm | column GEMM | add into columns | + residual | column split "
        "| norm, shard | full GEMM, shard | add3, shard | row-sharded | saved |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tokens in args.tokens:
        rows = tokens // tp
        latent, shared = bf16(tokens, LATENT), bf16(tokens, HIDDEN)
        prefix = bf16(tokens, HIDDEN)
        part = torch.nn.functional.linear(latent, weight[cols])
        # not views of the tensors above: run_perftest rotates copies of its arguments
        latent_r, shared_r = bf16(rows, LATENT), bf16(rows, HIDDEN)
        prefix_r = bf16(rows, HIDDEN)
        up_r = torch.nn.functional.linear(latent_r, weight)

        def add_columns():
            shared[:, cols] += part

        column = [
            median_us(norm, latent),
            median_us(torch.nn.functional.linear, latent, weight[cols]),
            median_us(add_columns),
            median_us(torch.add, shared, prefix),
        ]
        shard = [
            median_us(norm, latent_r),
            median_us(torch.nn.functional.linear, latent_r, weight),
            median_us(_add3, up_r, shared_r, prefix_r),
        ]
        cells = [f"{us:.0f}" for us in (*column, sum(column), *shard, sum(shard))]
        print(
            f"| {tokens} | {' | '.join(cells)} | {sum(column) - sum(shard):.0f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
