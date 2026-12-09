#!/usr/bin/env python3
"""DSA indexer prefill logits at Kimi-K3.1-Pro's indexer shape (32 heads x 128, FP8 FNUZ
query and keys) on gfx942: AITER's FlyDSL flydsl_fp8_mqa_logits, which SGLang calls
there, against AITER's Triton fp8_mqa_logits, which it calls when FlyDSL cannot be
imported. The indexer is not split across TP ranks.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_mqa_logits.py [--variants]

A case is (rows, context): the last `rows` tokens of a `context`-token sequence score
every earlier position, as one logits launch of a prefill chunk does.
"""

import argparse

import torch
from aiter.ops.flydsl import flydsl_fp8_mqa_logits
from aiter.ops.flydsl.fp8_mqa_logits_kernels import KERNEL_VARIANTS
from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits
from aiter.test_common import run_perftest

HEADS = 32
HEAD_SIZE = 128
FP8 = torch.float8_e4m3fnuz
CASES = (
    (256, 4096),
    (2048, 16384),
    (4096, 32768),
    (2048, 65536),
    (2048, 131072),
    (8192, 131072),
)


def make_case(rows: int, context: int) -> tuple:
    q = torch.randn((rows, HEADS, HEAD_SIZE), dtype=torch.float32, device="cuda")
    kv = torch.randn((context, HEAD_SIZE), dtype=torch.float32, device="cuda")
    kv_scales = torch.rand((context,), dtype=torch.float32, device="cuda") * 0.1 + 0.01
    weights = torch.randn((rows, HEADS), dtype=torch.float32, device="cuda")
    starts = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    ends = torch.arange(
        context - rows + 1, context + 1, dtype=torch.int32, device="cuda"
    )
    return (
        q.clamp_(-200, 200).to(FP8),
        kv.clamp_(-200, 200).to(FP8),
        kv_scales,
        weights,
        starts,
        ends,
    )


def valid_mask(rows: int, context: int, ends: torch.Tensor) -> torch.Tensor:
    return torch.arange(context, device="cuda")[None, :] < ends[:, None].long()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants", action="store_true", help="time every FlyDSL variant"
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    print(
        f"{HEADS} heads x {HEAD_SIZE}, {FP8}; FlyDSL variants: {', '.join(KERNEL_VARIANTS)}"
    )
    print(
        "| rows | context | kernel | us | ns per row x key | max rel diff to Triton |"
    )
    print("|---:|---:|:---|---:|---:|---:|")
    for rows, context in CASES:
        case = make_case(rows, context)
        mask = valid_mask(rows, context, case[5])
        pairs = int(mask.sum())
        candidates = [("triton", lambda: fp8_mqa_logits(*case, clean_logits=False))]
        tags = (None,) + (KERNEL_VARIANTS if args.variants else ())
        for tag in tags:
            candidates.append(
                (
                    f"flydsl {tag or 'auto'}",
                    lambda tag=tag: flydsl_fp8_mqa_logits(
                        *case, clean_logits=False, variant=tag
                    ),
                )
            )
        base = None
        for name, fn in candidates:
            try:
                out, us = run_perftest(fn)
            except Exception as exc:
                print(
                    f"| {rows} | {context} | {name} | failed: {type(exc).__name__}: {exc} | | |"
                )
                continue
            out = torch.where(mask, out, 0.0)
            if base is None:
                base, diff = out, 0.0
            else:
                diff = float((out - base).abs().max() / base.abs().max())
            print(
                f"| {rows} | {context} | {name} | {us:.1f} | {us * 1e3 / pairs:.4f} | {diff:.1e} |",
                flush=True,
            )
            del out
        del base, case, mask


if __name__ == "__main__":
    main()
