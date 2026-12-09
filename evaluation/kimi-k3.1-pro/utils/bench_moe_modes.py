#!/usr/bin/env python3
"""Time the routed-expert kernels of Kimi-K3.1-Pro in each MoE mode on one GPU.

Calls ``aiter.fused_moe`` the way SGLang does for one TP rank, with random MXFP4
experts at the model's shapes. No checkpoint is needed.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_moe_modes.py --tp-size 8

Modes:
  a16w4      AITER, BF16 activations
  a8w4       AITER's own W4A8 kernels, MXFP8 input; its tuned CSV picks them per call size
  pyhip      AITER's pyhip backend for W4A8 (AITER_USE_PYHIP_A8W4_MOE=1), FP8 input;
             pyhip's tuned table picks the config per call size, and AITER logs it

Columns:
  us         GPU time per call, from AITER's ``run_perftest``
  wall us    wall time per call, Python dispatch included
  1-cos      1 - cosine similarity to a torch reference: BF16 input for a16w4,
             input rounded to MXFP8 for the two W4A8 modes
  vs bf16 x  W4A8 modes: 1 - cosine similarity to the BF16-input reference, which
             is what quantizing the activations costs

Small calls rotate through enough routings to read every expert, so the weights
are not warm in the GPU cache, as in serving where every layer has its own.

The reference comes from AITER's op test for these kernels,
``op_tests/test_flydsl_moe_a8w4_gfx942.py``, so this needs AITER installed
editable from a checkout.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import aiter
import torch

sys.path.insert(0, str(Path(aiter.__file__).resolve().parent.parent / "op_tests"))

import test_flydsl_moe_a8w4_gfx942 as op_test  # noqa: E402
from aiter import ActivationType, QuantType, dtypes  # noqa: E402
from aiter.fused_moe import fused_moe, fused_topk  # noqa: E402
from aiter.ops.flydsl.moe_common import GateMode  # noqa: E402
from aiter.ops.shuffle import (  # noqa: E402
    shuffle_moe_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_weight_a16w4,
)
from aiter.test_common import run_perftest  # noqa: E402

HIDDEN_SIZE = 3584  # routed_expert_hidden_size
INTERMEDIATE_SIZE = 3072  # moe_intermediate_size, split across the TP ranks
NUM_EXPERTS = op_test.EXPERT
TOP_K = op_test.TOPK
MODES = ("a16w4", "a8w4", "pyhip")
# The torch reference a mode is checked against: the two W4A8 modes share one.
REFERENCE = {"a16w4": "a16w4", "a8w4": "a8w4", "pyhip": "a8w4"}
WALL_ITERS = 50
# Routings to rotate through, as a multiple of what reads every expert once.
EXPERT_COVERAGE = 4
MAX_ROUTINGS = 256


def layout_a8w4(a16w4: tuple, pyhip: bool) -> tuple:
    """The W4A8 layout of AITER's own kernels or of its pyhip backend."""
    # AITER reads the switch when it lays the weights out, not per call.
    os.environ["AITER_USE_PYHIP_A8W4_MOE"] = "1" if pyhip else "0"
    return shuffle_moe_a8w4_gfx942(*a16w4)


def make_experts(inter_dim: int, modes: tuple) -> dict:
    """Random MXFP4 experts: packed for the reference, and in each mode's layout."""
    torch.manual_seed(0)
    w1 = torch.randn((NUM_EXPERTS, inter_dim * 2, HIDDEN_SIZE), dtype=dtypes.bf16)
    w2 = torch.randn((NUM_EXPERTS, HIDDEN_SIZE, inter_dim), dtype=dtypes.bf16)
    quantize = aiter.get_torch_quant(QuantType.per_1x32)
    w1_packed, w1_scale = quantize(w1, quant_dtype=dtypes.fp4x2)
    w2_packed, w2_scale = quantize(w2, quant_dtype=dtypes.fp4x2)
    del w1, w2
    w1_packed = w1_packed.view(NUM_EXPERTS, inter_dim * 2, HIDDEN_SIZE // 2)
    w2_packed = w2_packed.view(NUM_EXPERTS, HIDDEN_SIZE, inter_dim // 2)

    # The layouts SGLang prepares at load, as (w1, w2, w1_scale, w2_scale): the a16w4
    # shuffle, which AITER lays out once more for W4A8.
    a16w4 = (
        shuffle_weight_a16w4(w1_packed, 16, False),
        shuffle_weight_a16w4(w2_packed, 16, False),
        shuffle_scale_a16w4(w1_scale, NUM_EXPERTS, False),
        shuffle_scale_a16w4(w2_scale, NUM_EXPERTS, False),
    )
    layouts = {"a16w4": a16w4}
    for mode in ("a8w4", "pyhip"):
        if mode in modes:
            layouts[mode] = layout_a8w4(a16w4, pyhip=mode == "pyhip")
    return {
        "inter_dim": inter_dim,
        "reference": (
            w1_packed,
            w2_packed,
            w1_scale.view(NUM_EXPERTS, inter_dim * 2, HIDDEN_SIZE // 32),
            w2_scale.view(NUM_EXPERTS, HIDDEN_SIZE, inter_dim // 32),
        ),
        "layouts": layouts,
    }


def make_routings(num_tokens: int) -> list:
    """Inputs with independent routings: (x, topk_weights, topk_ids)."""
    experts_per_call = min(NUM_EXPERTS, num_tokens * TOP_K)
    count = 1
    if experts_per_call < NUM_EXPERTS:
        count = math.ceil(EXPERT_COVERAGE * NUM_EXPERTS / experts_per_call)
        count = min(count, MAX_ROUTINGS)
    routings = []
    for _ in range(count):
        x = torch.randn((num_tokens, HIDDEN_SIZE), dtype=dtypes.bf16)
        score = torch.randn((num_tokens, NUM_EXPERTS), dtype=dtypes.bf16)
        topk_weights, topk_ids = fused_topk(x, score, TOP_K, True)
        routings.append((x, topk_weights, topk_ids))
    return routings


def select_kernels(mode: str) -> None:
    """Point the fused_moe calls that follow at the kernels of ``mode``."""
    # fused_moe reads the switch on every call; the W4A8 backend follows the layout.
    os.environ["AITER_SITUV2_A8W4"] = "0" if mode == "a16w4" else "1"


def run_moe(experts: dict, mode: str, routing: tuple) -> torch.Tensor:
    x, topk_weights, topk_ids = routing
    w1, w2, w1_scale, w2_scale = experts["layouts"][mode]
    return fused_moe(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Situv2,
        doweight_stage1=False,
        gate_mode=GateMode.SEPARATED.value,
        beta=op_test.BETA,
        linear_beta=op_test.LINEAR_BETA,
        dtype=dtypes.bf16,
    )


def bench(experts: dict, modes: tuple, num_tokens: int) -> dict:
    torch.manual_seed(1000 + num_tokens)
    routings = make_routings(num_tokens)
    x, topk_weights, topk_ids = routings[0]
    reference_tail = (topk_weights, topk_ids, experts["inter_dim"])
    reference = {
        "a16w4": op_test.run_torch(x, *experts["reference"], *reference_tail).float(),
        "a8w4": op_test.run_torch(
            op_test.mxfp8_round(x), *experts["reference"], *reference_tail
        ).float(),
    }

    row = {"tokens": num_tokens, "routings": len(routings)}
    for mode in modes:
        select_kernels(mode)
        calls = 0

        def call():
            nonlocal calls
            calls += 1
            return run_moe(experts, mode, routings[calls % len(routings)])

        _, device_us = run_perftest(call)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(WALL_ITERS):
            call()
        torch.cuda.synchronize()
        wall_us = (time.perf_counter() - start) / WALL_ITERS * 1e6

        out = run_moe(experts, mode, routings[0]).float()
        if out.isnan().any().item():
            raise RuntimeError(f"{mode}: NaN in the output at {num_tokens} tokens")
        row[f"{mode} us"] = device_us
        row[f"{mode} wall us"] = wall_us
        row[f"{mode} 1-cos"] = op_test.cos_diff(reference[REFERENCE[mode]], out)
        if mode != "a16w4":
            row[f"{mode} vs bf16 x"] = op_test.cos_diff(reference["a16w4"], out)
    return row


def print_table(rows: list, modes: tuple) -> None:
    """One markdown row per token count, the columns grouped by measure."""
    columns = [("tokens", "{}"), ("routings", "{}")]
    for measure, fmt in (("us", "{:.1f}"), ("wall us", "{:.1f}"), ("1-cos", "{:.2e}")):
        columns += [(f"{mode} {measure}", fmt) for mode in modes]
    columns += [(f"{mode} vs bf16 x", "{:.2e}") for mode in modes if mode != "a16w4"]
    print("| " + " | ".join(name for name, _ in columns) + " |")
    print("|" + "---:|" * len(columns))
    for row in rows:
        print("| " + " | ".join(fmt.format(row[name]) for name, fmt in columns) + " |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tp-size",
        type=int,
        default=8,
        help="a TP rank holds 3072 / tp-size of each expert's intermediate channels",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 4, 16, 128, 512, 1024, 4096, 16384],
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = parser.parse_args()
    modes = tuple(args.modes)

    experts = make_experts(INTERMEDIATE_SIZE // args.tp_size, modes)
    rows = [bench(experts, modes, num_tokens) for num_tokens in args.tokens]
    print(
        f"\nTP{args.tp_size} shard: hidden {HIDDEN_SIZE}, "
        f"intermediate {experts['inter_dim']}, {NUM_EXPERTS} experts, top {TOP_K}"
    )
    print_table(rows, modes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
