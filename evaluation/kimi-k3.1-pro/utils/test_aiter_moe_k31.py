#!/usr/bin/env python3
"""Check AITER's MXFP4 SiTU fused MoE against a torch reference at Kimi-K3.1 shapes.

Random MXFP4 expert weights (packed e2m1 + ue8m0 block scales, the checkpoint
layout) go through the same preprocessing SGLang's Mxfp4MoEMethod applies on
ROCm and into aiter.fused_moe; the reference dequantizes the same weights to
fp32 and runs the routed-expert MLP in torch.

    HIP_VISIBLE_DEVICES=0 python3 utils/test_aiter_moe_k31.py          # TP8 shard
    HIP_VISIBLE_DEVICES=0 python3 utils/test_aiter_moe_k31.py \
        --layouts gguu-a8w4-gfx942                                     # gfx942 A8W4
    AITER_SITUV2_A8W4=1 HIP_VISIBLE_DEVICES=0 python3 utils/test_aiter_moe_k31.py \
        --layouts gugu-interleave                                      # gfx950 A8W4

gfx942 runs gguu-separated (A16W4) and, with AITER's MI325X kernels,
gguu-a8w4-gfx942. An A8W4 row is checked against the reference on x rounded to
MXFP8, and also reports its cosine to the unrounded reference.
"""

import argparse
import os
import sys

import torch

# Kimi-K3.1-Pro routed experts (config.json): latent MoE, SiTU activation.
NUM_EXPERTS = 896
TOP_K = 16
LATENT_SIZE = 3584  # routed_expert_hidden_size
MOE_INTERMEDIATE_SIZE = 3072
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0

# layout name -> (w13 gate/up lane interleave, aiter gate_mode, gfx942 A8W4 relayout)
LAYOUTS = {
    "gguu-separated": (False, "separated", False),
    "gugu-separated": (True, "separated", False),
    "gugu-interleave": (True, "interleave", False),
    "gguu-a8w4-gfx942": (False, "separated", True),
}
# The generic layouts run on any AITER; the gfx942 A8W4 one needs its kernels.
DEFAULT_LAYOUTS = ["gguu-separated", "gugu-separated", "gugu-interleave"]

E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[..., K/2] packed e2m1 + [..., K/32] ue8m0 -> [..., K] fp32, low nibble first."""
    table = torch.tensor(
        E2M1_VALUES + [-v for v in E2M1_VALUES],
        dtype=torch.float32,
        device=packed.device,
    )
    p = packed.long()
    values = torch.stack((table[p & 0xF], table[p >> 4]), dim=-1)
    values = values.view(*packed.shape[:-1], -1, 32)
    block_scale = torch.exp2(scale.float() - 127.0).unsqueeze(-1)
    return (values * block_scale).view(*packed.shape[:-1], -1)


def mxfp8_round_gfx942(x: torch.Tensor) -> torch.Tensor:
    """x rounded to MXFP8 as gfx942 quantizes it: E4M3FNUZ, one 2^e scale per 32 values."""
    from aiter.utility.fp4_utils import gfx942_mxfp8_block_exponent

    blocks = x.float().view(x.shape[0], -1, 32)
    exponent = gfx942_mxfp8_block_exponent(blocks.abs().amax(-1, keepdim=True))
    scale = torch.exp2(exponent.float())
    rounded = (blocks / scale).to(torch.float8_e4m3fnuz).float() * scale
    return rounded.view_as(x).to(x.dtype)


def fp8_round_gfx942(values: torch.Tensor, group: int) -> torch.Tensor:
    """fp32 values rounded to E4M3FNUZ with one fp32 scale, amax / 240, per `group` columns."""
    blocks = values.float().view(values.shape[0], -1, group)
    scale = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 240.0
    rounded = (blocks / scale).to(torch.float8_e4m3fnuz).float() * scale
    return rounded.view(values.shape)


def situ_and_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    gate = SITU_BETA * torch.tanh(gate / SITU_BETA) * torch.sigmoid(gate)
    up = SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA)
    return gate * up


def reference_moe(
    x, w13, w13_scale, w2, w2_scale, topk_ids, topk_weights, *, act_fp8_group=0
):
    """Routed experts in fp32; the stage-1 result is rounded to bf16 like the kernels do,
    and then to FP8 with one scale per `act_fp8_group` columns when that is set."""
    inter = w13.shape[1] // 2
    out = torch.zeros(x.shape[0], w2.shape[1], dtype=torch.float32, device=x.device)
    xf = x.float()
    for expert in torch.unique(topk_ids).tolist():
        token_idx, slot_idx = (topk_ids == expert).nonzero(as_tuple=True)
        w13_e = dequant_mxfp4(w13[expert], w13_scale[expert])
        w2_e = dequant_mxfp4(w2[expert], w2_scale[expert])
        gate_up = xf[token_idx] @ w13_e.T
        act = situ_and_mul(gate_up[:, :inter], gate_up[:, inter:])
        act = act.to(torch.bfloat16).float()
        if act_fp8_group:
            act = fp8_round_gfx942(act, group=act_fp8_group)
        routed = (act @ w2_e.T) * topk_weights[token_idx, slot_idx].float()[:, None]
        out.index_add_(0, token_idx, routed)
    return out


def random_mxfp4(shape, scale_lo: int, scale_hi: int, device):
    """Packed [E, N, K/2] uint8 and [E, N, K/32] ue8m0 block scales."""
    num_experts, n, k = shape
    packed = torch.randint(
        0, 256, (num_experts, n, k // 2), dtype=torch.uint8, device=device
    )
    scale = torch.randint(
        scale_lo,
        scale_hi + 1,
        (num_experts, n, k // 32),
        dtype=torch.uint8,
        device=device,
    )
    return packed, scale


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def aiter_moe(x, w13, w13_scale, w2, w2_scale, topk_ids, topk_weights, layout: str):
    """Mirrors Mxfp4MoEMethod.process_weights_after_loading + _apply_aiter."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    gate_up_lanes, gate_mode, a8w4_gfx942 = LAYOUTS[layout]
    num_experts = w13.shape[0]
    w13_s = shuffle_weight_a16w4(w13, 16, gate_up_lanes)
    w13_scale_s = shuffle_scale_a16w4(
        w13_scale.view(-1, w13_scale.shape[-1]), num_experts, gate_up_lanes
    )
    w2_s = shuffle_weight_a16w4(w2, 16, False)
    w2_scale_s = shuffle_scale_a16w4(
        w2_scale.view(-1, w2_scale.shape[-1]), num_experts, False
    )
    if a8w4_gfx942:
        from aiter.ops.shuffle import (
            shuffle_scale_a8w4_gfx942,
            shuffle_weight_a8w4_gfx942,
        )

        w13_s = shuffle_weight_a8w4_gfx942(w13_s)
        w13_scale_s = shuffle_scale_a8w4_gfx942(w13_scale_s)
    # SGLang assigns the shuffled data back into the Parameter, which drops every
    # tag; it then sets is_shuffled and the A8W4 layout tag by hand. Do the same.
    w13_v = w13_s.contiguous().clone().view(torch.float4_e2m1fn_x2)
    w2_v = w2_s.contiguous().clone().view(torch.float4_e2m1fn_x2)
    w13_scale_v = w13_scale_s.contiguous().clone()
    w13_v.is_shuffled = True
    w2_v.is_shuffled = True
    if a8w4_gfx942:
        w13_v.a8w4_gfx942_layout = True
        w13_scale_v.a8w4_gfx942_layout = True
    # AITER reads this flag on every call; only the gfx942 A8W4 layout needs it set.
    previous = os.environ.get("AITER_SITUV2_A8W4")
    if a8w4_gfx942:
        os.environ["AITER_SITUV2_A8W4"] = "1"
    try:
        return fused_moe(
            hidden_states=x,
            w1=w13_v,
            w2=w2_v,
            topk_weight=topk_weights,
            topk_ids=topk_ids,
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Situv2,
            w1_scale=w13_scale_v,
            w2_scale=w2_scale_s,
            doweight_stage1=False,
            hidden_pad=0,
            intermediate_pad=0,
            gate_mode=gate_mode,
            beta=SITU_BETA,
            linear_beta=SITU_LINEAR_BETA,
        )
    finally:
        if a8w4_gfx942:
            if previous is None:
                del os.environ["AITER_SITUV2_A8W4"]
            else:
                os.environ["AITER_SITUV2_A8W4"] = previous


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--tp-size",
        type=int,
        default=8,
        help="a TP rank holds 3072 / tp-size of each expert's intermediate channels",
    )
    parser.add_argument("--tokens", type=int, nargs="*", default=[1, 4, 16, 128, 1024])
    parser.add_argument(
        "--layouts", nargs="*", default=DEFAULT_LAYOUTS, choices=list(LAYOUTS)
    )
    parser.add_argument("--num-experts", type=int, default=NUM_EXPERTS)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    inter = MOE_INTERMEDIATE_SIZE // args.tp_size
    arch = torch.cuda.get_device_properties(0).gcnArchName
    act_mode = (
        "a8w4"
        if os.environ.get("AITER_SITUV2_A8W4", "0") == "1"
        else "a4w4"
        if os.environ.get("AITER_SITUV2_A4W4", "0") == "1"
        else "a16w4"
    )
    print(
        f"arch={arch} aiter_env_mode={act_mode} experts={args.num_experts} top_k={TOP_K} "
        f"latent={LATENT_SIZE} inter_per_rank={inter} (tp={args.tp_size})"
    )

    # ue8m0 120..122 = block scales 2^-7..2^-5, so gate/up land in SiTU's curved range.
    w13, w13_scale = random_mxfp4(
        (args.num_experts, 2 * inter, LATENT_SIZE), 120, 122, device
    )
    w2, w2_scale = random_mxfp4(
        (args.num_experts, LATENT_SIZE, inter), 119, 121, device
    )

    failed = False
    rows = []
    for num_tokens in args.tokens:
        x = (torch.randn(num_tokens, LATENT_SIZE, device=device) * 0.05).to(
            torch.bfloat16
        )
        scores = torch.rand(num_tokens, args.num_experts, device=device)
        topk_weights, topk_ids = torch.topk(scores, TOP_K, dim=-1)
        topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).float()
        topk_ids = topk_ids.to(torch.int32)
        weights = (w13, w13_scale, w2, w2_scale, topk_ids, topk_weights)
        ref_bf16 = reference_moe(x, *weights)
        for layout in args.layouts:
            a8w4_gfx942 = LAYOUTS[layout][2]
            try:
                # An A8W4 kernel computes on x rounded to MXFP8, so compare it there.
                ref = (
                    reference_moe(mxfp8_round_gfx942(x), *weights)
                    if a8w4_gfx942
                    else ref_bf16
                )
                out = aiter_moe(x, *weights, layout).float()
                # A failed kernel launch is only printed; it raises at the next sync.
                cosine = cosine_similarity(out, ref)
                rel = ((out - ref).norm() / ref.norm()).item()
                detail = f"cosine={cosine:.6f} rel_l2={rel:.4e}"
                if a8w4_gfx942:
                    detail += (
                        f" cosine_vs_bf16_x={cosine_similarity(out, ref_bf16):.6f}"
                    )
            except Exception as exc:  # report every layout, not just the first failure
                first_line = str(exc).splitlines()[0] if str(exc) else ""
                rows.append(
                    (num_tokens, layout, "ERROR", f"{type(exc).__name__}: {first_line}")
                )
                continue
            ok = cosine >= args.min_cosine
            rows.append((num_tokens, layout, "PASS" if ok else "MISMATCH", detail))

    print("\n| tokens | layout | result | detail |")
    print("|---:|:---|:---|:---|")
    for num_tokens, layout, result, detail in rows:
        print(f"| {num_tokens} | {layout} | {result} | {detail[:160]} |")
    # A layout passes only if it matches the reference at every token count.
    good = [
        layout
        for layout in args.layouts
        if all(r[2] == "PASS" for r in rows if r[1] == layout)
    ]
    print(f"\nlayouts matching the reference at every token count: {good or 'none'}")
    failed = not good
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
