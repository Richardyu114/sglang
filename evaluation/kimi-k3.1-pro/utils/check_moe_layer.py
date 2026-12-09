#!/usr/bin/env python3
"""Run SGLang's routed-expert layer at a Kimi-K3.1 shard shape against a torch reference.

test_aiter_moe_k31.py copies SGLang's weight preparation into the script. This one
builds the FusedMoE layer itself, so it prepares and runs the experts the way a
server rank does, with the kernels the environment selects:

    cd /workspace/sglang/evaluation/kimi-k3.1-pro
    export HIP_VISIBLE_DEVICES=0
    AITER_SITUV2_A8W4=1 AITER_USE_PYHIP_A8W4_MOE=1 python3 utils/check_moe_layer.py  # W4A8, pyhip backend
    AITER_SITUV2_A8W4=1 python3 utils/check_moe_layer.py                             # W4A8, AITER's own
    python3 utils/check_moe_layer.py                                                 # W4A16

A W4A8 row is checked against the reference that quantizes activations as the AITER
kernels that ran do. Its own: x rounded to MXFP8 (one scale per 32 values). Its pyhip
backend: x in FP8 with one scale per token row, the input of the down GEMM in FP8 with
one scale per row and 128 columns. The cosine to the reference on the BF16 x is printed
as well. AITER logs the kernels it picks for each call size above the table.
"""

import argparse
import os
import sys
import time

# What launch_tp8_server.sh sets for every AITER mode; SGLang reads both at import.
os.environ.setdefault("SGLANG_USE_AITER", "1")
os.environ.setdefault("SGLANG_AITER_K3_OPT", "1")

import torch  # noqa: E402
from test_aiter_moe_k31 import (  # noqa: E402
    LATENT_SIZE,
    MOE_INTERMEDIATE_SIZE,
    NUM_EXPERTS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TOP_K,
    cosine_similarity,
    fp8_round_gfx942,
    mxfp8_round_gfx942,
    random_mxfp4,
    reference_moe,
)


def build_experts(checkpoint: dict, intermediate_size: int):
    """The K3 routed-expert layer (models/kimi_k3.py) after SGLang's post-load step."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.srt.model_loader.loader import DefaultModelLoader

    model = torch.nn.Module()
    model.experts = FusedMoE(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        hidden_size=LATENT_SIZE,
        intermediate_size=intermediate_size,
        layer_id=0,
        quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
        activation="situ",
        gemm1_alpha=SITU_BETA,
        gemm1_clamp_limit=SITU_LINEAR_BETA,
        gate_up_interleaved=False,
        prefix="model.layers.0.mlp.experts",
    )
    for name, value in checkpoint.items():
        param = getattr(model.experts, name)
        if param.shape != value.shape:
            raise RuntimeError(f"{name}: SGLang allocated {tuple(param.shape)}")
        param.data.copy_(value)
    start = time.perf_counter()
    DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
    torch.cuda.synchronize()
    return model.experts, time.perf_counter() - start


def a8w4_kernels(experts) -> str:
    """Which AITER kernels run the W4A8 experts: the layout it chose at load tells."""
    return "aiter" if experts.w13_weight_scale.a8w4_gfx942_layout else "pyhip"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument(
        "--tokens", type=int, nargs="*", default=[1, 8, 512, 1024, 4096, 16384]
    )
    parser.add_argument("--min-cosine", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from sglang.srt.layers import zero_copy_context
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.runtime_context import get_context, get_flags, get_parallel
    from sglang.test.layer_ut_utils import init_single_process_dist

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    inter = MOE_INTERMEDIATE_SIZE // args.tp_size
    a8w4 = os.environ.get("AITER_SITUV2_A8W4", "0") == "1"
    # Same value ranges as test_aiter_moe_k31.py: gate/up land in SiTU's curved range.
    w13, w13_scale = random_mxfp4(
        (NUM_EXPERTS, 2 * inter, LATENT_SIZE), 120, 122, device
    )
    w2, w2_scale = random_mxfp4((NUM_EXPERTS, LATENT_SIZE, inter), 119, 121, device)
    checkpoint = dict(
        w13_weight=w13,
        w13_weight_scale=w13_scale,
        w2_weight=w2,
        w2_weight_scale=w2_scale,
    )

    init_single_process_dist()
    rows = []
    # One process cannot be a rank of a TP8 group, so the layer is built at TP1 with
    # the shard's width as its whole intermediate size: the same weights and kernels.
    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(runner_backend=MoeRunnerBackend.AITER),
        get_parallel().override(
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=1,
            moe_tp_rank=0,
            tp_size=1,
            tp_rank=0,
        ),
        torch.device("cuda"),
        torch.inference_mode(),
    ):
        experts, seconds = build_experts(checkpoint, intermediate_size=inter)
        kernels = f"a8w4, {a8w4_kernels(experts)} kernels" if a8w4 else "a16w4"
        print(
            f"arch={torch.cuda.get_device_properties(0).gcnArchName} "
            f"experts={kernels} inter_per_rank={inter} "
            f"(tp={args.tp_size}), post-load step {seconds:.2f} s"
        )
        for num_tokens in args.tokens:
            x = (torch.randn(num_tokens, LATENT_SIZE, device=device) * 0.05).to(
                torch.bfloat16
            )
            scores = torch.rand(num_tokens, NUM_EXPERTS, device=device)
            topk_weights, topk_ids = torch.topk(scores, TOP_K, dim=-1)
            topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).float()
            topk_ids = topk_ids.to(torch.int32)
            weights = (w13, w13_scale, w2, w2_scale, topk_ids, topk_weights)
            ref_bf16 = reference_moe(x, *weights)
            # The model hands the layer the buffer its all-reduce reads (latent).
            latent = torch.full_like(x, float("nan"))
            with zero_copy_context.set_moe_output(latent):
                out = experts(
                    x,
                    StandardTopKOutput(
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        router_logits=scores,
                    ),
                )
            torch.cuda.synchronize()
            if not a8w4:
                ref = ref_bf16
            elif a8w4_kernels(experts) == "pyhip":
                ref = reference_moe(
                    fp8_round_gfx942(x, group=LATENT_SIZE), *weights, act_fp8_group=128
                )
            else:
                ref = reference_moe(mxfp8_round_gfx942(x), *weights)
            cosine = cosine_similarity(out.float(), ref)
            rows.append(
                (
                    num_tokens,
                    out.data_ptr() == latent.data_ptr(),
                    cosine,
                    cosine_similarity(out.float(), ref_bf16),
                )
            )

    print("\n| tokens | wrote the buffer | result | cosine | cosine vs BF16 x |")
    print("|---:|:---|:---|---:|---:|")
    for num_tokens, in_place, cosine, cosine_bf16 in rows:
        result = "PASS" if cosine >= args.min_cosine else "MISMATCH"
        print(
            f"| {num_tokens} | {'yes' if in_place else 'no'} | {result} "
            f"| {cosine:.6f} | {cosine_bf16:.6f} |"
        )
    return 0 if all(row[2] >= args.min_cosine for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
