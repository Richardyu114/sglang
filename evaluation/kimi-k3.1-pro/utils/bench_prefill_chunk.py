#!/usr/bin/env python3
"""What one prefill chunk costs on one Kimi-K3.1-Pro TP8 rank outside the routed experts,
the indexer and the sparse attention: the BF16 GEMMs and the KDA delta rule.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_prefill_chunk.py [--tokens 16384]

GEMMs are torch.nn.functional.linear / torch.bmm, which is what SGLang runs for them at
these sizes on gfx942 (hipBLASLt). The delta rule is SGLang's Triton chunk_kda at 12
heads, called with the arguments of KDABackend.forward_extend for one request without a
cached prefix. GPU microseconds per call (AITER's run_perftest), median of --repeat.
"""

import argparse
import statistics

import torch
from aiter.test_common import run_perftest

HIDDEN = 7168
HEADS = 12
HEAD_DIM = 128

# (name, N, K, layers)
GEMMS = (
    ("KDA q, k, v, g projection", 6144, 7168, 69),
    ("KDA f_a and b", 144, 7168, 69),
    ("KDA f_b", 1536, 128, 69),
    ("attention output projection", 7168, 1536, 93),
    ("MoE front", 6016, 7168, 92),
    ("shared experts down", 7168, 768, 92),
    ("latent up projection, replicated", 7168, 3584, 92),
    ("latent up projection, this rank's columns", 896, 3584, 92),
    ("DSA q, kv, rope projection", 2112, 7168, 24),
    ("DSA q up", 2304, 1536, 24),
    ("indexer key", 128, 7168, 24),
    ("indexer query", 4096, 1536, 24),
    ("indexer head weights", 32, 7168, 24),
    ("DSA output gate", 1536, 7168, 24),
)
# (name, [heads, T, a] x [heads, a, b], layers)
BMMS = (
    ("DSA q absorb", 128, 512, 24),
    ("DSA v absorb", 512, 128, 24),
)


def median_us(fn, *args, repeat: int, **kwargs) -> float:
    return statistics.median(
        run_perftest(fn, *args, **kwargs)[1] for _ in range(repeat)
    )


def bench_gemms(tokens: int, repeat: int) -> None:
    print(f"\nBF16 GEMMs, {tokens} tokens")
    print("| GEMM | weight [N, K] | layers | us per call | ms per chunk, all layers |")
    print("|:---|:---|---:|---:|---:|")
    for name, n, k, layers in GEMMS:
        x = torch.randn((tokens, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
        us = median_us(torch.nn.functional.linear, x, w, repeat=repeat)
        print(
            f"| {name} | `[{n}, {k}]` | {layers} | {us:.0f} | {us * layers / 1000:.1f} |",
            flush=True,
        )
        del x, w
    for name, a, b, layers in BMMS:
        x = torch.randn((HEADS, tokens, a), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((HEADS, a, b), dtype=torch.bfloat16, device="cuda") * 0.02
        us = median_us(torch.bmm, x, w, repeat=repeat)
        print(
            f"| {name} | `[{HEADS}, {a}, {b}]` | {layers} | {us:.0f} "
            f"| {us * layers / 1000:.1f} |",
            flush=True,
        )
        del x, w


def bench_kda(tokens: int, repeat: int) -> None:
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    shape = (1, tokens, HEADS, HEAD_DIM)
    q, k, v, g = (
        torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in range(4)
    )
    beta = torch.randn((1, tokens, HEADS), dtype=torch.bfloat16, device="cuda")
    states = torch.zeros(
        (4, HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device="cuda"
    )
    a_log = torch.zeros((1, 1, HEADS, 1), dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros((HEADS * HEAD_DIM,), dtype=torch.float32, device="cuda")
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=states,
        initial_state_indices=torch.zeros((1,), dtype=torch.int32, device="cuda"),
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=torch.tensor([0, tokens], dtype=torch.int32, device="cuda"),
        A_log=a_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        beta_is_raw=True,
    )
    out = chunk_kda(**kwargs)
    assert out.shape == shape and torch.isfinite(out.float()).all()
    us = median_us(chunk_kda, repeat=repeat, **kwargs)
    print(f"\nKDA delta rule (chunk_kda), {HEADS} heads, {tokens} tokens")
    print("| us per call | ms per chunk, 69 layers |")
    print("|---:|---:|")
    print(f"| {us:.0f} | {us * 69 / 1000:.1f} |", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[16384])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--skip-kda", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    for tokens in args.tokens:
        bench_gemms(tokens, args.repeat)
        if not args.skip_kda:
            bench_kda(tokens, args.repeat)


if __name__ == "__main__":
    main()
