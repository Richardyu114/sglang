#!/usr/bin/env python3
"""DSA sparse attention at Kimi-K3.1-Pro's TP8 shape (12 heads, 2048 positions per
token, 576-byte FP8 FNUZ KV rows) on gfx942: SGLang's Triton kernels against AITER's
Gluon sparse_mla_fwd with FP8 and with BF16 dots.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_sparse_mla.py

The KV pool has the server's 1227968 rows (707 MB, so AITER addresses it with 32-bit
offsets as in the server). A decode call reads another set of pool rows on every call,
as a decode step does: its rows are not in the GPU's L2. A prefill call reads the rows
of one 128K-token context, which the calls before it have read too. The last three
columns are 1 - cosine of the first set's output to an FP32 reference.
"""

import itertools

import torch
from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd
from aiter.test_common import run_perftest

from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
    triton_sparse_mla_decode_splitk,
)

HEADS = 12
D_V = 512
D_ROPE = 64
DIM = D_V + D_ROPE
TOPK = 2048
POOL = 1227968
CONTEXT = 1 << 17
FP8 = torch.float8_e4m3fnuz
SM_SCALE = DIM**-0.5
# (tokens, SGLang entry point): decode batches, then prefill calls
CASES = [(n, "decode") for n in (1, 2, 4, 8, 16, 32, 50)] + [
    (n, "prefill") for n in (8, 64, 152, 256, 304, 1024, 4096, 16384)
]


def make_pool() -> torch.Tensor:
    block = torch.randn((1 << 16, DIM), dtype=torch.float32, device="cuda")
    pool = block.clamp_(-200, 200).to(FP8).repeat((POOL >> 16) + 1, 1)
    return pool[:POOL].view(POOL, 1, DIM)


def make_sets(tokens: int, mode: str) -> list:
    sets = []
    for _ in range(max(4, min(128, 65536 // tokens))):
        q = torch.randn((tokens, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
        if mode == "decode":
            rows = torch.randperm(POOL, device="cuda")[: tokens * TOPK]
        else:
            rows = torch.rand((tokens, CONTEXT), device="cuda").topk(TOPK).indices
        sets.append((q, rows.to(torch.int32).view(tokens, TOPK)))
    return sets


def reference(kv: torch.Tensor, q: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    keys = kv.view(POOL, DIM)[rows.long()].float()
    probs = torch.softmax(torch.einsum("thd,tkd->thk", q.float(), keys) * SM_SCALE, -1)
    return torch.einsum("thk,tkd->thd", probs, keys[..., :D_V])


def one_minus_cos(out: torch.Tensor, ref: torch.Tensor) -> float:
    cos = torch.nn.functional.cosine_similarity(out.float(), ref, dim=-1)
    return float(1 - cos.min())


def main() -> None:
    torch.manual_seed(0)
    kv = make_pool()
    one = torch.ones(1, dtype=torch.float32, device="cuda")

    def sglang_decode(q, rows):
        return triton_sparse_mla_decode_splitk(
            q[..., :D_V], q[..., D_V:], kv, rows.unsqueeze(1), SM_SCALE, d_v=D_V
        )[0]

    def sglang_prefill(q, rows):
        return triton_sparse_mla_fwd(
            q[..., :D_V], q[..., D_V:], kv, rows.unsqueeze(1), SM_SCALE, d_v=D_V
        )[0]

    def gluon(dots, indptr):
        return lambda q, rows: sparse_mla_fwd(
            q,
            kv,
            indptr,
            rows.reshape(-1),
            SM_SCALE,
            kv_scale=one,
            kv_lora_rank=D_V,
            qk_rope_head_dim=D_ROPE,
            has_invalid=True,
            dot_precision=dots,
        )[0]

    print(
        "| tokens | call | SGLang Triton, us | Gluon FP8 dots, us | Gluon BF16 dots, us "
        "| SGLang 1-cos | Gluon FP8 1-cos | Gluon BF16 1-cos |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|")
    for tokens, mode in CASES:
        sets = make_sets(tokens, mode)
        ref = reference(kv, sets[0][0][:8], sets[0][1][:8])
        sglang = sglang_decode if mode == "decode" else sglang_prefill
        indptr = torch.arange(
            0, (tokens + 1) * TOPK, TOPK, dtype=torch.int32, device="cuda"
        )
        times, errors = [], []
        for fn in (sglang, gluon("fp8", indptr), gluon("bf16", indptr)):
            errors.append(one_minus_cos(fn(*sets[0])[:8], ref))
            cycle = itertools.cycle(sets)
            _, us = run_perftest(lambda: fn(*next(cycle)))
            times.append(us)
        print(
            f"| {tokens} | {mode} | "
            + " | ".join(f"{us:.1f}" for us in times)
            + " | "
            + " | ".join(f"{err:.1e}" for err in errors)
            + " |",
            flush=True,
        )
        del sets, ref


if __name__ == "__main__":
    main()
