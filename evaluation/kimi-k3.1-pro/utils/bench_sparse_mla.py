#!/usr/bin/env python3
"""DSA sparse attention at Kimi-K3.1-Pro's TP8 shape (12 heads, 2048 positions per
token, 576-byte FP8 FNUZ KV rows) on gfx942: what launch_tp8_server.sh runs (decode:
SGLang's Triton split-K kernel; prefill: AITER's FlyDSL kernel) against the Triton
kernels that prefill runs with SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL=0 and
AITER's Gluon sparse_mla_fwd with FP8 and with BF16 dots.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_sparse_mla.py

The SGLang column calls the kernel that server picks for that phase; the call does
not go through the attention backend, so the switch does not change it.

The KV pool has the server's 1227968 rows (707 MB, so AITER's Gluon kernel addresses it
with 32-bit offsets as in the server). A decode call reads another set of pool rows on
every call, as a decode step does: its rows are not in the GPU's L2. A prefill call
reads the rows of one 128K-token context, which the calls before it have read too. Its
top-k is uniform over that context, so neighbouring rows share about 32 keys where a
real request shares over a thousand: a prefill call of a server is faster than the one
timed here (FlyDSL at 16384 rows: 4.3 ms here, 2.9 ms in a server trace). The last four
columns are 1 - cosine to an FP32 reference, over the first rows of the first set.
"""

import itertools

import torch
from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd
from aiter.test_common import run_perftest

from sglang.kernels.ops.attention.dsa import sparse_mla_prefill_gfx942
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
    if not sparse_mla_prefill_gfx942.preload(HEADS, "cuda"):
        raise SystemExit("AITER has no FlyDSL sparse MLA kernel for gfx942")
    torch.manual_seed(0)
    kv = make_pool()
    one = torch.ones(1, dtype=torch.float32, device="cuda")

    def sglang_decode(q, rows):
        return triton_sparse_mla_decode_splitk(
            q[..., :D_V], q[..., D_V:], kv, rows.unsqueeze(1), SM_SCALE, d_v=D_V
        )[0]

    def sglang_prefill(q, rows):
        # the backend's pick for a prefill batch: AITER's FlyDSL kernel
        return sparse_mla_prefill_gfx942.sparse_mla_prefill_gfx942(
            q[..., :D_V], q[..., D_V:], kv, rows.unsqueeze(1), SM_SCALE
        )[0]

    def triton_prefill(q, rows):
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
        "| tokens | call | SGLang, us | Triton, us | Gluon FP8 dots, us "
        "| Gluon BF16 dots, us | SGLang 1-cos | Triton 1-cos | Gluon FP8 1-cos "
        "| Gluon BF16 1-cos |"
    )
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tokens, mode in CASES:
        sets = make_sets(tokens, mode)
        ref = reference(kv, sets[0][0][:8], sets[0][1][:8])
        sglang = sglang_decode if mode == "decode" else sglang_prefill
        indptr = torch.arange(
            0, (tokens + 1) * TOPK, TOPK, dtype=torch.int32, device="cuda"
        )
        # decode is the Triton kernel already: its Triton column stays empty
        candidates = [
            sglang,
            triton_prefill if mode == "prefill" else None,
            gluon("fp8", indptr),
            gluon("bf16", indptr),
        ]
        times, errors = [], []
        for fn in candidates:
            if fn is None:
                times.append("-")
                errors.append("-")
                continue
            errors.append(f"{one_minus_cos(fn(*sets[0])[:8], ref):.1e}")
            cycle = itertools.cycle(sets)
            _, us = run_perftest(lambda: fn(*next(cycle)))
            times.append(f"{us:.1f}")
        print(
            f"| {tokens} | {mode} | " + " | ".join(times + errors) + " |",
            flush=True,
        )
        del sets, ref


if __name__ == "__main__":
    main()
