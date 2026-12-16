#!/usr/bin/env python3
"""KDA chunked prefill at Kimi-K3.1-Pro's TP8 shape (12 heads x 128) on gfx942:
SGLang's Triton chunk_kda against AITER's FlashKDA as kda_gfx942_prefill launches it.

    HIP_VISIBLE_DEVICES=0 python3 utils/bench_kda_prefill.py

A batch is its sequence lengths plus, per sequence, the 64-token chunk whose start
state is tracked for the prefix cache (-1: none); both kernels write that snapshot
themselves. The last two columns compare the kernels on one call: 1 - cosine of the
outputs, and the relative difference of the states they leave (the final states,
then the snapshots).

Each call reads another copy of the inputs, enough copies to hold 100 MB: a call
does not find its inputs in the GPU's L2. The first start compiles the kernels of
both paths (about a minute with an empty Triton cache).
"""

import itertools
from itertools import accumulate

import torch
from aiter.test_common import run_perftest

from sglang.kernels.ops.attention.fla.kda import chunk_kda
from sglang.kernels.ops.attention.linear import kda_gfx942_prefill

HEADS = 12
DIM = 128
SLOTS = 72
LOWER_BOUND = -5.0
# (sequence lengths, tracked chunk per sequence)
CASES = [
    ([64], [-1]),
    ([1024], [-1]),
    ([4096], [-1]),
    ([16384], [-1]),
    ([1000], [15]),
    ([2100], [32]),
    ([4100], [64]),
    ([16383], [255]),
    ([16320, 63], [-1, -1]),
    ([9170, 7214], [143, 112]),
    ([13107, 3277], [204, 51]),
    ([4096] * 4, [-1] * 4),
    ([3277] * 5, [-1] * 5),
    ([3277] * 5, [51] * 5),
    ([2047] * 8, [-1] * 8),
    ([2047] * 8, [31] * 8),
    ([8192, 4096, 4096], [-1] * 3),
    ([8192, 4096, 2048, 2048], [-1] * 4),
    ([6272] + [128] * 15, [-1] * 16),
    ([1024] * 16, [-1] * 16),
    ([512] * 32, [-1] * 32),
    ([128] * 64, [-1] * 64),
]


def make_batch(seq_lens: list[int], chunks: list[int]) -> dict:
    tokens, num_seqs = sum(seq_lens), len(seq_lens)
    tracked = [c for c in chunks if c >= 0]
    sets = []
    for _ in range(max(4, min(128, 8192 // tokens))):
        q, k, v, g = (
            torch.randn((1, tokens, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
            for _ in range(4)
        )
        beta = torch.randn((1, tokens, HEADS), dtype=torch.bfloat16, device="cuda")
        sets.append((q, k, v, g, beta))
    return {
        "sets": sets,
        "seq_lens": seq_lens,
        "cu_seqlens": torch.tensor(
            [0, *accumulate(seq_lens)], dtype=torch.int32, device="cuda"
        ),
        "slots": torch.arange(1, num_seqs + 1, dtype=torch.int32, device="cuda"),
        "track_state": (
            torch.zeros((num_seqs, HEADS, DIM, DIM), device="cuda") if tracked else None
        ),
        "track_chunk_idx": (
            torch.tensor(chunks, dtype=torch.int32, device="cuda") if tracked else None
        ),
        "track_ssm_h_src": torch.zeros(len(tracked), dtype=torch.int64, device="cuda"),
    }


def main() -> None:
    torch.manual_seed(0)
    a_log = torch.randn((1, 1, HEADS, 1), device="cuda") * 0.3
    dt_bias = torch.randn((HEADS * DIM,), device="cuda") * 0.3
    pool = torch.randn((SLOTS, HEADS, DIM, DIM), device="cuda") * 0.05
    assert kda_gfx942_prefill.preload(ssm_states=pool)

    def sglang(batch, states, q, k, v, g, beta):
        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=states,
            initial_state_indices=batch["slots"],
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=batch["cu_seqlens"],
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            beta_is_raw=True,
            output_intermediate_states=True,
            track_state=batch["track_state"],
            track_chunk_idx=batch["track_chunk_idx"],
        )[0]

    def flash_kda(batch, states, q, k, v, g, beta):
        return kda_gfx942_prefill.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=states,
            cache_indices=batch["slots"],
            query_start_loc=batch["cu_seqlens"],
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            beta_is_raw=True,
            return_intermediate_states=True,
            extend_seq_lens_cpu=batch["seq_lens"],
            track_ssm_h_src=batch["track_ssm_h_src"],
            track_state=batch["track_state"],
            track_chunk_idx=batch["track_chunk_idx"],
        )[0]

    # chunk_kda's autotuned kernels keep the config of their first call; the server
    # makes that call on a long sequence, with and without a snapshot.
    for chunks in ([0], [-1]):
        warm = make_batch([10240], chunks)
        sglang(warm, pool.clone(), *warm["sets"][0])

    print(
        "| sequences | snapshots | chunk_kda, us | FlashKDA, us | chunk_kda / FlashKDA "
        "| output 1-cos | states rel. diff |"
    )
    print("|:---|---:|---:|---:|---:|---:|---:|")
    for seq_lens, chunks in CASES:
        batch = make_batch(seq_lens, chunks)
        num_snapshots = sum(c >= 0 for c in chunks)
        # chunk_kda writes its output into v, so each kernel gets its own copy.
        q, k, v, g, beta = batch["sets"][0]
        outs, states = [], []
        for fn in (sglang, flash_kda):
            end_states = pool.clone()
            out = fn(batch, end_states, q, k, v.clone(), g, beta)
            outs.append(out.float().flatten())
            # What a kernel leaves behind: the final states, then the snapshots.
            kept = [end_states[1 : len(seq_lens) + 1].flatten()]
            if batch["track_state"] is not None:
                kept.append(batch["track_state"].flatten().clone())
            states.append(torch.cat(kept))
        cos = torch.nn.functional.cosine_similarity(outs[0], outs[1], dim=0)
        states_diff = (states[1] - states[0]).norm() / states[0].norm()
        times = []
        for fn in (sglang, flash_kda):
            cycle = itertools.cycle(batch["sets"])
            _, us = run_perftest(lambda: fn(batch, pool, *next(cycle)))
            times.append(us)
        name = " + ".join(
            f"{count} x {length}" if count > 1 else str(length)
            for length, count in (
                (length, len(list(run))) for length, run in itertools.groupby(seq_lens)
            )
        )
        print(
            f"| {name} | {num_snapshots} | {times[0]:.0f} | {times[1]:.0f} "
            f"| {times[0] / times[1]:.2f} "
            f"| {float(1 - cos):.1e} | {float(states_diff):.1e} |",
            flush=True,
        )
        del outs, states


if __name__ == "__main__":
    main()
