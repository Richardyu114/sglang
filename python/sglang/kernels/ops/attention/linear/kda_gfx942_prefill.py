# SPDX-License-Identifier: Apache-2.0
"""Fail-closed adapter for AITER's FlashKDA chunked prefill on gfx942 (MI300X / MI325X).

``TritonKDAKernel.extend`` tries :func:`extend` on ROCm after the gfx950 kernel. It
returns None for anything FlashKDA does not cover, and the caller keeps the Triton
``chunk_kda`` path.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from itertools import accumulate

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE
from sglang.kernels.ops.attention.fla.kda import chunk_kda

logger = logging.getLogger(__name__)

_DIM = 128
_LOWER_BOUND = -5.0
# Chunks (of 64 tokens) in each sequence of the chunk_kda warmup.
# Its state kernel compiles once per chunk-count bucket (NT_BUCKET in chunk_delta_h:
# up to 32 chunks, 33 to 128, more), so there is one count per bucket;
# the counts are arbitrary picks inside their bucket.
# Past 256 chunk x head tiles chunk_kda runs three unfused kernels instead of one,
# and at 12 heads that is 22 chunks, so every count here compiles those too.
_CHUNK_KDA_WARMUP_CHUNKS = (160, 64, 26)


@functools.cache
def _aiter_kda() -> tuple[Callable, Callable] | None:
    """AITER's chunked KDA forward and its warmup on gfx942; None elsewhere or when
    AITER lacks them."""
    if not torch.version.hip or not torch.cuda.is_available():
        return None
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        return None
    try:
        from aiter.ops.triton.kimi_delta_attn import (
            chunk_kimi_delta_attn,
            warmup_chunk_kimi_delta_attn,
        )
    except ImportError:
        logger.warning(
            "AITER has no chunk_kimi_delta_attn; KDA prefill keeps the Triton "
            "chunk_kda kernel",
            exc_info=True,
        )
        return None
    return chunk_kimi_delta_attn, warmup_chunk_kimi_delta_attn


@functools.lru_cache(maxsize=16)
def _host_bounds(seq_lens: tuple[int, ...]) -> torch.Tensor:
    """Host ``cu_seqlens``: AITER plans from it without reading the device back."""
    return torch.tensor([0, *accumulate(seq_lens)], dtype=torch.int32)


@functools.lru_cache(maxsize=16)
def _batch_rows(num_rows: int, device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(arange, ones)`` of a batch: its snapshot rows (int64, the dtype AITER's
    warmup compiles for) and the mask of rows that start from a stored state."""
    device = torch.device("cuda", device_index)
    return (
        torch.arange(num_rows, device=device),
        torch.ones(num_rows, dtype=torch.bool, device=device),
    )


def _aligned(x: torch.Tensor) -> torch.Tensor:
    """Triton compiles a second variant for a data pointer that is not 16 B aligned."""
    return x if x.data_ptr() % 16 == 0 else x.clone()


def _warm_chunk_kda(length: int, *, tracked: bool, ssm_states: torch.Tensor) -> None:
    """Run ``chunk_kda`` as ``TritonKDAKernel.extend`` does, on one sequence of zeros
    in slot 0 of ``ssm_states``, with or without a tracked state snapshot."""
    device, num_heads = ssm_states.device, ssm_states.shape[1]

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, dtype=dtype, device=device)

    chunk_kda(
        q=zeros(1, length, num_heads, _DIM),
        k=zeros(1, length, num_heads, _DIM),
        v=zeros(1, length, num_heads, _DIM),
        g=zeros(1, length, num_heads, _DIM),
        beta=zeros(1, length, num_heads),
        # Triton compiles another state kernel for a storage of more than 2 GB, so
        # this is the pool itself; zeros leave the zero state of a fresh slot as is.
        initial_state=ssm_states,
        initial_state_indices=zeros(1, dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device=device),
        A_log=zeros(num_heads, dtype=torch.float32),
        dt_bias=zeros(num_heads * _DIM, dtype=torch.float32),
        lower_bound=_LOWER_BOUND,
        beta_is_raw=True,
        track_state=(
            zeros(1, *ssm_states.shape[1:], dtype=torch.float32) if tracked else None
        ),
        track_chunk_idx=zeros(1, dtype=torch.int32) if tracked else None,
    )


@functools.cache
def _ready(num_heads: int, device_index: int) -> bool:
    """Compile the FlashKDA variants a prefill reaches; False when AITER cannot run
    them here (for example ``AITER_FDA_ENABLE=0``)."""
    aiter_kda = _aiter_kda()
    if aiter_kda is None:
        return False
    try:
        # :func:`extend` calls FlashKDA as this warmup does: no fused output norm,
        # int32 snapshot offsets, int64 snapshot rows.
        aiter_kda[1](
            num_heads=num_heads,
            norm=False,
            checkpoints=True,
            device=torch.device("cuda", device_index),
        )
    except Exception:
        logger.warning(
            "AITER FlashKDA failed its warmup; KDA prefill keeps the Triton "
            "chunk_kda kernel",
            exc_info=True,
        )
        return False
    return True


def preload(*, ssm_states: torch.Tensor) -> bool:
    """Compile, before serving, the kernels of a gfx942 prefill: the FlashKDA
    variants, or the ``chunk_kda`` kernels when FlashKDA will not run (an AITER
    that cannot serve it, ``AITER_FDA_ENABLE=0``, or a state pool that is not
    fp32). True when FlashKDA runs.

    ``ssm_states`` is one layer of the state pool, ``[slots, H, V, K]``.
    """
    # extend() takes an fp32 pool only, so any other pool stays on chunk_kda.
    if ssm_states.dtype == torch.float32 and _ready(
        ssm_states.shape[1], ssm_states.device.index
    ):
        return True
    for chunks in _CHUNK_KDA_WARMUP_CHUNKS:
        # with and without a state snapshot: two more variants of the state kernel
        for tracked in (True, False):
            _warm_chunk_kda(chunks * CHUNK_SIZE, tracked=tracked, ssm_states=ssm_states)
    return False


def extend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    beta_is_raw: bool = False,
    return_intermediate_states: bool = False,
    **kwargs,
):
    """``TritonKDAKernel.extend`` on AITER's FlashKDA, or None when it is not covered.

    FlashKDA applies the gate (A_log, dt_bias, lower bound -5), the beta sigmoid
    and the q / k L2 norms itself. It updates the states at ``cache_indices`` in
    place and writes the optional fp32 ``track_state`` snapshot. It cannot return
    the per-chunk states ``h``.
    """
    seq_lens = kwargs.get("extend_seq_lens_cpu")
    track_state = kwargs.get("track_state")
    track_chunk_idx = kwargs.get("track_chunk_idx")
    track_ssm_h_src = kwargs.get("track_ssm_h_src")
    if not (
        _aiter_kda() is not None
        # spec-decode extends stay on the reference path
        and not kwargs.get("is_spec_decode", False)
        # a breakable prefill graph pads the batch and replays static chunk tables
        and kwargs.get("chunk_indices") is None
        and (track_state is None) == (track_chunk_idx is None)
        # aligned-only tracking reads the final state, so h is not needed
        and not (
            return_intermediate_states
            and track_state is None
            and (track_ssm_h_src is None or track_ssm_h_src.numel() > 0)
        )
        and lower_bound == _LOWER_BOUND
        and beta_is_raw
        and A_log is not None
        and dt_bias is not None
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, g, beta))
        and ssm_states.dtype == torch.float32
        and cache_indices.dtype == torch.int32
        and q.shape == k.shape == v.shape == g.shape
        and q.ndim == 4
        and q.shape[0] == 1
        and q.shape[-1] == _DIM
        and ssm_states.shape[-2:] == (_DIM, _DIM)
        and isinstance(seq_lens, list)
        and len(seq_lens) == cache_indices.numel()
        and min(seq_lens) > 0
        and sum(seq_lens) == q.shape[1]
        and _ready(q.shape[2], q.device.index)
    ):
        return None
    rows, has_state = _batch_rows(len(seq_lens), q.device.index)
    snapshot = {}
    if track_state is not None:
        # AITER writes no snapshot at offset 0, where chunk_kda stores the start
        # state: every row starts as that state, and the kernel overwrites the others.
        torch.index_select(ssm_states, 0, cache_indices, out=track_state)
        snapshot = {
            "checkpoint_state": track_state,
            # a row without a snapshot (-1) gets a negative offset: nothing is written
            "checkpoint_offsets": track_chunk_idx * CHUNK_SIZE,
            "checkpoint_state_indices": rows,
        }
    output = torch.empty_like(v)
    _aiter_kda()[0](
        _aligned(q.contiguous()),
        _aligned(k.contiguous()),
        _aligned(v.contiguous()),
        _aligned(g.contiguous()),
        _aligned(beta.contiguous()),
        A_log=A_log.reshape(-1).float().contiguous(),
        dt_bias=dt_bias.reshape(-1).float().contiguous(),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=_LOWER_BOUND,
        state_v_first=True,
        cu_seqlens=query_start_loc,
        cu_seqlens_cpu=_host_bounds(tuple(seq_lens)),
        out=output,
        state_cache=ssm_states,
        state_indices=cache_indices,
        has_initial_state=has_state,
        **snapshot,
    )
    return (output, None) if return_intermediate_states else output
