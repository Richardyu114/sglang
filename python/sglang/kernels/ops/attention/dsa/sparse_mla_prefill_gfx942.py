"""DSA sparse MLA prefill for raw FP8 KV on gfx942: same contract as
`triton_sparse_mla_fwd` for H <= 16 heads and 576-byte e4m3fnuz KV rows, through
AITER's FlyDSL kernel. Tested on MI325X only.

Off by default. With SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL the `triton` DSA
prefill backend dispatches to it, as it does to gfx950's HIP kernel. It is a
candidate for `--dsa-prefill-backend aiter`, which selects only the assembly
mla_decode_fwd route today."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable

import torch

from sglang.srt.utils.device import is_gfx942_supported

logger = logging.getLogger(__name__)

_ROW_BYTES = 576
# (heads, device index) -> whether AITER's kernel compiled and passed its check there.
_warmed: dict[tuple[int, int], bool] = {}


@functools.cache
def _aiter_sparse_mla() -> tuple[Callable, Callable, Callable] | None:
    """AITER's (support check, forward, warmup) on gfx942; None elsewhere or when
    the installed AITER has no such kernel."""
    if not is_gfx942_supported():
        return None
    try:
        from aiter.ops.flydsl.sparse_mla_fp8raw import (
            flydsl_sparse_mla_fp8raw_fwd,
            flydsl_sparse_mla_fp8raw_supported,
            flydsl_sparse_mla_fp8raw_warmup,
        )
    except ImportError:
        return None
    return (
        flydsl_sparse_mla_fp8raw_supported,
        flydsl_sparse_mla_fp8raw_fwd,
        flydsl_sparse_mla_fp8raw_warmup,
    )


def _warm_up(num_heads: int, device_index: int) -> bool:
    """Compile the kernel for `num_heads` on the device and run AITER's check of
    it; False keeps Triton."""
    aiter_sparse_mla = _aiter_sparse_mla()
    if aiter_sparse_mla is None:
        logger.warning(
            "This AITER has no FlyDSL sparse MLA kernel for gfx942; DSA prefill "
            "keeps the Triton kernel."
        )
        return False
    try:
        ran = aiter_sparse_mla[2](
            torch.device("cuda", device_index), heads=(num_heads,)
        )
    except Exception:
        logger.warning(
            "AITER's FlyDSL sparse MLA failed its warmup; DSA prefill keeps the "
            "Triton kernel.",
            exc_info=True,
        )
        return False
    if not ran:
        # compile-only mode builds the kernel and launches nothing
        logger.warning(
            "AITER's FlyDSL sparse MLA was compiled but not run; DSA prefill "
            "keeps the Triton kernel."
        )
    return bool(ran)


def preload(num_heads: int, device: torch.device | str) -> bool:
    """Compile the kernel before serving. Returns whether prefill can use it."""
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    key = (num_heads, index)
    if key not in _warmed:
        _warmed[key] = 1 <= num_heads <= 16 and _warm_up(num_heads, index)
    return _warmed[key]


@functools.cache
def _warn_declined() -> None:
    logger.warning(
        "AITER's FlyDSL sparse MLA declined a DSA prefill batch; such batches run "
        "on the Triton kernel (logged once)."
    )


def supports_sparse_mla_prefill_gfx942(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    d_v: int,
) -> bool:
    """Whether the kernel `preload` compiled takes this call. Compiles nothing."""
    aiter_sparse_mla = _aiter_sparse_mla()
    supported = (
        aiter_sparse_mla is not None
        and d_v == 512
        and kv.shape[-1] == _ROW_BYTES
        and _warmed.get((q_nope.shape[1], q_nope.device.index), False)
        and aiter_sparse_mla[0](q_nope, q_rope, kv, indices)
    )
    if not supported:
        _warn_declined()
    return supported


def sparse_mla_prefill_gfx942(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """q_nope [T, H, 512] / q_rope [T, H, 64] bf16, kv [N, 1, 576] raw e4m3fnuz rows,
    indices [T, 1, topk] or [T, topk] int32 (-1 = no key).
    Returns [1, T, H, 512] bf16."""
    out = _aiter_sparse_mla()[1](q_nope, q_rope, kv, indices, sm_scale)
    return out.unsqueeze(0)
