"""A DFLASH draft KV ring's window rail in one launch: per request, the ring rows of
``rail_len`` consecutive positions from ``start``, CSR-packed at ``indptr`` and equal
to ``DFlashDraftKVRing.locs`` of those positions for an unpaged ring without DCP."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_ring_window_rail_kernel(
    req_pool_indices_ptr,
    starts_ptr,
    indptr_ptr,
    out_ptr,
    rows_per_req,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0)
    req = tl.load(req_pool_indices_ptr + lane)
    start = tl.load(starts_ptr + lane)
    rail_start = tl.load(indptr_ptr + lane).to(tl.int64)
    rail_len = tl.load(indptr_ptr + lane + 1).to(tl.int64) - rail_start
    offs = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    # start >= 0, so % is the floor remainder; row 0 is the write sink.
    rows = 1 + req * rows_per_req + (start + offs) % rows_per_req
    tl.store(out_ptr + rail_start + offs, rows, mask=offs < rail_len)


def dflash_ring_window_rail(
    *,
    req_pool_indices: torch.Tensor,
    starts: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor,
    rows_per_req: int,
    max_rail_len: int,
) -> None:
    """Fill ``out[indptr[i] : indptr[i + 1]]`` (int64) with request ``i``'s ring rows
    of the positions from ``starts[i]`` (int64, >= 0); ``indptr`` is int32
    ``[num_reqs + 1]`` and no rail is longer than ``max_rail_len``. Every tensor is
    1-D and contiguous: the kernel steps through them by element."""
    if req_pool_indices.dtype != torch.int64 or starts.dtype != torch.int64:
        raise ValueError("DFLASH ring window rail takes int64 request rows and starts.")
    for tensor in (req_pool_indices, starts, indptr, out):
        if tensor.dim() != 1 or not tensor.is_contiguous():
            raise ValueError("DFLASH ring window rail takes contiguous 1-D tensors.")
    num_reqs = int(starts.numel())
    if int(req_pool_indices.numel()) != num_reqs or int(indptr.numel()) != num_reqs + 1:
        raise ValueError(
            f"DFLASH ring window rail: {req_pool_indices.numel()} request rows, "
            f"{num_reqs} starts, {indptr.numel()} indptr entries."
        )
    if num_reqs == 0 or max_rail_len <= 0:
        return
    block = min(1024, triton.next_power_of_2(max_rail_len))
    _dflash_ring_window_rail_kernel[(num_reqs, triton.cdiv(max_rail_len, block))](
        req_pool_indices,
        starts,
        indptr,
        out,
        int(rows_per_req),
        BLOCK=block,
        num_warps=1 if block <= 128 else 4,
    )
