import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.dflash_ring_locs import dflash_ring_block_locs
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_rows_per_req,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: only gfx942 reads the ring through dflash_ring_window_rail.
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

BLOCK = 8


@pytest.mark.parametrize("dcp", [1, 8])
def test_block_locs_match_ring_locs(dcp):
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=1023, block_size=BLOCK, dcp_size=dcp
        ),
        dcp_size=dcp,
        req_to_token_rows=9,
        device="cuda",
        window_left=1023,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
    )
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int32, device="cuda")
    prefix = torch.tensor([5000, 700, 3, 0], dtype=torch.int64, device="cuda")
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device="cuda")).reshape(-1)
    expected = ring.locs(req_pool_indices.repeat_interleave(BLOCK), positions)
    got = dflash_ring_block_locs(
        req_pool_indices,
        positions,
        block_size=BLOCK,
        rows_per_req=ring.rows_per_req,
        dcp_size=dcp,
    )
    assert torch.equal(got, expected)


def test_paged_block_locs_match_ring_locs():
    page = 64
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=2047, block_size=BLOCK, page_size=page
        ),
        dcp_size=1,
        req_to_token_rows=9,
        device="cuda",
        window_left=2047,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        page_size=page,
    )
    req_pool_indices = torch.tensor([3, 7, 1, 8], dtype=torch.int64, device="cuda")
    ring.min_pos[req_pool_indices] = torch.tensor(
        [4000, 0, 3, 13], dtype=torch.int32, device="cuda"
    )
    prefix = torch.tensor([5000, 700, 3, 9000], dtype=torch.int64, device="cuda")
    positions = (prefix.unsqueeze(1) + torch.arange(BLOCK, device="cuda")).reshape(-1)
    expected = ring.locs(req_pool_indices.repeat_interleave(BLOCK), positions)
    assert torch.equal(ring.block_locs(req_pool_indices, positions, BLOCK), expected)


def test_window_rail_lists_the_rows_locs_write():
    window_left = 1023
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=window_left, block_size=5, dcp_size=1
        ),
        dcp_size=1,
        req_to_token_rows=9,
        device="cuda",
        window_left=window_left,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
    )
    # Past the window, inside it, floored by a prefix-cache hit, empty, a floor
    # past the length, and a graph's padded lane (slot 0, length 1).
    reqs = [3, 7, 1, 8, 5, 0]
    seq_lens = torch.tensor(
        [5000, 700, 9000, 0, 1, 1], dtype=torch.int32, device="cuda"
    )
    ring.min_pos[torch.tensor(reqs, device="cuda")] = torch.tensor(
        [0, 0, 8500, 0, 40, 0], dtype=torch.int32, device="cuda"
    )
    starts, lens = [3977, 0, 8500, 0, 40, 0], [1023, 700, 500, 0, 0, 1]
    # A strided view, as a caller may hand in: every other element is a request.
    req_pool_indices = torch.tensor(
        [slot for req in reqs for slot in (req, 2)], dtype=torch.int64, device="cuda"
    )[::2]
    # Wider than the batch, as the backend's buffers are.
    indptr = torch.zeros(9, dtype=torch.int32, device="cuda")
    out = torch.full((6 * window_left + 3,), -1, dtype=torch.int64, device="cuda")

    rail_indptr, rows, rail_lens, rail_starts = ring.window_rail(
        req_pool_indices, seq_lens, window=window_left, indptr=indptr, out=out
    )

    expected = torch.cat(
        [
            ring.locs(
                torch.full((n,), int(req), device="cuda"),
                torch.arange(start, start + n, device="cuda"),
            )
            for req, start, n in zip(reqs, starts, lens)
        ]
    )
    assert rail_indptr.tolist() == [0, 1023, 1723, 2223, 2223, 2223, 2224]
    assert rail_starts.tolist() == starts and rail_lens.tolist() == lens
    assert torch.equal(rows[: sum(lens)], expected)
    assert bool((rows[sum(lens) :] == -1).all())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
