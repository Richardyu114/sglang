import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import triton_backend
from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
    WindowRail,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import dflash_draft_ring
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_rows_per_req,
)
from sglang.srt.speculative.spec_info import (
    SpecInput,
    SpecInputType,
    SpeculativeAlgorithm,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _BonusTokenVerifyInput(SpecInput):
    def __init__(self):
        super().__init__(SpecInputType.EAGLE_VERIFY)
        self.draft_token_num = 6
        self.num_tokens_per_req = 7


class _RunnerIds:
    is_translating = False
    window_sub_pools = ()
    window_storage = IdSpaceKind.FULL

    def pack_read_stream(
        self,
        plan,
        *,
        req_pool_indices,
        seq_lens,
        indptr,
        out,
        kv_start_idx=None,
        kind=IdSpaceKind.FULL,
        num_token_blocks=1,
        token_mapping=None,
    ):
        out.zero_()
        return False


class _RecordingTritonBackend(TritonAttnBackend):
    def build_unified_kv_indices(
        self,
        _prefix_kv_indptr,
        _prefix_kv_indices,
        extend_start_loc,
        extend_seq_lens,
        _extend_kv_indices,
        batch_size,
    ):
        self.recorded_extend_start_loc = extend_start_loc.clone()
        self.recorded_extend_seq_lens = extend_seq_lens.clone()
        return (
            torch.zeros(batch_size + 1, dtype=torch.int32),
            torch.zeros(batch_size * 7, dtype=torch.int64),
            torch.zeros(batch_size, dtype=torch.int32),
        )

    def extend_attention_fwd_unified(self, *_args, **_kwargs):
        self.recorded_window_start_pos = _kwargs["window_start_pos"].clone()
        return None


def _make_backend(batch_size, capture_width=7):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.device = torch.device("cpu")
    backend.num_draft_tokens = 9
    backend.target_verify_num_tokens_per_req = capture_width
    backend.max_context_len = 128
    backend.qo_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    backend.kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    backend.window_lengths = {}
    backend.window_write_sub_pools = ()
    backend.window_kv_indptr = {}
    backend.mask_indptr = torch.zeros(batch_size + 1, dtype=torch.int64)
    backend.cuda_graph_kv_indices = torch.zeros(256, dtype=torch.int64)
    backend.runner_ids = _RunnerIds()
    backend.sliding_window_size = None
    backend.verify_reads_window_kv_only = False
    backend.use_sliding_window_kv_pool = False
    backend._verify_mask = None
    return backend


def _make_forward_batch(batch_size, spec_info):
    seq_lens = torch.arange(32, 32 + batch_size, dtype=torch.int64)
    return SimpleNamespace(
        batch_size=batch_size,
        input_ids=torch.zeros(batch_size * 7, dtype=torch.int64),
        req_pool_indices=torch.arange(batch_size, dtype=torch.int64),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_sum=int(seq_lens.sum()),
        encoder_lens=None,
        spec_info=spec_info,
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        # A static pool's reads never touch the plan.
        iteration_ids=None,
    )


def _assert_verify_width(backend, batch_size):
    assert torch.equal(
        backend.forward_metadata.qo_indptr,
        torch.arange(0, (batch_size + 1) * 7, 7, dtype=torch.int32),
    )
    assert backend.forward_metadata.max_extend_len == 7


def test_eager_target_verify_uses_bonus_token_width():
    batch_size = 2
    backend = _make_backend(batch_size, capture_width=9)
    spec_info = _BonusTokenVerifyInput()

    backend.init_forward_metadata(_make_forward_batch(batch_size, spec_info))

    assert spec_info.draft_token_num == 6
    assert spec_info.num_tokens_per_req == 7
    _assert_verify_width(backend, batch_size)
    assert torch.equal(
        backend.forward_metadata.mask_indptr,
        torch.tensor([0, 273, 553], dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("batch_size", "raw_batch_size"),
    ((2, 2), (4, 3)),
)
@pytest.mark.parametrize("unset_width", (None, -1, 0))
def test_graph_capture_and_padded_replay_use_bonus_token_width(
    batch_size, raw_batch_size, unset_width
):
    backend = _make_backend(batch_size)
    capture_spec = None
    if unset_width is not None:
        capture_spec = SpecInput(SpecInputType.EAGLE_VERIFY)
        capture_spec.num_tokens_per_req = unset_width
    capture_batch = _make_forward_batch(batch_size, capture_spec)

    backend.init_forward_metadata_out_graph(
        capture_batch,
        in_capture=True,
    )
    _assert_verify_width(backend, batch_size)

    spec_info = _BonusTokenVerifyInput()
    replay_batch = _make_forward_batch(batch_size, spec_info)
    replay_batch.seq_lens[raw_batch_size:] = 1

    backend.init_forward_metadata_out_graph(
        replay_batch,
        in_capture=False,
    )

    _assert_verify_width(backend, batch_size)


@pytest.mark.parametrize(
    "algorithm,is_draft_worker,needs_decode",
    [
        (SpeculativeAlgorithm.DFLASH, True, False),
        (SpeculativeAlgorithm.DSPARK, True, True),
        (SpeculativeAlgorithm.DFLASH, False, True),
    ],
    ids=["dflash-draft", "dspark-draft", "dflash-target"],
)
def test_gfx942_decode_partials_and_verify_window(
    algorithm, is_draft_worker, needs_decode, monkeypatch
):
    """Skipping decode partials must preserve the draft's verify window."""
    monkeypatch.setattr(triton_backend, "_is_gfx942", True)
    monkeypatch.setattr(triton_backend, "is_gfx95_supported", lambda: False)
    monkeypatch.setattr(triton_backend, "get_device_core_count", lambda gpu_id: 304)
    batch_size, width, window = 2, 7, 20
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        gpu_id=0,
        is_draft_worker=is_draft_worker,
        spec_algorithm=algorithm,
        decode_num_tokens_per_req=lambda: width,
        sliding_window_size=window,
        model_config=SimpleNamespace(
            attention_arch=AttentionArch.MLA,
            head_dim=64,
            v_head_dim=64,
            swa_v_head_dim=32,
            is_encoder_decoder=False,
            get_max_num_attention_heads=lambda: 2,
            get_num_kv_heads=lambda tp, dcp: 1,
        ),
        req_to_token_pool=SimpleNamespace(
            size=batch_size, max_context_len=128, req_to_token=None
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(sub_pool=lambda name: None)
        ),
        token_to_kv_pool_allocator=None,
        runner_ids=_RunnerIds(),
    )
    batch = _make_forward_batch(batch_size, SpecInput(SpecInputType.DFLASH_VERIFY))
    num_tokens = batch_size * width
    with get_context().override_server_args(
        speculative_algorithm=algorithm.name,
        speculative_num_draft_tokens=width,
        speculative_eagle_topk=1,
    ):
        backend = TritonAttnBackend(model_runner=runner)
        backend.init_cuda_graph_state(max_bs=batch_size, max_num_tokens=num_tokens)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)

    rows = num_tokens if needs_decode else 0
    shape = (rows, 2, backend.max_kv_splits)
    assert backend.max_kv_splits > 0
    assert backend.cuda_graph_attn_logits.shape == (*shape, 64)
    assert backend.cuda_graph_attn_lse.shape == shape
    assert backend.cuda_graph_extra_attn_logits[32].shape == (*shape, 32)
    assert backend.cuda_graph_num_kv_splits.shape == (num_tokens,)
    _assert_verify_width(backend, batch_size)
    metadata = backend.forward_metadata
    assert metadata.attn_logits is None
    assert metadata.attn_lse is None
    assert metadata.num_kv_splits is None
    assert not metadata.extra_attn_logits
    rail = metadata.windows[IdSpaceKind.FULL]
    assert rail.kv_indptr.tolist() == [0, 20, 40]
    assert rail.kv_offsets.tolist() == [12, 13]
    assert rail.kv_indices.numel() >= 40


def _ring_window_rail_reference(
    *, req_pool_indices, starts, indptr, out, rows_per_req, max_rail_len
):
    for lane, (req, start) in enumerate(zip(req_pool_indices, starts)):
        positions = int(start) + torch.arange(int(indptr[lane + 1] - indptr[lane]))
        rows = 1 + int(req) * rows_per_req + positions % rows_per_req
        out[int(indptr[lane]) : int(indptr[lane + 1])] = rows


def _make_ring_backend(batch_size, window):
    def no_req_to_token_read(*_args, **_kwargs):
        raise AssertionError("a ring reader packed req_to_token ids")

    backend = _make_backend(batch_size)
    backend.dcp_size = 1
    backend.runner_ids.pack_read_stream = no_req_to_token_read
    backend.window_lengths = {"full": window}
    backend.window_kv_indptr = {"full": torch.zeros(batch_size + 1, dtype=torch.int32)}
    # What init_cuda_graph_state sizes its buffers from.
    backend.is_draft_runner = True
    backend.skip_prefill = False
    backend.num_head = 2
    backend.max_kv_splits = 2
    backend.v_head_dim = 4
    backend.extra_v_head_dims = ()
    backend.lean_total_programs = 1
    backend.lean_block_m = 1
    backend.lean_v_head_dim = 4
    return backend


@pytest.mark.parametrize("graph", (False, True))
def test_draft_kv_ring_rail_reads_ring_rows_not_req_to_token(graph, monkeypatch):
    """A draft KV ring's rows are not req_to_token's: under the ring the window
    rail lists ring rows, and no req_to_token stream is packed or allocated."""
    monkeypatch.setattr(
        dflash_draft_ring, "dflash_ring_window_rail", _ring_window_rail_reference
    )
    batch_size, window = 2, 20
    backend = _make_ring_backend(batch_size, window)
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=window, block_size=7, dcp_size=1
        ),
        dcp_size=1,
        req_to_token_rows=batch_size + 1,
        device="cpu",
        window_left=window,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
    )
    # Request 1's prefix-cache hit left the ring without its first 30 positions.
    ring.min_pos[1] = 30
    backend.set_draft_kv_ring(ring)

    forward_batch = _make_forward_batch(batch_size, _BonusTokenVerifyInput())
    if graph:
        backend.init_cuda_graph_state(batch_size, batch_size * 7)
        assert backend.cuda_graph_kv_indices.numel() == 0
        backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
    else:
        backend.init_forward_metadata(forward_batch)
    assert backend.forward_metadata.kv_indices is None or (
        backend.forward_metadata.kv_indices.numel() == 0
    )

    # seq_lens are 32 and 33: the windows are [12, 32) and [30, 33).
    rail = backend.forward_metadata.windows["full"]
    expected = torch.cat(
        [
            ring.locs(torch.zeros(20, dtype=torch.int64), torch.arange(12, 32)),
            ring.locs(torch.ones(3, dtype=torch.int64), torch.arange(30, 33)),
        ]
    )
    assert rail.kv_indptr.tolist() == [0, 20, 23]
    assert torch.equal(rail.kv_indices[:23], expected)
    assert rail.kv_offsets[:batch_size].tolist() == [12, 30]
    if not graph:
        return

    # A replay refills the captured buffers: other requests, a padded lane.
    forward_batch.req_pool_indices[:] = torch.tensor([1, 0])
    forward_batch.seq_lens[:] = torch.tensor([35, 1])
    backend.init_forward_metadata_out_graph(forward_batch, in_capture=False)
    assert rail is backend.forward_metadata.windows["full"]
    assert rail.kv_indptr.tolist() == [0, 5, 6]
    expected = ring.locs(torch.ones(5, dtype=torch.int64), torch.arange(30, 35))
    assert rail.kv_indices[:6].tolist() == expected.tolist() + [1]
    assert rail.kv_offsets[:batch_size].tolist() == [30, 0]


@pytest.mark.parametrize("with_spec_info", (False, True))
def test_unified_target_verify_uses_resolved_metadata(with_spec_info):
    batch_size = 2
    backend = _RecordingTritonBackend.__new__(_RecordingTritonBackend)
    backend.device = torch.device("cpu")
    backend.dcp_size = 1
    backend.enable_deterministic = True
    backend.use_dense_fp8_chunked_prefill = False
    backend.allow_bidirectional_attention_in_extend = False
    backend.page_size = 1
    backend.use_sliding_window_kv_pool = False
    backend.window_write_sub_pools = ()
    layer_kv = SimpleNamespace(
        key=lambda: torch.zeros((1, 1, 4)), value=lambda: torch.zeros((1, 1, 4))
    )
    # The window layer's KV lives in the full sub-pool; its one rail reads it.
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _layer_id: layer_kv,
            route=lambda _layer_id: SimpleNamespace(sub_pool="full"),
        )
    )
    backend.forward_metadata = ForwardMetadata(
        attn_logits=None,
        attn_lse=None,
        max_extend_len=7,
        num_kv_splits=None,
        kv_indptr=torch.zeros(batch_size + 1, dtype=torch.int32),
        kv_indices=torch.zeros(1, dtype=torch.int64),
        qo_indptr=torch.tensor([0, 7, 14], dtype=torch.int32),
        custom_mask=None,
        mask_indptr=None,
        windows={
            "full": WindowRail(
                kv_indptr=torch.tensor([0, 8, 20], dtype=torch.int32),
                kv_indices=torch.zeros(20, dtype=torch.int64),
            )
        },
    )
    layer = SimpleNamespace(
        layer_id=0,
        qk_head_dim=4,
        v_head_dim=4,
        tp_q_head_num=1,
        k_scale=None,
        v_scale=None,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=16,
        scaling=0.5,
        xai_temperature_len=None,
    )
    forward_batch = SimpleNamespace(
        batch_size=batch_size,
        forward_mode=ForwardMode.TARGET_VERIFY,
        mha_one_shot=False,
        out_cache_loc=torch.zeros(batch_size * 7, dtype=torch.int64),
        extend_seq_lens=None,
        extend_start_loc=None,
        extend_prefix_lens=None,
        seq_lens=torch.tensor([32, 64], dtype=torch.int64),
        spec_info=_BonusTokenVerifyInput() if with_spec_info else None,
    )
    q = torch.zeros((batch_size * 7, 4))

    output = backend.forward_extend(
        q,
        q,
        q,
        layer,
        forward_batch,
        save_kv_cache=False,
    )

    assert output.shape == q.shape
    assert torch.equal(
        backend.recorded_extend_seq_lens,
        torch.tensor([7, 7], dtype=torch.int32),
    )
    assert torch.equal(
        backend.recorded_extend_start_loc,
        torch.tensor([0, 7], dtype=torch.int32),
    )
    assert torch.equal(
        backend.recorded_window_start_pos,
        torch.tensor([24, 52], dtype=torch.int64),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_replicated_draft_metadata_and_writes_share_physical_ids():
    """Replicated draft metadata must read the relocated rows written by attention."""
    from sglang.srt.configs.attention_execution import attention_dcp_size
    from sglang.srt.mem_cache.kv.alloc.id_space import ReplicatedTokenIds, UnitIds
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    owner = UnitIds(
        num_virtual_ids=4,
        num_physical_units=4,
        unit_tokens=4,
        shards_under_dcp=True,
        device="cpu",
    )
    owner.reset()
    owner.bind(torch.tensor([1]), torch.tensor([3]))
    replicated = ReplicatedTokenIds(owner, factor=2)
    virtual = torch.arange(8, 16)
    runner_ids = RunnerIds.__new__(RunnerIds)
    runner_ids.req_to_token = virtual.view(1, -1)
    runner_ids.page_size = 4
    runner_ids.device = "cpu"
    runner_ids._spaces = {IdSpaceKind.FULL: replicated.space(IdSpaceKind.FULL)}
    runner_ids._role_sub_pools = {}
    runner_ids.is_translating = True
    runner_ids.defer_read_translate = False
    plan = runner_ids.plan(
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        seq_lens_cpu=torch.tensor([8]),
        write_virtual=virtual,
    )
    batch = SimpleNamespace(positions=torch.arange(8))
    plan.bind(batch, runner_ids)
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.runner_ids = runner_ids
    backend.kv_indptr = torch.zeros(2, dtype=torch.int32)
    backend.dcp_size = attention_dcp_size(
        backend="triton",
        model_config=None,
        dcp_size=2,
        is_draft_worker=True,
        is_dspark=True,
        is_hip=True,
    )
    backend.dcp_rank = 0
    stored = torch.full((40,), -1, dtype=torch.int64)

    def store(layer, loc, k, v, **kwargs):
        assert loc.physical
        assert not kwargs
        stored[loc.loc] = k

    from sglang.srt.mem_cache.kv.router import PlainPoolRouter

    pool = SimpleNamespace(start_layer=0, set_kv_buffer=store)
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    backend.token_to_kv_pool = pool
    values = torch.arange(100, 108)
    backend._set_kv_buffer(
        batch,
        SimpleNamespace(layer_id=0),
        KVWriteLoc(batch.out_cache_loc, physical=True),
        values,
        values,
    )
    torch.testing.assert_close(batch.out_cache_loc, torch.arange(24, 32))
    # The same entry point fills eager and address-stable graph index buffers.
    indices = torch.empty(8, dtype=torch.int64)
    address = indices.data_ptr()
    for physical_page in (3, 2):
        owner.bind(torch.tensor([1]), torch.tensor([physical_page]))
        plan = runner_ids.plan(
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([8]),
            seq_lens_cpu=torch.tensor([8]),
            write_virtual=virtual,
        )
        plan.bind(batch, runner_ids)
        backend._set_kv_buffer(
            batch,
            SimpleNamespace(layer_id=0),
            KVWriteLoc(batch.out_cache_loc, physical=True),
            values,
            values,
        )
        backend._fill_kv_indptr_and_indices(
            plan, 1, torch.tensor([8]), torch.tensor([0]), indices
        )
        assert indices.data_ptr() == address
        torch.testing.assert_close(indices, batch.out_cache_loc)
        torch.testing.assert_close(stored[indices], values)
