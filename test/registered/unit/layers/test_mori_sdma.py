# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for Kimi-K3's optional MORI transport."""

import sys
import threading
import unittest
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import mori_sdma as sdma
from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.models import kimi_k3
from sglang.srt.models.kimi_k3_amd import moe
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _Gather:
    owner = None

    def __init__(
        self, rank, world, *, input_buffer_size, output_buffer_size, copy_output_to_user
    ):
        assert not copy_output_to_user and world == 8
        ratio = 1 if isinstance(self, _Scatter) else world
        assert output_buffer_size == input_buffer_size * ratio
        self.rank = rank
        self.owner.handles.append(weakref.ref(self))
        self.buffer = torch.full((output_buffer_size // 2,), -1, dtype=torch.bfloat16)

    def get_output_transit_buffer(self, dtype, device):
        assert (dtype, device) == (self.buffer.dtype, self.buffer.device)
        return self.buffer

    def start_async(self, block, output, count, stream=None):
        scatter = isinstance(self, _Scatter)
        assert block.dtype == torch.bfloat16 and block.is_contiguous()
        assert count == (block.nbytes // 32 if scatter else block.numel())
        self.owner.trace.append("put" if scatter else "gather")
        self.stream, self.source = stream, weakref.ref(block)

    def receive(self, block):
        out = self.buffer[: 8 * block.numel()].view(8, -1)
        if self.stream is self.owner.test_stream:
            for r in range(8):
                out[r].copy_(block.flatten() + r - self.rank)
        else:
            out.copy_(block.flatten())

    def wait_async(self, stream=None, capturing=False):
        assert capturing and self.stream is stream
        self.owner.trace.append("wait gather")
        block = self.source()
        if stream is self.owner.side:
            # Make an early consumer see stale transit data until the join.
            self.owner.write = lambda: self.receive(block)
        else:
            self.receive(block)


class _Scatter(_Gather):
    def wait_async(self, stream=None):
        assert self.stream is stream
        self.owner.wait_started.set()
        self.owner.trace.append("wait rs")
        self.receive(self.source().chunk(8)[self.rank])
        if self.owner.corrupt:
            self.buffer[0] += 64


class TestMoriSdma(CustomTestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(sdma.create_sdma_front.cache_clear)
        self.use = stack.enter_context
        self.trace, self.handles, self.exits, self.votes = [], [], [], []
        self.corrupt = self.peer_failed = False
        self.wait_started = threading.Event()
        self.write = None
        self.main = self.current = NS(wait_stream=self.join, device=torch.device("cpu"))
        self.side = NS(
            wait_stream=lambda other: self.trace.append("producer"),
            record_event=lambda: NS(wait=lambda other: self.trace.append("event")),
        )
        self.test_stream = Mock()
        self.tp = Mock(
            rank_in_group=7,
            ranks=list(range(8, 16)),
            device=self.main.device,
            all_gather_into_tensor=self.gather,
            reduce_scatter_tensor=self.reduce,
        )
        self.api = NS(
            _shmem_module_loaded_gpus=set(),
            _ensure_shmem_module=Mock(),
            shmem_get_unique_id=Mock(return_value=b"uid"),
            MORI_SHMEM_INIT_WITH_UNIQUEID=1,
            shmem_mype=lambda: self.tp.rank_in_group,
            shmem_npes=lambda: 8,
            shmem_malloc=Mock(return_value=1),
            shmem_free=Mock(),
        )
        self.cpp = NS(
            AllgatherSdmaHandle=_Gather,
            All2allSdmaHandle=_Scatter,
            shmem_init_attr=Mock(return_value=0),
        )
        modules = {
            "mori": NS(__version__="1.2.5", __file__="/fake", cpp=self.cpp),
            "mori.shmem": NS(api=self.api),
            "mori.ccl": NS(
                AllgatherSdma=_Gather, All2allSdma=_Scatter, collective=Mock()
            ),
        }
        self.use(patch.object(kimi_k3, "_k3_bf16_gemm", self.gemm))
        self.use(patch.dict(sys.modules, modules))
        self.use(patch.object(_Gather, "owner", self))
        self.use(temp_set_env(MORI_ENABLE_SDMA="1", MORI_SHMEM_HEAP_SIZE="640MiB"))
        self.use(envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT.override(True))
        self.use(envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False))
        self.use(envs.SGLANG_DEBUG_ROCM_K3_MORI_SDMA_RS.override(False))

        def install(obj, **values):
            self.use(patch.multiple(obj, **values))

        install(
            torch.cuda,
            device=nullcontext,
            Stream=lambda device: self.test_stream,
            current_stream=lambda: self.current,
            stream=self.stream,
            synchronize=Mock(),
            mem_get_info=lambda device: (2**32, 2**33),
        )
        install(
            torch.distributed,
            all_reduce=self.vote,
            broadcast_object_list=self.broadcast,
        )
        install(
            sdma,
            _first_use=True,
            reduce_scatter_single=self.reduce,
            atexit=NS(register=self.exits.append),
        )
        install(
            moe,
            _is_gfx942=True,
            _use_aiter=True,
            _row_sharded_tail_supported=True,
            get_parallel=lambda: NS(tp_group=self.tp),
            _eager_side_stream=lambda: self.side,
        )

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def join(self, stream):
        if self.write:
            self.write()
            self.write = None
        self.trace.append("join")

    def vote(self, flag, op, group):
        if group is self.tp.cpu_group:
            assert op == torch.distributed.ReduceOp.MIN
            self.votes.append(flag.item())
            if self.peer_failed:
                flag.fill_(1)
        else:
            assert group is self.tp.device_group
            assert op == torch.distributed.ReduceOp.MAX
            if self.peer_failed:
                flag.fill_(1)

    def broadcast(self, payload, src, group):
        assert src == 8 and group is self.tp.cpu_group
        if self.tp.rank_in_group:
            payload[0] = b"uid"
        self.trace.append(("uid", payload[0]))

    def gather(self, out, block):
        self.trace.append(("rccl", block.shape[1]))
        out.copy_(block.repeat(8, 1))

    def reduce(self, out, block, group=None):
        assert group is None or group is self.tp.device_group
        self.trace.append("rs" if group is None else "reference")
        out.copy_(block.chunk(8)[7] * 8)

    def gemm(self, x, weight, out_dtype=None):
        stage = {10: "front", 6: "gate", 8: "down"}[weight.shape[0]]
        self.trace.append(stage)
        return torch.cat((x[:, :2], x + 1), dim=1) if stage == "front" else x

    def experts(self, x, topk, *, pre_quant_input):
        self.trace.append("experts")
        self.routed, self.top, self.scales = x, topk, pre_quant_input
        return x.bfloat16()

    def layer(self, tp=8, *, prepare=True):
        layer = moe.KimiK3MoEHipMixin()
        layer.tp_size, layer.moe_hidden_size = tp, 8
        layer._eligible_for_fused_front = True
        layer._front_sizes, layer._front_w = (6, 2, 8), torch.empty(16, 8)
        layer._front_fp32 = False
        layer.topk = Mock(
            side_effect=lambda x, logits: NS(
                topk_ids=logits.int() + 257, topk_weights=logits.float() / 7
            )
        )
        layer.topk.topk_config.top_k = 2
        layer.shared_experts = NS(
            act_fn=lambda x: x,
            gate_up_proj=NS(weight=torch.empty(6, 8)),
            down_proj=NS(weight=torch.empty(8, 6)),
        )
        layer.experts = self.experts
        layer._row_tail = lambda latent, shared, n, prefix: (latent, shared)
        layer._build_row_sharded_front()
        self.assertTrue(layer._row_front_on)
        if prepare:
            layer._prepare_row_sdma()
        return layer

    def test_only_post_repack_hook_initializes_sdma(self):
        """Early shmem creation must not consume the KV budget during repacking."""
        platform = Mock()
        vision = Mock()
        vision.precompile_fused_rope.return_value = False
        vision.precompile_attention_backend.return_value = False
        self.use(patch.object(load_model_utils, "current_platform", platform))
        for mode in ("text", "language_only", "multimodal", "encoder_only", "off"):
            enabled = mode != "off"
            with (
                self.subTest(mode=mode),
                patch.object(kimi_k3, "_use_mori_sdma", enabled),
            ):
                self.votes.clear()
                self.handles.clear()
                platform.reset_mock()
                vision.reset_mock()
                layer = None if mode == "encoder_only" else self.layer(prepare=False)
                if layer is not None:
                    self.assertIsNone(layer._row_sdma)
                self.assertFalse(self.votes)
                body = kimi_k3.KimiK3LinearModel.__new__(kimi_k3.KimiK3LinearModel)
                torch.nn.Module.__init__(body)
                body.start_layer, body.end_layer = 1, 3
                body.layers = [None, NS(mlp=None), NS(mlp=layer), None]
                config = NS(
                    language_only=mode == "language_only",
                    encoder_only=mode == "encoder_only",
                    text_config=NS(),
                    vision_config=NS(),
                )
                with patch.multiple(
                    kimi_k3,
                    _is_hip=True,
                    _is_gfx942=True,
                    get_parallel=lambda: NS(pp_group=NS(is_last_rank=False)),
                    KimiK3LinearModel=Mock(return_value=body),
                    KimiK3VisionTower=Mock(return_value=vision),
                    KimiK3MultiModalProjector=Mock(),
                    LogitsProcessor=Mock(),
                ):
                    if mode in ("text", "off"):
                        model = kimi_k3.KimiK3LinearForCausalLM(config.text_config)
                    else:
                        model = kimi_k3.KimiK31ForConditionalGeneration(config)
                    self.assertFalse(self.votes)
                    self.assertFalse(self.handles)
                    load_model_utils.maybe_precompile_model_kernels_after_loading(
                        model, "cuda"
                    )
                self.assertEqual(
                    vision.precompile_fused_rope.called,
                    mode in ("multimodal", "encoder_only"),
                )
                if not enabled:
                    self.assertFalse(platform.mock_calls)
                if mode in ("encoder_only", "off"):
                    self.assertFalse(self.votes)
                    self.assertFalse(self.handles)
                else:
                    self.assertEqual(len(self.handles), 2)
                    layer._row_sdma.close()

    def forward(self, layer, *, fp8=False, rows=3):
        self.trace.clear()
        layer._aiter_row_quantizer = None
        if fp8:
            layer._aiter_row_quantizer = lambda x: (
                x.to(torch.float8_e4m3fnuz),
                x[:, 0].float() / 3,
            )
        x = (torch.arange(rows * 8) % 16).view(rows, 8).bfloat16()
        self.assertTrue(layer.shard_front(x, rows * 8 - 1))
        latent, shared = layer._forward_row_front(x)
        self.assertTrue(torch.equal(shared, x * 8))
        self.assertTrue(torch.equal(latent[:-1], (x[:-1] + 1) * 8))
        self.assertFalse(latent[-1].count_nonzero())
        full = x.repeat(8, 1)[:-1]
        self.assertTrue(torch.equal(self.routed.float(), full.float() + 1))
        self.assertTrue(torch.equal(self.top.topk_ids, full[:, :2].int() + 257))
        self.assertTrue(torch.equal(self.top.topk_weights, full[:, :2].float() / 7))
        if fp8:
            self.assertEqual(self.routed.dtype, torch.float8_e4m3fnuz)
            want = (full[:, 0].float() + 1) / 3
            self.assertTrue(torch.equal(self.scales.scale, want))
        else:
            self.assertIsNone(self.scales)

    def test_disabled_and_deterministic_leave_row_front_alone(self):
        self.forward(self.layer(prepare=False))
        self.assertEqual(self.trace.count("rs"), 2)
        self.assertIn(("rccl", 16), self.trace)
        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
            self.assertIsNone(self.layer()._row_sdma)
        self.assertIsNone(self.layer(tp=4)._row_sdma)
        self.assertFalse(self.votes)
        self.assertFalse(self.handles)

    def test_peer_or_local_jit_failure_precedes_uid(self):
        for peer in (False, True):
            sdma.create_sdma_front.cache_clear()
            self.peer_failed = peer
            self.api._ensure_shmem_module.side_effect = None if peer else OSError("JIT")
            with self.assertLogs(sdma.logger):
                self.assertIsNone(self.layer()._row_sdma)
        self.assertEqual(self.votes, [1, 2])
        self.assertFalse(self.trace)

    def test_uid_failure_broadcasts_sentinel_from_tp_root(self):
        self.tp.rank_in_group = 0
        self.api.shmem_get_unique_id.side_effect = OSError("UID")
        with self.assertLogs(sdma.logger):
            self.assertIsNone(self.layer()._row_sdma)
        self.assertEqual(self.trace, [("uid", None)])
        self.assertFalse(self.cpp.shmem_init_attr.called)

    def test_heap_and_native_probe_reject_before_construction(self):
        self.api.shmem_malloc.return_value = 0
        for raw in (None, "576MiB", "1.5G", "577MiB"):
            sdma.create_sdma_front.cache_clear()
            with temp_set_env(MORI_SHMEM_HEAP_SIZE=raw), self.assertLogs(sdma.logger):
                ops = sdma.create_sdma_front(
                    tp=self.tp, hidden=7168, latent=3584, top_k=16, debug=False
                )
            self.assertIsNone(ops)
            self.assertEqual(self.cpp.shmem_init_attr.called, raw == "577MiB")
        self.assertFalse(self.handles)

    def test_bad_self_test_and_capture_fall_back_without_changing_formats(self):
        self.corrupt = True
        with self.assertLogs(sdma.logger):
            self.forward(self.layer(), fp8=True)
        self.assertIn(("rccl", 14), self.trace)
        self.assertEqual(self.trace.count("rs"), 2)
        sdma.create_sdma_front.cache_clear()
        self.corrupt = False
        layer = self.layer()
        with patch.object(moe, "_eager_side_stream", return_value=None):
            self.forward(layer)
            self.assertIn(("rccl", 16), self.trace)
            self.assertEqual(self.trace.count("rs"), 2)

    def test_self_test_timeout_aborts_startup(self):
        clock = NS(monotonic=lambda: 61 if self.wait_started.is_set() else 0)
        with (
            patch.object(sdma, "time", clock),
            self.assertRaisesRegex(RuntimeError, "timed out"),
        ):
            self.layer()

    def test_schedule_formats_and_independent_capacity_fallback(self):
        layer = self.layer()
        with self.assertLogs(sdma.logger, "INFO") as logs:
            for fp8 in (True, False):
                self.forward(layer, fp8=fp8)
                order = [
                    ("rccl", 8),
                    "front",
                    "gather",
                    "event",
                    "gate",
                    "down",
                    "wait gather",
                    "put",
                    "experts",
                    "wait rs",
                    "rs",
                ]
                self.assertEqual([op for op in self.trace if op in order], order)
        self.assertEqual(len(logs.output), 1)
        self.forward(layer, fp8=True, rows=2049)
        self.assertIn("gather", self.trace)
        self.assertEqual(self.trace.count("rs"), 2)
        self.forward(layer, rows=2049)
        self.assertIn(("rccl", 16), self.trace)
        self.assertNotIn("gather", self.trace)

    def test_debug_rejects_corruption_on_any_receiver(self):
        self.use(envs.SGLANG_DEBUG_ROCM_K3_MORI_SDMA_RS.override(True))
        layer = self.layer()
        self.forward(layer)
        self.assertEqual(self.trace.count("reference"), 1)
        for self.corrupt, self.peer_failed in ((True, False), (False, True)):
            with self.assertRaisesRegex(RuntimeError, "disagrees with RCCL"):
                self.forward(layer)

    def test_close_drops_both_handles_while_layers_still_reference_front(self):
        layers = [self.layer(), self.layer()]
        self.assertEqual(len(self.handles), 2)
        self.exits[0]()
        self.assertTrue(all(ref() is None for ref in self.handles))
        layers[0]._row_sdma.close()


if __name__ == "__main__":
    unittest.main()
