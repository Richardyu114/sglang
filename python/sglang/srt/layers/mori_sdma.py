# SPDX-License-Identifier: Apache-2.0
"""Single-host Kimi-K3 TP8 SDMA collectives. Tested on MI325X only."""

from __future__ import annotations

import atexit
import inspect
import logging
import os
import re
import threading
import time
from functools import cache

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import reduce_scatter_single

logger = logging.getLogger(__name__)
_ROWS = 2048  # Per rank for a 16384-token TP8 chunk.
_first_use = True


class _Transfer:
    def __init__(self, handle, *, size, device, gather):
        self.handle, self.size, self.gather = handle, size, gather
        self.debug_group = None
        self.buffer = handle.get_output_transit_buffer(
            dtype=torch.bfloat16, device=device
        )
        if self.buffer.nbytes < (8 * size if gather else size):
            raise ValueError("short MORI receive buffer")
        self.pending = None
        self.testing = True

    def fits(self, block):
        bands = 1 if self.gather else 8
        return (
            block.ndim == 2
            and block.dtype == torch.bfloat16
            and 0 < block.nbytes <= self.size
            and block.shape[0] % bands == 0
            and block.nbytes % (4 * bands) == 0
        )

    def start(self, block, stream):
        global _first_use
        if self.pending or not block.is_contiguous() or not self.fits(block):
            raise RuntimeError("invalid or overlapping SDMA transfer")
        # All2all counts uint32 words per destination. Gather counts input elements.
        count = block.numel() if self.gather else block.nbytes // (4 * 8)
        self.pending = block, stream
        self.handle.start_async(block, self.buffer, count, stream=stream)
        if _first_use and not self.testing:
            _first_use = False
            logger.info("MORI SDMA first use: %s", type(self.handle).__name__)

    def finish(self, out=None):
        block, stream = self.pending
        self.pending = None
        if self.gather:
            # capturing=True leaves the device wait on the issuing stream.
            self.handle.wait_async(stream=stream, capturing=True)
            return self.buffer[: 8 * block.numel()].view(-1, block.shape[1])
        # All2all synchronizes the host. Submit the routed experts first.
        self.handle.wait_async(stream=stream)
        with torch.cuda.stream(stream):
            bands = self.buffer[: block.numel()].view(8, *out.shape)
            out.copy_(bands.sum(dim=0, dtype=torch.float32))
            if self.debug_group is not None and not self.testing:
                self._check(block, bands, out)

    def _check(self, block, bands, out):
        reference = torch.empty_like(out)
        reduce_scatter_single(reference, block, group=self.debug_group)
        # Seven bf16 additions and one cast: gamma(8) = (8/256)/(1-8/256).
        bound = bands.abs().sum(dim=0, dtype=torch.float32) / 31
        delta = (reference.float() - out.float()).abs()
        bad = (~torch.isfinite(delta) | (delta > bound)).any().int()
        dist.all_reduce(bad, op=dist.ReduceOp.MAX, group=self.debug_group)
        if bad.item():
            raise RuntimeError("MORI SDMA shared reduce-scatter disagrees with RCCL")


class SdmaFront(msgspec.Struct, frozen=True):
    packed: _Transfer
    shared: _Transfer

    def close(self):
        """Release both native handles before any external shmem_finalize."""
        if self.shared.handle is None:
            return
        try:
            torch.cuda.synchronize(self.shared.buffer.device)
        finally:
            for op in (self.shared, self.packed):
                op.pending = op.buffer = op.handle = None
            create_sdma_front.cache_clear()


class _Unavailable(ValueError):
    pass


def _stage(group, action):
    """Vote on local failures before any peer enters the next collective."""
    value = reason = None
    status = 2
    try:
        value = action()
    except Exception as exc:
        reason = str(exc)
        status = 0 if isinstance(exc, TimeoutError) else 1
    flag = torch.tensor([status], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    result = flag.item()
    if result == 0:
        raise RuntimeError("MORI SDMA self-test timed out. Restart without SDMA.")
    if result == 1:
        raise _Unavailable(reason or "another rank failed")
    return value


def _heap_size(required):
    mode = os.environ.get("MORI_SHMEM_MODE", "static_heap")
    if mode not in ("static_heap", "STATIC_HEAP"):
        raise _Unavailable("SDMA requires a static shmem heap")
    raw = os.environ.get("MORI_SHMEM_HEAP_SIZE", "")
    # Accept only suffixes understood by MORI's ParseSizeString.
    match = re.fullmatch(r"([0-9]+)([KMG](?:B|b|iB)?|[kmg](?:b|ib)?)?", raw)
    if not match:
        raise _Unavailable(f"set MORI_SHMEM_HEAP_SIZE (>= {required} bytes)")
    heap = int(match[1]) * 1024 ** "BKMG".index((match[2] or "B")[0].upper())
    if not required <= heap < 2**64:
        raise _Unavailable(f"MORI_SHMEM_HEAP_SIZE={raw}, need >= {required} bytes")
    return heap


def _load(device, heap):
    import mori
    from mori import cpp
    from mori.ccl import All2allSdma, AllgatherSdma, collective
    from mori.shmem import api

    if not mori.__file__ or not mori.__version__ or mori.__version__ == "unknown":
        raise ValueError("missing MORI version")
    if device.index in api._shmem_module_loaded_gpus:
        raise RuntimeError("MORI shmem already owned")
    if torch.cuda.mem_get_info(device)[0] < heap:
        raise MemoryError("insufficient free memory for MORI heap")
    for cls in (AllgatherSdma, All2allSdma):
        inspect.signature(cls.start_async).bind(None, None, None, 2, stream=None)
        inspect.signature(cls.get_output_transit_buffer).bind(
            None, dtype=torch.bfloat16, device=device
        )
    inspect.signature(AllgatherSdma.wait_async).bind(None, stream=None, capturing=True)
    inspect.signature(All2allSdma.wait_async).bind(None, stream=None)
    if not callable(cpp.AllgatherSdmaHandle) or not callable(cpp.All2allSdmaHandle):
        raise ImportError("missing MORI CCL bindings")
    api._ensure_shmem_module()
    return mori, api, cpp, collective, AllgatherSdma, All2allSdma


def _bootstrap(tp, heap, reserve):
    group, rank = tp.cpu_group, tp.rank_in_group
    mori, api, cpp, ccl, gather, scatter = _stage(group, lambda: _load(tp.device, heap))
    # The root must still broadcast a sentinel if UID creation fails.
    uid = [None]
    if rank == 0:
        try:
            uid[0] = bytes(api.shmem_get_unique_id())
        except Exception as exc:
            logger.warning("MORI UID generation failed: %s", exc)
    dist.broadcast_object_list(uid, src=tp.ranks[0], group=group)
    if not uid[0]:
        raise _Unavailable("TP root failed to create a UID")

    def initialize():
        if cpp.shmem_init_attr(api.MORI_SHMEM_INIT_WITH_UNIQUEID, rank, 8, uid[0]):
            raise RuntimeError("shmem initialization failed")
        if api.shmem_mype() != rank or api.shmem_npes() != 8:
            raise RuntimeError("shmem rank mismatch")
        ccl._ensure_ccl_jit()
        for kind in ("AllGather", "All2all"):
            for phase in ("Put", "Wait"):
                ccl._get_ccl_func(f"OneShot{kind}SdmaAsync{phase}Kernel_u32")
        # Static suballocation is local. The handle constructors exchange pointers.
        probe = api.shmem_malloc(reserve)
        if not probe:
            raise MemoryError("insufficient contiguous MORI heap")
        api.shmem_free(probe)

    _stage(group, initialize)
    return mori, gather, scatter


def _self_test(tp, op, timeout=60):
    ready, run = threading.Event(), threading.Event()
    error, approved = None, False

    def worker():
        nonlocal error
        try:
            with (
                torch.cuda.device(tp.device),
                torch.cuda.stream(torch.cuda.Stream(device=tp.device)),
            ):
                stream = torch.cuda.current_stream()
                rank = tp.rank_in_group
                peers = torch.arange(8, dtype=torch.float32, device=tp.device)
                # Each sender r puts r+1+2*p in destination p's band.
                data = rank + 1 + (peers[:1] if op.gather else 2 * peers)
                block = data.bfloat16()[:, None].expand(-1, 256).contiguous()
                expected = peers[:, None] + 1 + (0 if op.gather else 2 * rank)
                out = torch.empty_like(block[:1])
                stream.synchronize()
                ready.set()
                run.wait()
                if not approved:
                    return
                op.start(block, stream)
                op.finish(out)
                if not (op.buffer[: 8 * 256].view(8, -1) == expected).all().item():
                    raise ValueError("incorrect SDMA transit data")
                if not op.gather and not (out == expected.sum()).all().item():
                    raise ValueError("incorrect SDMA reduced band")
        except Exception as exc:
            error = exc
        finally:
            ready.set()

    thread = threading.Thread(target=worker, daemon=True)

    def prepare():
        thread.start()
        if not ready.wait(timeout):
            raise TimeoutError
        if error:
            raise error

    def verify():
        thread.join(timeout)
        if thread.is_alive() or time.monotonic() >= deadline:
            raise TimeoutError
        if error:
            raise error

    try:
        _stage(tp.cpu_group, prepare)
        deadline = time.monotonic() + timeout
        approved = True
    finally:
        run.set()
    _stage(tp.cpu_group, verify)
    op.testing = False


@cache
def create_sdma_front(*, tp, hidden, latent, top_k, debug):
    """One pair per TP group and shape, shared by sequential MoE layers."""
    if os.environ.get("MORI_ENABLE_SDMA") != "1":
        logger.warning("MORI SDMA disabled, set MORI_ENABLE_SDMA=1 before launch")
        return None
    packed = _ROWS * (2 * latent + 8 * top_k)
    shared = _ROWS * 8 * hidden * 2
    # All buffers are 256-byte aligned. Flags and generation take three slots.
    reserve = 9 * packed + 2 * shared + 3 * 256

    def build(cls, size, gather):
        def construct():
            handle = cls(
                tp.rank_in_group,
                8,
                input_buffer_size=size,
                output_buffer_size=8 * size if gather else size,
                copy_output_to_user=False,
            )
            op = _Transfer(handle, size=size, device=tp.device, gather=gather)
            if debug and not gather:
                op.debug_group = tp.device_group
            return op

        op = _stage(tp.cpu_group, construct)
        _self_test(tp, op)
        return op

    try:
        heap = _heap_size(reserve + 256 + 1024)
        mori, gather, scatter = _bootstrap(tp, heap, reserve)
        ops = SdmaFront(build(gather, packed, True), build(scatter, shared, False))
    except _Unavailable as exc:
        logger.warning("MORI SDMA disabled, using RCCL: %s", exc)
        return None
    atexit.register(ops.close)
    logger.info(
        "MORI SDMA enabled module=%s version=%s TP=8 heap_bytes=%d",
        mori.__file__,
        mori.__version__,
        heap,
    )
    return ops
