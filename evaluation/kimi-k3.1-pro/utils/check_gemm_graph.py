#!/usr/bin/env python3
"""The gfx942 BF16 GEMM rows for Kimi-K3.1-Pro at TP8, called eagerly and replayed
from a CUDA graph, against torch. The rows are in SGLang's
python/sglang/srt/models/kimi_k3_amd/kimi_k31_bf16_tuned_gemm.csv.

    SGLANG_USE_AITER=1 HIP_VISIBLE_DEVICES=0 python3 utils/check_gemm_graph.py

Decode replays a CUDA graph, so a kernel that is launched outside the captured stream
would run once at capture and leave its output stale at every replay. Each case is
captured once and replayed on three new inputs. The batch sizes are 1 to 8 and the
larger ones a decode graph is captured for; a shape is checked up to the largest batch
its rows serve. Columns: the library AITER picked, and the largest difference to torch
relative to the largest value (one BF16 step near the largest value is 7.8e-3).
"""

import torch

from sglang.srt.models.kimi_k3_amd.env_defaults import apply_kimi_k31_rocm_env_defaults
from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

# before the first AITER GEMM lookup, as in a server: the model's rows are added to
# AITER's table when the arguments are resolved, the other in-tree tables at model load
apply_kimi_k31_rocm_env_defaults()
print("in-tree tables:", install_aiter_tuned_tables())

from aiter.tuned_gemm import get_GEMM_A16W16_tuned_config, tgemm  # noqa: E402

# weight [N, K]: the largest batch its rows serve
SHAPES = {
    (7168, 3584): 16,
    (7168, 1536): 16,
    (2112, 7168): 8,
    (2304, 1536): 64,
    (4096, 1536): 32,
}
BATCH_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 40, 48, 50, 64)
BF16 = str(torch.bfloat16)
LIMIT = 1e-2


def rel_diff(out: torch.Tensor, ref: torch.Tensor) -> float:
    return float((out.float() - ref.float()).abs().max() / ref.float().abs().max())


def main() -> int:
    torch.manual_seed(0)
    failures = 0
    print("| N | K | M | library | kernel | eager | graph replay | |")
    print("|---:|---:|---:|:---|:---|---:|---:|:---|")
    for (n, k), largest in SHAPES.items():
        weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02
        for m in BATCH_SIZES:
            if m > largest:
                break
            config = get_GEMM_A16W16_tuned_config(m, n, k, False, BF16, BF16)
            library = "default" if config is None else config["libtype"]
            kernel = "" if config is None else str(config.get("kernelName", ""))
            x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
            eager = rel_diff(
                tgemm.mm(x, weight, None, otype=x.dtype),
                torch.nn.functional.linear(x, weight),
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = tgemm.mm(x, weight, None, otype=x.dtype)
            replay = 0.0
            for _ in range(3):
                x.copy_(torch.randn_like(x))
                graph.replay()
                replay = max(
                    replay, rel_diff(out, torch.nn.functional.linear(x, weight))
                )
            ok = library == "opus" and eager < LIMIT and replay < LIMIT
            failures += not ok
            print(
                f"| {n} | {k} | {m} | {library} | {kernel} | {eager:.1e} | {replay:.1e} "
                f"| {'PASS' if ok else 'FAIL'} |",
                flush=True,
            )
    print("RESULT:", "PASS" if not failures else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
