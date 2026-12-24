#!/usr/bin/env bash
# Launch Kimi-K3.1-Pro on 8 x MI325X (gfx942) with SGLang + AITER: all 93 layers
# at TP8 with W4A8 experts. The checkpoint is about 1454 GiB, so it needs the
# 8 GPUs of a node.
#
# All settings are environment variables:
#   GPUS         the 8 HIP devices, in torch/HIP order (default 0,1,2,3,4,5,6,7)
#   MODEL_PATH   checkpoint directory (default /models/Kimi-K3.1-Pro)
#   PORT         HTTP port (default 30000)
#   LOG_DIR      where the server log goes (default: logs/ next to this script)
#   EXTRA_ARGS   extra sglang serve arguments, appended verbatim
#   DFLASH       1 (the default) decodes with DFLASH speculation, 0 without it
#   DRAFT_MODEL_PATH
#                the DFLASH draft's checkpoint directory
#                (default /models/Kimi-K3.1-Dflash2-Preview)
#   PREFILL_DECODE_INTERVAL
#                decode steps between two prefill batches (default 5, or 16 with DFLASH=0)
#   SGLANG_ADMIN_API_KEY
#                the server's admin key (default kimi-k31-admin); see where it is set
#   AITER_USE_PYHIP_A8W4_MOE
#                which AITER backend runs the W4A8 experts: 1 (the default here) pyhip,
#                with the config per call size from pyhip's tuned table; 0 AITER's own
#                kernels, which its tuned CSV picks per call size (two FlyDSL stages or
#                the assembly kernel)
set -euo pipefail

GPUS=${GPUS:-0,1,2,3,4,5,6,7}
MODEL_PATH=${MODEL_PATH:-/models/Kimi-K3.1-Pro}
PORT=${PORT:-30000}
LOG_DIR=${LOG_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/logs}
EXTRA_ARGS=${EXTRA_ARGS:-}
DFLASH=${DFLASH:-1}
DRAFT_MODEL_PATH=${DRAFT_MODEL_PATH:-/models/Kimi-K3.1-Dflash2-Preview}

num_gpus=$(awk -F, '{print NF}' <<<"${GPUS}")
if [ "${num_gpus}" != 8 ]; then
  echo "GPUS=${GPUS} lists ${num_gpus} devices, TP8 needs 8" >&2
  exit 1
fi

# sglang and aiter are editable installs behind an import hook, so a clone folder
# of the same name in the current directory would be imported in their place.
for pkg in sglang aiter; do
  if [ -d "${pkg}" ] && [ ! -f "${pkg}/__init__.py" ]; then
    echo "run this from a directory that has no ${pkg}/ folder, not from $(pwd)" >&2
    exit 1
  fi
done

export HIP_VISIBLE_DEVICES=${GPUS}
export SGLANG_USE_AITER=1
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.95
# GiB per GPU that torch may not take; the threshold above counts from this limit.
# Without it the indexer's row split aborts the server under concurrent long prompts.
export SGLANG_ROCM_RUNTIME_RESERVE_GB=10
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
export HSA_USERPTR_FOR_PAGED_MEM=0
export SGLANG_AITER_K3_OPT=1
# Prefill batches of 4096 rows or more, as in the recipe: the MoE front runs on this
# rank's 1/8 of the rows, and the MoE output stays on them until the next layer's
# attention has read it. Set either to 0 to compare without it.
export SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT=${SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT:-1}
export SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM=${SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM:-1}
# Sparse attention of the DSA prefill: 1 runs AITER's FlyDSL kernel, 0 SGLang's Triton
# kernel. SGLang's default is 0.
export SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL=${SGLANG_USE_AITER_FLYDSL_SPARSE_MLA_PREFILL:-1}
# DFLASH: a decode step verifies a block of 5 tokens per request. The ring holds one
# attention window of draft KV per request; SGLang's default for it is 0, and the draft
# then takes a row for every token of the KV cache.
# --enable-linear-replayssm-spec takes the KDA state back to the last accepted token by
# replaying the accepted tokens' inputs, instead of keeping a whole state per verified
# token (about 13 GB per GPU at 50 requests).
# --linear-replayssm-cache-len is the length of that record in tokens: a power of two
# that holds the block. The default of 16 takes 1.4 GB more per GPU.
# A step gives about 3 tokens per request, so 5 steps between two prefill batches keep
# the pace that the recipe's 16 have without DFLASH.
decode_interval=16
mem_fraction=0.90
spec_args=()
if [ "${DFLASH}" != 0 ]; then
  decode_interval=5
  mem_fraction=0.905
  export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=${SGLANG_ENABLE_DFLASH_DRAFT_KV_RING:-1}
  spec_args=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "${DRAFT_MODEL_PATH}"
    --speculative-dflash-block-size 5
    --speculative-draft-kv-cache-dtype fp8_e4m3
    --speculative-draft-attention-backend triton
    --enable-linear-replayssm-spec
    --linear-replayssm-cache-len 8
    --speculative-use-block-verification
  )
fi
# MXFP4 weights x FP8 activations: the MXFP8 values, held as E4M3 FNUZ on gfx942.
# Needs AITER's gfx942 A8W4 kernels (MI325X only); otherwise the experts run as A16W4.
export AITER_SITUV2_A8W4=1
# AITER's default is 0. It lays the weights out for one backend at load, so this
# is a choice per server start, not per call. The spellings are the ones it reads.
export AITER_USE_PYHIP_A8W4_MOE=${AITER_USE_PYHIP_A8W4_MOE:-1}
case "${AITER_USE_PYHIP_A8W4_MOE}" in
  1 | true | True | yes | YES) moe_tag=a8w4-pyhip ;;
  *) moe_tag=a8w4-aiter ;;
esac

# A server without an admin key refuses /start_profile and /stop_profile, so the
# launcher always sets one: the same server takes the tests and the profiler.
# With a key, /flush_cache asks for it too. The server reads this variable, and so
# do SGLang's clients (sglang.benchmark.serving, sglang.profiler) and utils/. The
# default is not a secret: export your own where others can reach the port.
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-kimi-k31-admin}

mkdir -p "${LOG_DIR}"
log_file=${LOG_DIR}/server_tp8_${moe_tag}_$(date +%Y%m%d_%H%M%S).log
echo "server log: ${log_file}"

# 50 running requests is what the 150 KDA state slots allow, at 3 slots per request;
# SGLang caps a larger --max-running-requests to that.
# --mem-fraction-static is 0.905 with DFLASH and 0.90 without it: a KV cache of 1.09 M and
# 1.22 M tokens, both enough for 8 requests of 128K input and 2K output tokens at once.
# The guide's memory budget has both.
# --page-size 64 and --hybrid-cache-checkpoints-level 2 are what SGLang uses for this
# model without the flags; they are spelled out because the prefix cache follows from
# them. A cached prefix is a multiple of 64 tokens. Level 2 keeps a KDA state only where
# a request ends and where a later request leaves the path of an earlier one, so a
# prefix shared by several requests is reused from the third of them on; level 3 also
# keeps one at every prefill chunk and decode tracking boundary.
# --linear-attn-prefill-backend and --linear-attn-decode-backend are placeholders: triton
# is what SGLang takes without them, and on gfx942 that backend runs AITER's FlashKDA for
# prefill and the fused HIP kernel for decode. Switch them here when the KDA prefill or
# decode kernels move to another backend.
# --mamba-ssm-dtype float32 is also what SGLang takes without the flag. Both of those
# kernels take an FP32 KDA state only; with bfloat16 the state pool halves, but prefill
# falls back to chunk_kda and decode to the unfused kernels, which are slower.
# shellcheck disable=SC2086
sglang serve \
  --trust-remote-code \
  --model-path "${MODEL_PATH}" \
  --tp-size 8 \
  --mem-fraction-static "${mem_fraction}" \
  --chunked-prefill-size 16384 \
  --page-size 64 \
  --max-running-requests 50 \
  --cuda-graph-max-bs-decode 50 \
  --schedule-policy lpm \
  --prefill-decode-interval "${PREFILL_DECODE_INTERVAL:-${decode_interval}}" \
  --max-mamba-cache-size 150 \
  --mamba-radix-cache-strategy extra_buffer_lazy \
  --hybrid-cache-checkpoints-level 2 \
  --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend triton \
  --mamba-ssm-dtype float32 \
  --weight-loader-prefetch-checkpoints \
  --model-loader-extra-config '{"enable_multithread_load": true}' \
  --reasoning-parser kimi_k3 \
  --tool-call-parser kimi_k3 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  "${spec_args[@]}" \
  ${EXTRA_ARGS} 2>&1 | tee "${log_file}"
