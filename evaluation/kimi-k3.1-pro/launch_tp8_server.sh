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
#   EXTRA_ARGS   extra sglang.launch_server arguments, appended verbatim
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
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
export HSA_USERPTR_FOR_PAGED_MEM=0
export SGLANG_AITER_K3_OPT=1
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

mkdir -p "${LOG_DIR}"
log_file=${LOG_DIR}/server_tp8_${moe_tag}_$(date +%Y%m%d_%H%M%S).log
echo "server log: ${log_file}"

# 50 running requests is what the 150 KDA state slots allow, at 3 slots per request;
# SGLang caps a larger --max-running-requests to that.
# shellcheck disable=SC2086
python3 -m sglang.launch_server \
  --trust-remote-code \
  --model-path "${MODEL_PATH}" \
  --tp-size 8 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 16384 \
  --max-running-requests 50 \
  --cuda-graph-max-bs-decode 50 \
  --schedule-policy lpm \
  --prefill-decode-interval 16 \
  --max-mamba-cache-size 150 \
  --mamba-radix-cache-strategy extra_buffer_lazy \
  --weight-loader-prefetch-checkpoints \
  --model-loader-extra-config '{"enable_multithread_load": true}' \
  --reasoning-parser kimi_k3 \
  --tool-call-parser kimi_k3 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  ${EXTRA_ARGS} 2>&1 | tee "${log_file}"
