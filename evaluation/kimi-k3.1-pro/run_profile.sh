#!/usr/bin/env bash
# Torch profiler traces of the running Kimi-K3.1-Pro server, taken with SGLang's
# own benchmark, "python3 -m sglang.benchmark.serving --profile": 4 warmup
# requests, a cache flush, then 4 profiled requests of 32K input and 16 output
# tokens at concurrency 2. Every prompt is different, so the cache hit is 0%.
#
#   ./run_profile.sh
#   ISL=131072 OSL=64 REQUESTS=8 CONCURRENCY=8 WARMUP=8 ./run_profile.sh
#   ./run_profile.sh --profile-activities GPU    further arguments go to the benchmark
#
# Use the python3 of the server: the benchmark is part of the sglang package.
# The server writes the traces itself, one per TP rank, below $OUT/traces, so it
# has to see that path (same container, or the same mount). Open a trace in
# https://ui.perfetto.dev.
# The prompts are those of run_perf.sh without a shared part: real requests
# (SWE-bench Lite), each a GitHub issue of Django with source files of the
# repository, laid out to ISL tokens by prepare_dataset.py and sent to
# /v1/chat/completions with the model card's sampling settings.
set -euo pipefail
cd "$(dirname "$0")"

ISL=${ISL:-32768}                               # input tokens of a request
OSL=${OSL:-16}                                  # output tokens of a request
REQUESTS=${REQUESTS:-4}                         # profiled requests
CONCURRENCY=${CONCURRENCY:-2}
WARMUP=${WARMUP:-4}                             # warmup requests, not profiled
OUT=${OUT:-logs/profile/$(date +%Y%m%d_%H%M%S)}
BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
MODEL_PATH=${MODEL_PATH:-/models/Kimi-K3.1-Pro} # its tokenizer cuts the prompts
# The server starts and stops its profiler only for a caller with its admin key;
# the default is the one of launch_tp8_server.sh.
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-kimi-k31-admin}
# The model card's sampling settings; the usage chunk carries the server's token counts.
REQUEST_BODY='{"temperature": 1.0, "top_p": 0.95, "reasoning_effort": "max",
  "stream_options": {"include_usage": true}}'

python3 prepare_dataset.py \
  --model-path "$MODEL_PATH" \
  --isl "$ISL" \
  --cache 0 \
  --requests "$REQUESTS" \
  --warmup 0 \
  --out "$OUT/prompts"
# The benchmark leaves the profiler on when it is interrupted or fails.
trap 'curl -s -o /dev/null -X POST "$BASE_URL/stop_profile" \
  -H "Authorization: Bearer $SGLANG_ADMIN_API_KEY" || true' EXIT
# --sharegpt-output-len is the output length of every request, whatever the dataset.
python3 -u -m sglang.benchmark.serving \
  --backend sglang-oai-chat \
  --base-url "$BASE_URL" \
  --tokenizer "$MODEL_PATH" \
  --dataset-name openai \
  --dataset-path "$OUT/prompts/isl${ISL}_cache0.jsonl" \
  --sharegpt-output-len "$OSL" \
  --extra-request-body "$REQUEST_BODY" \
  --num-prompts "$REQUESTS" \
  --max-concurrency "$CONCURRENCY" \
  --warmup-requests "$WARMUP" \
  --flush-cache \
  --cache-report \
  --profile \
  --profile-output-dir "$OUT/traces" \
  --profile-prefix "isl${ISL}_osl${OSL}_conc${CONCURRENCY}" \
  --output-file "$OUT/bench.jsonl" \
  "$@"
trap - EXIT

# The benchmark goes on without a profile when the server does not start one.
ls -lh "$OUT"/traces/*/*.trace.json.gz 2> /dev/null || {
  echo "no trace under $OUT/traces: the server must have been launched with an admin" \
    "key, the one in SGLANG_ADMIN_API_KEY here, and must see this path" >&2
  exit 1
}
