#!/usr/bin/env bash
# Performance sweep of the running Kimi-K3.1-Pro server with SGLang's own
# benchmark, "python3 -m sglang.benchmark.serving":
#   ISL {32K, 64K, 128K} x OSL {512, 1K, 2K} x cache hit {0, 30, 60, 90}% = 36 groups,
#   each 64 requests at concurrency 8.
# Reference lines, not final: TPOT mean <= 50 ms and TPOT P90 <= 70 ms.
#
#   ./run_perf.sh                                                 all 36 groups
#   ISL_LIST=32768 OSL_LIST=512 CACHE_LIST="0 90" ./run_perf.sh   a subset
#   OUT=logs/perf/<time> ./run_perf.sh                            continue: finished groups are skipped
#
# Use the python3 of the server: the benchmark is part of the sglang package.
# Result: $OUT/summary.csv, one row per group, written and printed at the end by
# summary_csv.py ("python3 summary_csv.py $OUT" shows the groups finished so far).
# The benchmark's result and output of every run are in $OUT/bench/.
#
# Prompts  Real requests (SWE-bench Lite): a GitHub issue of Django, source files
#          of the repository and the instruction to write a patch. They are
#          downloaded once to logs/perf/ (16 MB). At the start of every run
#          prepare_dataset.py lays out the prompts of that run, ISL tokens each
#          (seconds), so other ISL or cache values need no preparation by hand.
#          The requests of a group share their first cache% x ISL tokens, files
#          of the repository, and go on with their own issue and the files
#          retrieved for it, so the shared part is all the server can take from
#          its cache. Every request generates exactly OSL tokens, with the model
#          card's sampling settings.
# Warmup   Before the groups of an ISL: WARMUP requests of that length with 16
#          output tokens, not counted.
# Cache    A group starts with an empty cache: its first benchmark run flushes
#          it. For cache > 0 that run is two requests with the group's shared
#          part, one after the other (16 output tokens, not counted). It takes
#          two: the server keeps a KDA state checkpoint only where a request
#          ends and where a later request leaves the path of an earlier one.
#          The first request puts the shared part into the cache, the second
#          leaves the checkpoint at the end of the shared part, and every
#          measured request resumes from it.
# Check    The server logs a Triton kernel that takes a second or more to compile
#          after it is ready; such a compile stalls the requests in flight. With
#          the server's log at hand (SERVER_LOG), a group that saw one is listed
#          at the end and in $OUT/late_compiles.txt: its numbers include the stall.
set -euo pipefail
cd "$(dirname "$0")"

ISL_LIST=${ISL_LIST:-"32768 65536 131072"}      # input tokens of a request
OSL_LIST=${OSL_LIST:-"512 1024 2048"}           # output tokens of a request
CACHE_LIST=${CACHE_LIST:-"0 30 60 90"}          # target cache hit, in % of the input
REQUESTS=${REQUESTS:-64}                        # measured requests of a group
CONCURRENCY=${CONCURRENCY:-8}
WARMUP=${WARMUP:-4}                             # warmup requests of an ISL, 0 for none
OUT=${OUT:-logs/perf/$(date +%Y%m%d_%H%M%S)}
BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
MODEL_PATH=${MODEL_PATH:-/models/Kimi-K3.1-Pro} # its tokenizer cuts and counts the prompts
# The log of the running server: the newest one of launch_tp8_server.sh, if it is here.
SERVER_LOG=${SERVER_LOG:-$(ls -t logs/server_tp8_*.log 2> /dev/null | head -n 1 || true)}
# --flush-cache sends this key; the default is the one of launch_tp8_server.sh.
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-kimi-k31-admin}
# The model card's sampling settings; the usage chunk carries the server's token counts.
REQUEST_BODY='{"temperature": 1.0, "top_p": 0.95, "reasoning_effort": "max",
  "stream_options": {"include_usage": true}}'

log() { echo "[$(date +%H:%M:%S)] $*"; }

# bench <name> <prompt file> <output tokens> <requests> <concurrency> [--flush-cache]
# One benchmark run. $OUT/bench/<name>.jsonl is its result, kept only when all
# requests completed; <name>.log is its output.
bench() {
  local name=$1 prompts=$2 osl=$3 requests=$4 concurrency=$5
  local result=$OUT/bench/$name.jsonl output=$OUT/bench/$name.log
  shift 5
  rm -f "$result" # the benchmark appends to it
  # --sharegpt-output-len is the output length of every request, whatever the dataset.
  if ! python3 -u -m sglang.benchmark.serving \
    --backend sglang-oai-chat \
    --base-url "$BASE_URL" \
    --tokenizer "$MODEL_PATH" \
    --dataset-name openai \
    --dataset-path "$OUT/prompts/$prompts.jsonl" \
    --num-prompts "$requests" \
    --max-concurrency "$concurrency" \
    --sharegpt-output-len "$osl" \
    --extra-request-body "$REQUEST_BODY" \
    --warmup-requests 0 \
    --cache-report \
    --disable-tqdm \
    --output-file "$result" \
    "$@" > "$output" 2>&1; then
    tail -n 1 "$output" >&2 # the error that stopped it
  elif grep -qs "\"completed\": $requests," "$result"; then
    return # the benchmark also exits with 0 when requests failed, hence the count
  fi
  rm -f "$result"
  echo "$name: the benchmark failed or not all $requests requests completed, see $output" >&2
  exit 1
}

# late_compiles: lines of the server log about a Triton kernel compiled after it was
# ready, one per rank and kernel (srt/utils/triton_load_watch.py).
late_compiles() {
  if [ -f "$SERVER_LOG" ]; then
    grep -c "to compile after serving started" "$SERVER_LOG" || true
  else
    echo 0
  fi
}

mkdir -p "$OUT/bench"
if [ -f "$SERVER_LOG" ]; then
  log "server log: $SERVER_LOG"
else
  log "no server log here: kernels compiled while a group runs go unnoticed"
fi
log "laying out the prompts of this run"
# shellcheck disable=SC2086
python3 prepare_dataset.py \
  --model-path "$MODEL_PATH" \
  --isl $ISL_LIST \
  --cache $CACHE_LIST \
  --requests "$REQUESTS" \
  --warmup "$WARMUP" \
  --out "$OUT/prompts"

for isl in $ISL_LIST; do
  # Warmup, once per ISL: an empty cache, then WARMUP requests of that length.
  if [ "$WARMUP" -gt 0 ]; then
    log "ISL $isl: warmup"
    bench "warmup_isl$isl" "isl${isl}_warmup" 16 "$WARMUP" "$CONCURRENCY" --flush-cache
  fi
  for osl in $OSL_LIST; do
    for cache in $CACHE_LIST; do
      group=isl${isl}_osl${osl}_cache${cache}
      prompts=isl${isl}_cache${cache}
      if [ -f "$OUT/bench/$group.jsonl" ]; then
        continue # finished in an earlier run with this OUT
      fi
      log "$group"
      if [ "$cache" = 0 ]; then
        # Cache 0: an empty cache, then the measured requests.
        compiled_before=$(late_compiles)
        bench "$group" "$prompts" "$osl" "$REQUESTS" "$CONCURRENCY" --flush-cache
      else
        # Cache > 0, fill: an empty cache, then two requests with the group's shared
        # part, one after the other; they leave its KV cache and a KDA state at its end.
        bench "prime_$group" "${prompts}_prime" 16 2 1 --flush-cache
        # Cache > 0, measure: no flush, every request takes the shared part from the cache.
        compiled_before=$(late_compiles)
        bench "$group" "$prompts" "$osl" "$REQUESTS" "$CONCURRENCY"
      fi
      compiled=$(($(late_compiles) - compiled_before))
      if [ "$compiled" -gt 0 ]; then
        echo "$group: $compiled log lines" >> "$OUT/late_compiles.txt"
      fi
    done
  done
done

rm -rf "$OUT/prompts"
python3 summary_csv.py "$OUT"
log "done: $OUT/summary.csv"
if [ -f "$OUT/late_compiles.txt" ]; then
  log "the server compiled kernels while these groups ran (grep 'to compile after serving started' $SERVER_LOG):"
  cat "$OUT/late_compiles.txt"
fi
