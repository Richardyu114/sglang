#!/usr/bin/env bash
# DeepSWE v1.1 score of the running server, through EvalScope: 113 repository tasks.
# EvalScope hands each task to Pier, which starts the task's container, lets
# mini-swe-agent work in it against the server, and runs the task's hidden tests on
# the committed changes in a second container. The score is the share of tasks whose
# tests pass. Sampling is the model card's: reasoning effort max, temperature 1.0,
# top-p 0.95.
#
#   ./run_deepswe.sh                                    all 113 tasks, 8 at a time
#   ./run_deepswe.sh --limit 2                          2 tasks, to check the setup
#
# The guide has what this needs: docker with its compose plugin, this directory under
# the same path on the docker host, the server on port 80, and two limits raised that
# the tests of some tasks fail on.
set -euo pipefail
cd "$(dirname "$0")"

API_URL=${API_URL:-http://172.17.0.1/v1} # the server as a container reaches it: docker0 of the host
CONCURRENCY=${CONCURRENCY:-8}            # tasks at a time
WORK_DIR=$PWD/logs/deepswe
TASKS=$WORK_DIR/deep-swe
TASKS_COMMIT=0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea # v1.1 of github.com/datacurve-ai/deep-swe

if [ ! -d "$TASKS" ]; then
  git clone https://github.com/datacurve-ai/deep-swe.git "$TASKS"
  git -C "$TASKS" checkout --quiet "$TASKS_COMMIT"
fi

# A finished task leaves about 4 GB that Pier does not remove: the task's image, the
# image Pier built on it with the agent, and the image of the task's proxy. A trial
# writes its result.json when it is over; none of the three is needed again. The
# results of an earlier run are left alone: this run may be working on their tasks.
started=$(date +%s)
clean_images() {
  local result trial task
  {
    for result in "$WORK_DIR"/*/deep_swe_jobs/*/*/result.json; do
      [ "$(stat -c %Y "$result")" -ge "$started" ] || continue
      trial=$(basename "$(dirname "$result")")
      task=$(sed -n 's|.*"task_name": "datacurve/\([^"]*\)".*|\1|p' "$result")
      docker rmi \
        "${trial,,}-main" \
        "${trial,,}-pier-egress-proxy" \
        "$(sed -n 's|^docker_image = "\(.*\)"|\1|p' "$TASKS/tasks/$task/task.toml")"
    done
    docker image prune --force --filter label=maintainer=datacurve.ai "$@"
  } > /dev/null 2>&1 || true
}
# until=15m keeps the layers of an image that is being built.
while sleep 300; do clean_images --filter until=15m; done &
cleaner=$!
trap 'kill "$cleaner" 2> /dev/null || true; clean_images' EXIT

# model_class litellm: chat completions, not the Responses API. max_tokens bounds one
# agent step: Pier's proxy drops a request that sends nothing back for 15 minutes.
AGENT='{"provider": "openai", "model_class": "litellm", "version": "2.4.6",
  "model_kwargs": {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16384,
    "extra_body": {"reasoning_effort": "max"}}}'

/workspace/evalscope-venv/bin/evalscope eval \
  --model /models/Kimi-K3.1-Pro \
  --eval-type openai_api \
  --api-url "$API_URL" \
  --api-key EMPTY \
  --datasets deep_swe \
  --dataset-args "{\"deep_swe\": {\"local_path\": \"$TASKS\", \"extra_params\": {\"pier_agent_kwargs\": $AGENT}}}" \
  --eval-batch-size "$CONCURRENCY" \
  --ignore-errors \
  --work-dir "$WORK_DIR" \
  "$@"
