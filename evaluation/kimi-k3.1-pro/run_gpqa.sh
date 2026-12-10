#!/usr/bin/env bash
# GPQA-Diamond accuracy of the running server, through EvalScope: 198
# multiple-choice questions. Official score of Kimi-K3.1-Pro: 94.2.
# Sampling is the model card's: reasoning effort max, temperature 1.0, top-p 0.95.
# EvalScope prints the accuracy when it is done; its files go to logs/gpqa/.
#
#   ./run_gpqa.sh              all 198 questions
#   ./run_gpqa.sh --limit 8    the first 8, to check the setup
set -e
cd "$(dirname "$0")"

# max_tokens covers the thinking: an answer cut off there scores 0.
/workspace/evalscope-venv/bin/evalscope eval \
  --model /models/Kimi-K3.1-Pro \
  --eval-type openai_api \
  --api-url http://127.0.0.1:30000/v1 \
  --api-key EMPTY \
  --datasets gpqa_diamond \
  --generation-config '{"temperature": 1.0, "top_p": 0.95, "reasoning_effort": "max", "max_tokens": 131072, "stream": true, "timeout": 7200}' \
  --eval-batch-size 16 \
  --work-dir logs/gpqa \
  "$@"
