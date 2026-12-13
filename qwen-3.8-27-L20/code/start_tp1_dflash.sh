#!/bin/bash
# 对照实验：单卡 TP=1（只用 card 3），其余参数与 TP=2 版本一致
set -euo pipefail

export CUDA_VISIBLE_DEVICES=3
ENV_BIN=${SGLANG_ENV_BIN:-/opt/conda/envs/sglang/bin}
export PATH="$ENV_BIN:$PATH"
PY=${PY:-$ENV_BIN/python}
LOG=${LOG:-sglang_tp1_dflash.log}
: > "$LOG"

nohup "$PY" -m sglang.launch_server \
  --model-path ${MODEL_DIR:-/models/Qwen3.8-27B-FP8} \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path ${DRAFT_DIR:-/models/Qwen3.8-27B-DFlash2} \
  --speculative-num-draft-tokens 8 \
  --tp 1 \
  --context-length 65536 \
  --mem-fraction-static 0.85 \
  --max-running-requests 8 \
  --host 0.0.0.0 \
  --port 8002 \
  --served-model-name qwen3.8-27b \
  --enable-metrics \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --mamba-ssm-dtype bfloat16 \
  --mamba-radix-cache-strategy extra_buffer \
  >> "$LOG" 2>&1 &

echo "PID: $!"
