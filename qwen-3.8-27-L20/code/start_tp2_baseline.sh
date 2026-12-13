#!/bin/bash
# 基线对照：同一套权重/卡（GPU 2,3，TP=2，64K），但关闭投机解码（纯自回归）
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2,3
ENV_BIN=${SGLANG_ENV_BIN:-/opt/conda/envs/sglang/bin}
export PATH="$ENV_BIN:$PATH"
PY=${PY:-$ENV_BIN/python}
LOG=${LOG:-sglang_tp2_baseline.log}
: > "$LOG"

nohup "$PY" -m sglang.launch_server \
  --model-path ${MODEL_DIR:-/models/Qwen3.8-27B-FP8} \
  --tp 2 \
  --context-length 65536 \
  --mem-fraction-static 0.85 \
  --max-running-requests 16 \
  --host 0.0.0.0 \
  --port 8002 \
  --served-model-name qwen3.8-27b \
  --enable-metrics \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  >> "$LOG" 2>&1 &

echo "PID: $!"
