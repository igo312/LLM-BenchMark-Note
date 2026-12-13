#!/bin/bash
# SGLang 8002：GPU 2,3 张量并行 + DFLASH2 块扩散草稿模型，64K 上下文
# 仅使用 nvidia-smi index 2、3 两张卡（按需改 CUDA_VISIBLE_DEVICES）。
# vLLM 0.27.1 不认 DFlash2DraftModel，因此这条链路走 SGLang 0.5.19。
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2,3
# 非交互 shell 下 ninja 不在 PATH，CUDA graph 捕获阶段会找不到它
ENV_BIN=${SGLANG_ENV_BIN:-/opt/conda/envs/sglang/bin}
export PATH="$ENV_BIN:$PATH"
PY=${PY:-$ENV_BIN/python}
LOG=${LOG:-sglang_tp2_dflash.log}
: > "$LOG"

nohup "$PY" -m sglang.launch_server \
  --model-path ${MODEL_DIR:-/models/Qwen3.8-27B-FP8} \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path ${DRAFT_DIR:-/models/Qwen3.8-27B-DFlash2} \
  --speculative-num-draft-tokens 8 \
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
  --mamba-ssm-dtype bfloat16 \
  --mamba-radix-cache-strategy extra_buffer \
  >> "$LOG" 2>&1 &

echo "PID: $!"
echo "LOG: $LOG"
