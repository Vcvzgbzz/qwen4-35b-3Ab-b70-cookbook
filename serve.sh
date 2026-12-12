#!/bin/bash
# Qwen4-35B-A3B on one Intel Arc Pro B70 (32 GB): vLLM nightly on XPU, int4 GPTQ weights, fp8 LM head,
# fp8 KV at a 262,144-token window, MTP speculative decoding with Qwen's 12-08 MTP head.
#
# MODEL_DIR  local copy of Twu31/Qwen4-35B-A3B-INT4-GPTQ-LowLatency @ g128-original, MTP head replaced
#            (patches/mtp_extract.py + patches/mtp_graft.py) and patches/encoder_effort_aliases.py applied
# KV         fp8 (default, ~318k-token pool, flat decode speed) or nvfp4 (~490k pool, ~16% slower decode near 200k)
# MAX_LEN    262144 by default; with KV=nvfp4 up to 409600 fits one request
# MTP        draft tokens: 5 (code/edit) or 3 (prose/chat)
set -euo pipefail
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the prepared checkpoint}
KV=${KV:-fp8}
MAX_LEN=${MAX_LEN:-262144}
MTP=${MTP:-5}
PORT=${PORT:-8000}
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:0}

exec vllm serve "$MODEL_DIR" \
  --port "$PORT" \
  --served-model-name "${SERVED_NAME:-qwen4}" \
  --trust-remote-code \
  --max-model-len "$MAX_LEN" \
  --kv-cache-dtype "$KV" \
  --gpu-memory-utilization 0.95 \
  --cpu-offload-gb 1 \
  --cpu-offload-params visual \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --enable-prompt-tokens-details \
  --engram-config '{"disk_offload": true}' \
  --quantization-config '{"targets":{"re:.*lm_head$":{"weight":"fp8_per_channel_static"}}}' \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}"
