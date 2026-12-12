#!/bin/bash
# Qwen4-35B-A3B on one Intel Arc Pro B70 (32 GB): vLLM nightly on XPU, int4 GPTQ weights, fp8 LM head, fp8 KV,
# MTP-5 from an int4 copy of Qwen's 12-08 MTP head, input embeddings in host RAM, trimmed draft vocabulary.
# One request can use up to 389,120 tokens; the KV pool holds ~456k.
#
# MODEL_DIR  local copy of Twu31/Qwen4-35B-A3B-INT4-GPTQ-LowLatency @ g128-original with
#            patches/encoder_effort_aliases.py applied
# DRAFT_DIR  int4 MTP draft folder from patches/mtp_int4.py (group 32)
# vLLM       patched with patches/embed_uva.py and patches/draft_vocab_trim.py (both inert without their env vars)
# KV         fp8 (default: ~456k pool, flat decode speed) or nvfp4 (more pool, ~16% slower decode near 200k)
# MAX_LEN    389120 by default
# MTP        draft tokens: 5 (code/edit) or 3 (prose/chat)
set -euo pipefail
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the prepared checkpoint}
DRAFT_DIR=${DRAFT_DIR:?set DRAFT_DIR to the int4 MTP draft folder}
KV=${KV:-fp8}
MAX_LEN=${MAX_LEN:-389120}
MTP=${MTP:-5}
PORT=${PORT:-8000}
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:0}
export B70_EMBED_UVA=1          # embed_tokens read in place from pinned host RAM
export B70_DRAFT_VOCAB=98304    # drafts score the first 98,304 ids + specials; the target verifies all of them

exec vllm serve "$MODEL_DIR" \
  --port "$PORT" \
  --served-model-name "${SERVED_NAME:-qwen4}" \
  --trust-remote-code \
  --max-model-len "$MAX_LEN" \
  --kv-cache-dtype "$KV" \
  --gpu-memory-utilization 0.95 \
  --cpu-offload-gb 2 \
  --cpu-offload-params visual embed_tokens \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --enable-prompt-tokens-details \
  --engram-config '{"disk_offload": true}' \
  --quantization-config '{"targets":{"re:.*lm_head$":{"weight":"fp8_per_channel_static"}}}' \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":$MTP}"
