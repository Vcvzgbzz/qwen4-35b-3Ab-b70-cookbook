#!/bin/bash
# Qwen4-35B-A3B on one Intel Arc Pro B70 (32 GB): vLLM nightly on XPU, int4 GPTQ weights, fp8 LM head, fp8 KV,
# MTP-4 with sampled drafts from an int4 copy of Qwen's 12-08 MTP head, our own decode kernels.
# One request can use up to 389,120 tokens; the KV pool holds ~471k.
#
# MODEL_DIR  local copy of Twu31/Qwen4-35B-A3B-INT4-GPTQ-LowLatency @ g128-original with
#            patches/encoder_effort_aliases.py applied
# DRAFT_DIR  int4 MTP draft folder from patches/mtp_int4.py (group 32)
# vLLM       patched with patches/embed_uva.py, patches/draft_vocab_trim.py and patches/decode_kernels.patch
# KERNELS    folder with the .so files from kernels/build.sh; KERNELS=off keeps the stock kernels (~505k pool, slower)
# KV         fp8 (default) or nvfp4 (more pool, ~16% slower decode near 200k)
# MAX_LEN    389120 by default
# MTP        draft tokens: 4 (default), 5 for edit-heavy work, 3 for prose
set -euo pipefail
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the prepared checkpoint}
DRAFT_DIR=${DRAFT_DIR:?set DRAFT_DIR to the int4 MTP draft folder}
KERNELS=${KERNELS:-$(cd "$(dirname "$0")" && pwd)/kernels}
KV=${KV:-fp8}
MAX_LEN=${MAX_LEN:-389120}
MTP=${MTP:-4}
PORT=${PORT:-8000}
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:0}
export B70_EMBED_UVA=1          # embed_tokens read in place from pinned host RAM
export B70_DRAFT_VOCAB=98304    # drafts score the first 98,304 ids + specials; the target verifies all of them
export B70_DRAFT_HEAD_INT4=1    # the trimmed draft head as int4 g128
export B70_TOPK_FIRST=256       # exact top-k/top-p from a top-256 slice while every request has top_k <= 256
if [ "$KERNELS" != off ]; then
  for k in moe dense hc_fused hc_down gdn; do
    [ -f "$KERNELS/b70_$k.so" ] || { echo "missing $KERNELS/b70_$k.so: run kernels/build.sh or set KERNELS=off"; exit 1; }
  done
  export B70_MOE_DEC=$KERNELS/b70_moe.so B70_MOE_BLOCK=1
  export B70_HC_DOWN=$KERNELS/b70_hc_down.so B70_HC_FUSED=$KERNELS/b70_hc_fused.so
  export B70_DENSE=$KERNELS/b70_dense.so B70_HC_I8=1 B70_MTP_I8=1
  export B70_GDN=$KERNELS/b70_gdn.so
fi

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
  --prefix-match-unit 64 \
  --enable-prompt-tokens-details \
  --engram-config '{"disk_offload": true}' \
  --quantization-config '{"targets":{"re:.*lm_head$":{"weight":"fp8_per_channel_static"}}}' \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":$MTP,\"draft_sample_method\":\"probabilistic\"}"
