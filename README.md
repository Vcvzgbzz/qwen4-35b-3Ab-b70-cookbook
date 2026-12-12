# qwen4-b70-cookbook

Qwen4-35B-A3B (MoE, ~3B active) on a single Intel Arc Pro B70, served by a vLLM nightly on XPU with MTP speculative
decoding at a 262,144-token window. The serve config, the small patches it needs, the tests used to choose it, and a
backlog of what to try next ([IDEAS.md](IDEAS.md)).

## Numbers

Single stream, prefix caching on, MTP-5 with the 12-08 MTP head, fp8 LM head. Compared with Qwen3.8-27B (dense,
AutoRound int4, DFlash2 drafter, own kernels) on the same card, measured with the same scripts on the same day.

| test | Qwen3.8-27B | Qwen4-35B-A3B, fp8 KV | Qwen4-35B-A3B, nvfp4 KV |
|---|---|---|---|
| prose 24k / code / edit / short code (tok/s) | 70 / 171 / 216 / 157 | 100–110 / 174 / 233 / 171 | ~90 / 162 / 231 / 180 |
| decode after a cached 24k / 56k / 110k / 189k prompt | 86 / 81 / 87 / – | 153 / 143 / 152 / 151 | 151 / 158 / 158 / 126 |
| cold time to first token, ~33k / ~127k / ~230k | 19.8 / 111 / 317 s (250k) | — | 9.7 / 45 / 96 s |
| repeated 25k prompt, time to first token | 0.2 s | 0.4 s (95% reused) | — |
| multi-needle retrieval, 32k / 128k / 240k (8 codes each) | – / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8, also 8 / 8 at 300k / 381k |
| EvalPlus HumanEval+ + MBPP+, greedy, thinking off (/542) | 444 | 437 (fp8 head) | 427 (fp8 head) |
| context per request / KV pool | 262,144 / ~346k | 262,144 / ~318k | 262,144 / ~490k (409,600 / ~547k) |

Single greedy EvalPlus runs move by about ±5 on this server (two runs of the same full-precision config disagree on
~2.4% of top-1 tokens), so the EvalPlus rows are within noise of each other; the full-precision Qwen4 run scored 441.
See [FINDINGS.md](FINDINGS.md) for how each number was measured and what was tried and rejected.

## Setup

1. vLLM XPU nightly wheel (pinned: `0.35.0rc1.dev807+gb94097132`), torch 2.15.0+xpu, vllm-xpu-kernels 0.1.18. Install
   the wheel by URL; `pip install --pre vllm` resolves to the CUDA 0.35.0 release, which outranks the rc nightly.
2. Weights: `Twu31/Qwen4-35B-A3B-INT4-GPTQ-LowLatency`, revision `g128-original`. Its LM head is BF16, which the XPU
   WNA16 loader accepts; later revisions ship an INT8 head that needs vllm#72563. 43 GB, of which 20.5 GB is the
   FP8 n-gram (PLE) table, kept on disk with `--engram-config '{"disk_offload": true}'`.
3. MTP head: the checkpoint carries Qwen's 12-04 MTP weights. `patches/mtp_extract.py` pulls the 12-08 MTP tensors out
   of `Qwen/Qwen4-35B-A3B` shards 31–33, and `patches/mtp_graft.py` moves both versions into their own files behind a
   `mtp.safetensors` symlink, so switching drafters is one `ln -sfn`.
4. `patches/encoder_effort_aliases.py`: the checkpoint's remote-code encoder accepts only `off/low/high/xhigh` and
   rejects `enable_thinking=false` combined with any other effort. The patch maps `medium→high`, `none→off`,
   `minimal→low`, `max→xhigh` and lets an explicit `enable_thinking` win. Re-apply after re-downloading the checkpoint.
5. `serve.sh` (env: `MODEL_DIR`, `KV`, `MAX_LEN`, `MTP`, `PORT`).

`tools/finish_download.py` finishes an interrupted `hf download --local-dir` with `curl -C -` and sha256-checks every
resumed file; restarted `hf download` runs start new partial files instead of resuming.

## Tests

All scripts read `BASE_URL` and `MODEL`; corpus-based ones read `CORPUS_TEXT` and `CORPUS_CODE`.

- `tests/needle.py <tag> <tokens...>`: four codes at 10/35/65/90% depth in a text+code haystack, two trials per size.
- `tests/headcmp.py dump|compare`: teacher-forced top-5 logprobs on fixed corpus chunks; top-1 agreement, confident
  flips and mean |Δlogp| between two server configs. Run the reference twice to get the noise floor.
- `tests/toolrate.py [n]`: tool-call rate with two tools offered, across thinking off, Qwen's non-thinking sampling,
  `reasoning_effort: low` and thinking on.
- `tests/effort_names.py`: every effort spelling clients send, through the full API path.
- `tests/cache_determinism.py`: greedy answers on a long prompt, cold (cache-busted) vs reused prefix.

Speed (`bench`, `short_code`, `deep_decode`, `prefill_ab`, `cache_probe`) and EvalPlus scripts are the ones in
[b70-cookbook](https://github.com/Vcvzgbzz/b70-cookbook).

## Reference material

- `patches/reference/b70_lmhead_fp8.py` + `apply_lmhead_port.py`: a hand-written weight-only fp8 LM head. It measures
  identical to vLLM's built-in `fp8_per_channel_static` head (drift, speed, memory) and is kept only for comparison.
- `patches/reference/vllm-72563-core.diff`: the kernel-selection change from
  [vllm-project/vllm#72563](https://github.com/vllm-project/vllm/pull/72563) (Apache-2.0, its author's work), used to
  test an int8 LM head on XPU. Not needed by `serve.sh`.
- `tools/fp8_gemm_check.py`: checks `fp8_gemm_w8a16` against a BF16 matmul for accuracy and speed.
- `tools/render_template.py`: renders the chat template with tools, thinking on and off.
