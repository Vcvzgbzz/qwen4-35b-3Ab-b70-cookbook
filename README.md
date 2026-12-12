# qwen4-b70-cookbook

Qwen4-35B-A3B (MoE, ~3B active) on a single Intel Arc Pro B70, served by a vLLM nightly on XPU with MTP speculative
decoding. One request can use 389,120 tokens; the KV pool holds ~456k. The serve config, the small patches it needs,
the tests used to choose it, and a backlog of what to try next ([IDEAS.md](IDEAS.md)).

## Numbers

Single stream, prefix caching on, fp8 LM head, fp8 KV, MTP-5. Compared with Qwen3.8-27B (dense, AutoRound int4,
DFlash2 drafter, own kernels) on the same card, measured with the same scripts.

| test | Qwen3.8-27B | Qwen4-35B-A3B, BF16 MTP head | Qwen4-35B-A3B, `serve.sh` |
|---|---|---|---|
| prose 24k / code / edit / short code (tok/s) | 70 / 171 / 216 / 157 | 100–110 / 174 / 233 / 171 | 113–116 / 192 / 261 / 196 |
| decode after a cached 24k / 110k / 189k prompt | 86 / 87 / – | 153 / 152 / 151 | 156 / 180 / 170 |
| cold time to first token, ~33k / ~127k | 19.8 / 111 s | 9.2 / 42.6 s | 9.2 / 42.6 s |
| repeated 25k prompt, time to first token | 0.2 s | 0.4 s (95% reused) | 0.4 s (95% reused) |
| multi-needle retrieval, 128k / 240k / 373k (codes found) | 8/8 / 8/8 / – | 8/8 / 8/8 / – | 8/8 / 8/8 / 8/8 (190 s to first token) |
| EvalPlus HumanEval+ + MBPP+, greedy, thinking off (/542) | 444 | 437 | same outputs (drafting changes only) |
| context per request / KV pool | 262,144 / ~346k | 262,144 / ~318k | 389,120 / ~456k |

`serve.sh` adds three lossless changes to the BF16-MTP setup: an int4 copy of the MTP draft layer, the input embedding
table read from host RAM, and drafts scored over the first 98,304 token ids. The target verifies every drafted token,
and the embeddings keep their values, so outputs do not change; only speed and memory do.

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
   of `Qwen/Qwen4-35B-A3B` shards 31–33 (+18% code, +25% edit over 12-04). `patches/mtp_int4.py MTP_FILE MODEL_DIR
   DRAFT_DIR 32` writes them as an int4 draft folder in the target's compressed-tensors format (routed experts only,
   group 32; 1.6 → 0.52 GiB); `tools/check_mtp_int4.py` checks the format and the config's targets offline.
   (`patches/mtp_graft.py` instead swaps MTP versions inside the checkpoint, for a BF16 MTP head.)
4. `patches/encoder_effort_aliases.py`: the checkpoint's remote-code encoder accepts only `off/low/high/xhigh` and
   rejects `enable_thinking=false` combined with any other effort. The patch maps `medium→high`, `none→off`,
   `minimal→low`, `max→xhigh` and lets an explicit `enable_thinking` win. Re-apply after re-downloading the checkpoint.
5. vLLM patches, both inert unless their env var is set: `patches/embed_uva.py` (`B70_EMBED_UVA=1`, hands
   `embed_tokens` to vLLM's UVA offloader) and `patches/draft_vocab_trim.py` (`B70_DRAFT_VOCAB=98304`, MTP drafts score
   only the first 98,304 ids plus the special block; 99.94% of text and code tokens fall below that cut).
   `tools/check_draft_vocab_trim.py` compares the trimmed head with the full one on a GPU.
6. `serve.sh` (env: `MODEL_DIR`, `DRAFT_DIR`, `KV`, `MAX_LEN`, `MTP`, `PORT`).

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

Some reverse proxies reject Python's default `urllib` User-Agent; set one when testing through a public endpoint.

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
