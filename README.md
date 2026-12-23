# qwen4-b70-cookbook

Qwen4-35B-A3B (MoE, ~3B active) on a single Intel Arc Pro B70, served by a vLLM nightly on XPU with MTP speculative
decoding and our own decode kernels. One request can use 389,120 tokens; the KV pool holds ~471k. The serve config, the
patches and kernels it needs, the tests used to choose it, and a backlog of what to try next ([IDEAS.md](IDEAS.md)).

## Numbers

One chat, default sampling (temperature 1.0, top-p 0.95, top-k 20), `tests/sampled_speed.py` and `tests/step_cost.py`.
Each row adds to the one above it.

| setup | prose | code | thinking | 24k prompt | ms per step | KV pool |
|---|---|---|---|---|---|---|
| MTP-5, greedy drafts | 114 | 183 | 134 | 135 | – | 492k |
| + sampled drafts | 119 | 189 | 149 | 147 | 21.3 | 490k |
| MTP-4 instead of 5 | 121 | 184 | 151 | 149–153 | 19.8 | 499k |
| + top-k first, int4 draft head | 132 | 190 | 155 | 156–162 | 18.7 | 501k |
| + vllm#72148 | 133 | 197 | 156 | 160 | 18.3 | 505k |
| + decode kernels (`serve.sh`) | **166** | **258** | **197** | **202** | **14.2** | 471k |

Speeds are tok/s. The kernels cover steps of up to 8 rows, which is one chat at a time. With four chats at once each gets
~68 tok/s, about the same as without them.

| `serve.sh`, other measurements | |
|---|---|
| decode after a cached 28k / 122k prompt (one run) | 218 / 229 tok/s |
| time to first token, follow-up turns in 5k–150k chats | 0.47 s median |
| time to first token, new 147k prompt | 52 s |
| EvalPlus HumanEval+ + MBPP+, greedy, thinking off (/542) | 440 with the kernels, 438 without |

The EvalPlus run predates the linear-attention kernel (`b70_gdn`), the last one added; it has not been repeated since.
Two changes are not bit-exact: the hyper-connection mixers run from int8 copies in one-chat steps, and the kernels round
differently from the stock ones. The drafting changes only affect speed, because the target verifies every token.
The comparison with Qwen3.8-27B is in [FINDINGS.md](FINDINGS.md#compared-with-qwen38-27b).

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
5. vLLM patches, each inert unless its env var is set: `patches/embed_uva.py` (`B70_EMBED_UVA=1`, hands
   `embed_tokens` to vLLM's UVA offloader) and `patches/draft_vocab_trim.py` (`B70_DRAFT_VOCAB=98304`, MTP drafts score
   only the first 98,304 ids plus the special block; 99.94% of text and code tokens fall below that cut).
   `tools/check_draft_vocab_trim.py` compares the trimmed head with the full one on a GPU.
6. `patches/decode_kernels.patch`, after the two scripts in step 5:
   `patch -p1 -d "$(python -c 'import vllm,os;print(os.path.dirname(os.path.dirname(vllm.__file__)))')" < patches/decode_kernels.patch`.
   It holds the hooks for the kernels, the int4 draft head, the top-k-first sampler and
   [vllm#72148](https://github.com/vllm-project/vllm/pull/72148) (Apache-2.0, its author's work). Except for #72148,
   everything in it is off unless its env var is set. Patch a copy of the package and point `PYTHONPATH` at it to keep
   the original as a fallback.
7. `VENV=/path/to/venv kernels/build.sh` compiles the kernels with oneAPI 2026.1 for the B70 (`bmg-g31-a0`). The
   libraries link against that venv's torch, so rebuild them after a torch upgrade.
8. `serve.sh` (env: `MODEL_DIR`, `DRAFT_DIR`, `KERNELS`, `KV`, `MAX_LEN`, `MTP`, `PORT`). `KERNELS=off` runs without them.

## Kernels

ESIMD kernels for steps of 1–8 rows; anything larger, and prompt reading, takes vLLM's stock path. Several ideas come from
[Xenithium](https://github.com/Niluthon/Xenithium) (Apache-2.0); the code is our own.

| kernel | replaces | µs per call, stock → ours |
|---|---|---|
| `b70_moe` | router, top-k, shared expert and routed experts | 192 → 127 |
| `b70_hc_down`, `b70_hc_fused` | hyper-connection down projection; SiLU, up projection, gate and mean | 16.5 → 9.9 (down) |
| `b70_dense` | int8 mixer and draft-layer products, int4 draft head | see FINDINGS |
| `b70_gdn` | linear-attention convolution, delta rule and gated norm | 33 → 25 |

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
- `tests/sampled_speed.py <tag>`: tok/s and tokens per step at default sampling: prose, code, thinking, 24k prompt.
- `tests/step_cost.py`: milliseconds per decode step, greedy and with each sampling filter.
- `tests/turns.py <tag>`: follow-up time to first token in 5k–150k chats, with a code planted in every turn.
- `tools/check_moe.py`, `check_int8.py`, `check_gdn.py`: each kernel against the stock launches or a higher-precision
  reference on real weights, then its time. They need an idle B70.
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
