# Findings

Intel Arc Pro B70 (32 GB, BMG-G31), vLLM `0.35.0rc1.dev807+gb94097132` XPU nightly, torch 2.15.0+xpu,
vllm-xpu-kernels 0.1.18, Twu31 GPTQ int4 `g128-original` weights. Single stream unless stated. Repeated arms of the same
config agree within 0.5% on the speed benchmarks.

## Speculative decoding

| config (fp8 head, BF16 KV unless noted) | prose | code | edit | short | tokens/step |
|---|---|---|---|---|---|
| no MTP | 67 | 73 | 71 | 75 | 1 |
| MTP-2, 12-08 head, BF16 head | 103 | 132 | 145 | 134 | 2.55 |
| MTP-3, 12-04 head (as shipped), BF16 head | 91 | 117 | 134 | 120 | 2.66 |
| MTP-3, 12-08 head, BF16 head | 99 | 137 | 167 | 142 | 3.03 |
| MTP-3, 12-08 head | 110–120 | 165 | 195 | 172 | 3.05–3.14 |
| MTP-4, 12-08 head, nvfp4 KV | ~104 | 156 | 216 | 179 | 3.40 |
| MTP-5, 12-08 head, nvfp4 KV | ~90 | 162 | 231 | 180 | 3.59 |

- The 12-08 MTP head is worth +18% code, +25% edit and +18% short code over the 12-04 head the checkpoint ships.
- More drafts help edits most and cost prose; code is flat across MTP-3/4/5, so its gap is not a draft-depth problem.
- MTP shrinks the KV pool: 254k → 130k tokens (BF16 KV, 120k window). The MTP layer is 1.6 GiB of BF16 weights, and
  its extra attention layer changes the hybrid page layout.

## LM head

| head | prose | code | edit | short | weights loaded |
|---|---|---|---|---|---|
| BF16 | ~99 | 137 | 167 | 142 | 21.53 GiB |
| fp8 per-row, weight-only (`--quantization-config` `fp8_per_channel_static`) | ~113 | 165 | 195 | 172 | 21.06 GiB |
| int8 per-channel via vllm#72563 (Triton W4A16 kernel) | ~77 | 109 | 130 | 110 | 21.06 GiB |

Teacher-forced comparison on ~15k code and ~15k text positions (`tests/headcmp.py`):

| pair | top-1 agree (code / text) | confident flips (code / text) | mean \|Δlogp\| |
|---|---|---|---|
| BF16 head vs BF16 head, two runs (noise floor) | 97.57% / 97.61% | 0.25% / 0.53% | 0.031 / 0.035 |
| fp8 head vs BF16 head | ~96.5% / ~97.0% | ~0.45% / ~0.57% | ~0.042 |

- The fp8 head adds about 1 point of top-1 disagreement on code over the server's own run-to-run noise, for +20% on
  code and edit.
- vLLM's online fp8 head is weight-only per-row e4m3 through `fp8_gemm_w8a16`; a hand-written port of the same idea
  (`patches/reference/b70_lmhead_fp8.py`) gives identical drift, speed and memory, so the stock flag is enough.
- The int8 head loads with vllm#72563 but runs on the generic Triton kernel, which is slower than BF16 on XPU for a
  248k × 2048 head at decode batch sizes.

## KV cache

| KV (MTP-5, fp8 head, vision tower on CPU, 262k window) | pool | decode 24k / 56k / 110k / 189k |
|---|---|---|
| fp8 | 318k | 153 / 143 / 152 / 151 |
| nvfp4 | 490k (547k at a 409,600 window) | 151 / 158 / 158 / 126 |

- At short context the KV dtype costs nothing; nvfp4 decode drops ~16% near 189k, where reading the larger cache
  dominates.
- Neither dtype missed a needle at any size. EvalPlus differences between them are within single-run noise.

## Long context

`tests/needle.py`, four codes per haystack, two haystacks per size, identical haystacks for both models:

| size | Qwen3.8-27B | Qwen4 fp8 KV | Qwen4 nvfp4 KV | Qwen4 time to first token (nvfp4) |
|---|---|---|---|---|
| ~32k | — | 8/8 | 8/8 | 10.6 s |
| ~130k | 8/8 (118 s) | 8/8 (45 s) | 8/8 | 51 s |
| 240k | 8/8 (296 s) | 8/8 (96 s) | 8/8 | 106 s |
| ~300k | over window | over pool | 8/8 | 143 s |
| ~381k | over window | over pool | 8/8 | 199 s |

Cold prefill throughput falls from ~3.5k tok/s at 33k to ~2.4k at 228k and ~1.9k at 381k. Host RAM stays flat with
the n-gram table on disk.

## Quality

- EvalPlus HumanEval+ + MBPP+ (/542, greedy, thinking off): Qwen3.8-27B 444; Qwen4 full precision 441; fp8 head + BF16
  KV 430; fp8 head + fp8 KV 437; fp8 head + nvfp4 KV 427. Sampled at Qwen's non-thinking settings (0.7 / 0.8 / 20): 436.
  Single greedy runs swing about ±5 here.
- Tool calls with two tools offered: 160/160 across thinking off (default and Qwen sampling), `reasoning_effort: low`
  and thinking on. With a single tool offered and thinking off, the model sometimes asks for clarification instead of
  calling it (3/8).
- Vision label reads: 0 misses in 48. Prefix-cache reuse: greedy answers identical cold and reused.
- Four concurrent requests for ~25 minutes of EvalPlus generation: no engine errors.

## Lossless capacity and speed

Each step on top of the previous one (fp8 KV, fp8 head, MTP-5 with the 12-08 head, 262k window for the pool column).
The target verifies every drafted token and the embeddings keep their values, so none of these change outputs.

| step | KV pool | code / edit / short | accepted per step | decode 24k / 110k / 189k |
|---|---|---|---|---|
| BF16 MTP layer | 318,317 | 174 / 233 / 171 | 2.82 | 153 / 152 / 151 |
| + int4 MTP draft, group 32 (`patches/mtp_int4.py`) | 393,216 | 173 / 238 / 176 | 2.83 | — |
| + input embeddings in host RAM (`patches/embed_uva.py`) | 461,305 | 174 / 238 / 177 | 2.76 | 153 / 151 / 144 |
| + draft vocabulary trimmed to 98,304 ids (`patches/draft_vocab_trim.py`) | 456,198 | 191 / 261 / 194 | 2.71 | 156 / 180 / 170 |

- **int4 MTP draft.** Routed experts only, round-to-nearest symmetric int4. Relative weight error averages 0.103 at
  group 32 and 0.129 at group 128. Per-position acceptance at group 32 (82 / 65 / 54 / 44 / 37%) matches the BF16
  layer (81 / 67 / 54 / 44 / 37%); group 128 dips slightly (2.78 accepted per step) for 3k more pool.
- **Embeddings in host RAM.** Frees 0.95 GiB. Cold prefill is unchanged (9.2 s at 34k, 42.6 s at 127k with and without).
- **Draft vocabulary trim.** The draft head shrinks from 0.51 to 0.20 GB per read (98,816 rows: 98,304 ids + the
  special block from 248,044, padded to 256). On one GPU the trimmed fp8 head takes 0.56 ms per call vs 1.17 ms. Five
  draft reads per step make it +10% on short prompts and +18% at 110–189k; the trimmed copy costs ~5k tokens of pool.
- **Window.** With ~456k of pool, `--max-model-len 389120` serves one ~380k session: a 373k-token prompt found 8/8
  needles, 188–192 s to first token, ~190–200 tok/s decode.

## Rejected or not needed

- **SYCL sparse-attention kernel** (vllm#72112): closed upstream; the Triton QSA kernel on main is faster.
- **fp16 GDN state** (`--mamba-ssm-cache-dtype float16`): +53k pool (461k → 514k) and slightly faster, needles 8/8 at
  128k and 240k, but against float32 state confident flips roughly double over the noise floor on text (1.2% vs 0.53%)
  and rise on code (0.50% vs 0.25%), about twice the drift the fp8 head adds. Not the same accuracy; kept at float32.
- **`index_share_for_mtp_iteration`** (draft steps reuse the first step's sparse-attention indices): no reliable gain.
  Alone: code −5%, decode −8% / +12% / +5% at 24k / 110k / 189k; on top of the trim: code −4%, decode within the ±10%
  single-run spread, acceptance 2.67 vs 2.71.
- **INT8 LM head** (vllm#72563): correct, slower than BF16 (see above).
- **Pinning the n-gram table in RAM**: about +3% decode in published single-B70 numbers, 50 s slower startup, and
  20 GB of pinned host memory. `disk_offload` reads through the page cache, so hot rows stay in RAM anyway.
- **`hf download` restarts**: they do not resume partial files; finish with `tools/finish_download.py`.

## Operational notes

- An xe engine reset happened once in ~25 server stops (on `SIGTERM` during shutdown) and recovered.
- Every vLLM start logs "cannot be used for peer-to-peer DMA" for a second Arc card: Level Zero probes peer access
  even with `ONEAPI_DEVICE_SELECTOR` pinned to one device. Informational.
- Model load: ~100–110 s (weights ~27 s, plus compile and graph capture).
