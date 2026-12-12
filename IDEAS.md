# Ideas

Untried levers, ordered by expected payoff on this card. Each entry: why it should help, the evidence, and what
blocks it. Move an entry to [FINDINGS.md](FINDINGS.md) once it has been measured, kept or rejected.

## Speed

1. **DFlash2 drafter instead of MTP.** RadixArk's `Qwen4-35B-A3B-Dflash2` is a 5-layer, 395M-parameter block drafter
   (0.79 GB BF16) proposing 7 tokens. On Qwen3.8-27B the same change was +19% code and +36% edit over MTP-5; llama.cpp
   reports 87% acceptance on code for the Qwen4 drafter. Blocked on vLLM: three competing PRs add the auxiliary
   hidden-state capture (#72364 is the one with the `block_input` tap this drafter needs), none covers the XPU model
   file `qwen4_exp/xpu/model.py`. On a 3B-active target the BF16 drafter is ~35% of a step's bytes, so int4 drafter
   weights matter more than they did on the dense 27B.
2. **int4 MTP layer.** The MTP layer is 1.6 GiB of BF16 read on every draft step. int4 weights cut the draft cost and free
   ~1.2 GiB, roughly +90k tokens of fp8 KV.
3. **Trimmed draft vocabulary.** Each MTP draft step scores the full 248,320-token head. Scoring only the first 98,304 ids
   plus specials cut draft-head reads ~60% on Qwen3.8 (+5–7%); the target still verifies every token.
4. **Single-card fused decode.** vllm#72307 fuses attention, hyper-connections and MoE into one kernel per layer for TP2
   and doubles single-request decode on 2× B70 (70 → 144 tok/s at 32k). A TP1 variant would attack the per-layer
   launch overhead that keeps a 3B-active model far below bandwidth (~33% at raw decode).
5. **Profile where a decode step goes.** Raw decode is ~73 tok/s against a ~290 tok/s bandwidth ceiling for ~2 GB of
   active int4 weights. Split time between QSA, GDN, MoE, hyper-connections and the head before choosing a kernel.
6. **Embeddings in host memory.** The BF16 input embedding table is ~0.95 GiB on the card and read a few rows per step;
   reading it in place from pinned host memory freed 2.4 GiB on Qwen3.8.

## Capacity

7. **KV layer-group padding.** Adding MTP halves the BF16 KV pool (254k → 130k), more than the MTP layer's weights
   explain. On Qwen3.8 an env override of the hybrid KV group size recovered 1.32× pool at no speed cost.
8. **A long-context entry.** nvfp4 KV + `--max-model-len 409600` serves one ~400k request (8/8 needles at 381k,
   199 s to first token). Clients with a 300 s header timeout need streaming headers before the first token.

## Quality and behaviour

9. **Thinking-mode speed and quality.** Most numbers here are thinking off. Measure decode with a 2,048-token thinking
   budget and EvalPlus with `reasoning_effort: low`.
10. **Sampling defaults.** Qwen recommends 1.0 / 0.95 / 20 with thinking and 0.7 / 0.8 / 20 + presence 1.5 without.
    A sampled EvalPlus pair per setting (2 seeds each) decides whether a lower default temperature helps here, as it
    did on Qwen3.8 (433.5 → 443).
11. **Single-tool, thinking-off calls.** Try `tool_choice: "required"` or `reasoning_effort: low` for callers that
    offer exactly one tool; measure the call rate with `tests/toolrate.py` adapted to one tool.
12. **Multi-turn tool sessions.** A growing cached history with tool results appended each turn: time per turn and
    reuse, against Qwen3.8's numbers.

## Watch upstream

- vLLM: Qwen4 XPU support (#71866, merged), DFlash for Qwen4Exp (#72364 / #73293 / #66787), TP2 monokernel (#72307,
  vllm-xpu-kernels #755), WNA16 8-bit on XPU (#72563).
- Qwen: Qwen4-27B (dense). DFlash2 gains more on a dense target, and it would reuse the QSA and GDN work here.
- Checkpoints: Twu31 revisions with an INT8 head need #72563; the `ple-nvfp4` revision halves the n-gram table.
