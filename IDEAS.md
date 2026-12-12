# Ideas

Untried levers, ordered by expected payoff on this card. Each entry: why it should help, the evidence, and what
blocks it. Move an entry to [FINDINGS.md](FINDINGS.md) once it has been measured, kept or rejected.

## Speed

1. **DFlash2 drafter instead of MTP.** RadixArk's `Qwen4-35B-A3B-Dflash2` is a 5-layer, 395M-parameter block drafter
   (0.79 GB BF16) proposing 7 tokens. On Qwen3.8-27B the same change was +19% code and +36% edit over MTP-5; llama.cpp
   reports 87% acceptance on code for the Qwen4 drafter. Blocked on vLLM: three competing PRs add the auxiliary
   hidden-state capture (#72364 is the one with the `block_input` tap this drafter needs), none covers the XPU model
   file `qwen4_exp/xpu/model.py`. An int4 drafter body and the trimmed draft head would carry over.
2. **Single-card fused decode.** vllm#72307 fuses attention, hyper-connections and MoE into one kernel per layer for TP2
   and doubles single-request decode on 2× B70 (70 → 144 tok/s at 32k). A TP1 variant would attack the per-layer
   launch overhead that keeps a 3B-active model far below bandwidth.
3. **Profile where a decode step goes.** With the trimmed draft head, short code runs ~196 tok/s at ~2.7 accepted
   tokens per step. Split the step between QSA, GDN, MoE, hyper-connections, the target head and the draft before
   choosing the next kernel.
4. **`index_share_for_mtp_iteration` with repeats.** Single runs were inconclusive (see FINDINGS); three repeats per
   depth would settle whether it helps at 50–110k.

## Capacity

5. **KV layer-group padding.** Adding MTP halves the BF16 KV pool (254k → 130k), more than the MTP layer's weights
   explain. On Qwen3.8 an env override of the hybrid KV group size recovered 1.32× pool at no speed cost.
6. **nvfp4 KV for a longer window.** On the current stack nvfp4 would lift the pool well past 456k, at ~16% slower
   decode near 200k. Worth it only for sessions beyond ~380k.

## Quality and behaviour

7. **Thinking-mode speed and quality.** Most numbers here are thinking off. Measure decode with a 2,048-token thinking
   budget and EvalPlus with `reasoning_effort: low`.
8. **Sampling defaults.** Qwen recommends 1.0 / 0.95 / 20 with thinking and 0.7 / 0.8 / 20 + presence 1.5 without.
    A sampled EvalPlus pair per setting (2 seeds each) decides whether a lower default temperature helps here, as it
    did on Qwen3.8 (433.5 → 443).
9. **Single-tool, thinking-off calls.** Try `tool_choice: "required"` or `reasoning_effort: low` for callers that
    offer exactly one tool; measure the call rate with `tests/toolrate.py` adapted to one tool.
10. **Multi-turn tool sessions.** A growing cached history with tool results appended each turn: time per turn and
    reuse, against Qwen3.8's numbers.

## Watch upstream

- vLLM: Qwen4 XPU support (#71866, merged), DFlash for Qwen4Exp (#72364 / #73293 / #66787), TP2 monokernel (#72307,
  vllm-xpu-kernels #755), WNA16 8-bit on XPU (#72563).
- Qwen: Qwen4-27B (dense). DFlash2 gains more on a dense target, and it would reuse the QSA and GDN work here.
- Checkpoints: Twu31 revisions with an INT8 head need #72563; the `ple-nvfp4` revision halves the n-gram table.
