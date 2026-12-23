# Ideas

Untried levers, ordered by expected payoff on this card. Each entry: why it should help, the evidence, and what
blocks it. Move an entry to [FINDINGS.md](FINDINGS.md) once it has been measured, kept or rejected.

## Speed

1. **Reading long prompts.** The largest gap left: a new 147k prompt takes ~52 s here and ~24 s in Xenithium's precise
   mode with the same weights. Prompt reading still runs entirely on stock kernels. Profile it first.
2. **Kernels for several chats.** Two to four chats run 9–20 rows per step and fall back to the stock path, so they gain
   almost nothing today.
3. **A better MTP head.** Two community heads are tuned on the model's own output:
   `beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP` (+15% over the head it was compared with, apparently the original 12-04 one)
   and `fussraider/Qwen4-35B-A3B-MTP-Tuned` (+1% English, +3% code over the 12-08 head, +16% on a Russian story). Both
   would fit `serve.sh` after `patches/mtp_int4.py`. Tuning a head on your own chats is the larger version of this.
4. **Fewer state copies in the linear-attention step.** Each layer writes five full states per step so rejected drafts
   can be undone. A timing probe with one write went from 25 to 11.5 µs per layer, up to ~0.4 ms per step. It needs the
   missing states rebuilt whenever a chat switches, finishes or is cached, which is easy to get wrong.
5. **MTP-5 with the kernels.** The depth sweep predates them, and an extra draft may now cost less than 1.5 ms.
6. **Sparse attention at long context.** Profile a step at 100k+ before writing a kernel for it.
7. **DFlash2 again**, if it learns to work with `--prefix-match-unit 64` and a drafter clearly beats MTP's acceptance.

## Capacity

8. **KV layer-group padding.** Adding MTP halves the BF16 KV pool (254k → 130k), more than the MTP layer's weights
   explain. On Qwen3.8 an env override of the hybrid KV group size recovered 1.32× pool at no speed cost.
9. **nvfp4 KV for a longer window.** On the current stack nvfp4 would lift the pool well past 471k, at ~16% slower
   decode near 200k. Worth it only for sessions beyond ~380k.

## Quality and behaviour

10. **Thinking-mode quality.** EvalPlus here is thinking off. Run it with `reasoning_effort: low`.
11. **Sampling defaults.** Qwen recommends 1.0 / 0.95 / 20 with thinking and 0.7 / 0.8 / 20 + presence 1.5 without.
    A sampled EvalPlus pair per setting (2 seeds each) decides whether a lower default temperature helps here, as it
    did on Qwen3.8 (433.5 → 443).
12. **Single-tool, thinking-off calls.** Try `tool_choice: "required"` or `reasoning_effort: low` for callers that
    offer exactly one tool; measure the call rate with `tests/toolrate.py` adapted to one tool.
13. **Multi-turn tool sessions.** A growing cached history with tool results appended each turn: time per turn and
    reuse, against Qwen3.8's numbers.

## Watch upstream

- vLLM: Qwen4 XPU support (#71866, merged), DFlash for Qwen4 (#72364, merged; XPU port #75714, open),
  pinned n-gram staging (#72148, open; in `decode_kernels.patch`), TP2 monokernel (#72307,
  vllm-xpu-kernels #755), WNA16 8-bit on XPU (#72563, merged).
- Qwen: Qwen4-27B (dense). DFlash2 gains more on a dense target, and it would reuse the QSA and GDN work here.
- Checkpoints: Twu31 revisions with an INT8 head need #72563; the `ple-nvfp4` revision halves the n-gram table.
