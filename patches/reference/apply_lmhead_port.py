#!/usr/bin/env python3
"""Hook b70_lmhead_fp8 into the Qwen4 XPU model (idempotent; backup *.bak-pre-lmheadfp8)."""
import shutil, sys
P = sys.argv[1]  # .../site-packages/vllm/models/qwen4_exp/xpu/model.py
s = open(P).read()
if "use_fp8_target_lmhead" in s:
    sys.exit("already patched")
shutil.copy2(P, P + ".bak-pre-lmheadfp8")

imp_anchor = "from vllm.model_executor.layers.logits_processor import LogitsProcessor\n"
assert s.count(imp_anchor) == 1
s = s.replace(imp_anchor, imp_anchor + "from vllm.models.qwen4_exp.xpu.b70_lmhead_fp8 import use_fp8_target_lmhead\n")

cl = ("    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
      "        return self.logits_processor(self.lm_head, hidden_states)\n")
assert s.count(cl) == 1, s.count(cl)
s = s.replace(cl, "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
                  "        use_fp8_target_lmhead(self)\n"
                  "        return self.logits_processor(self.lm_head, hidden_states)\n")

pw = ("    def process_weights_after_loading(self) -> None:\n"
      "        if self.use_deepstack and self.deepstack_input_embeds[0].is_meta:\n"
      "            self.deepstack_input_embeds = [\n"
      "                torch.zeros_like(embed, device=self.visual.device)\n"
      "                for embed in self.deepstack_input_embeds\n"
      "            ]\n")
assert s.count(pw) == 1, s.count(pw)
s = s.replace(pw, pw + "        use_fp8_target_lmhead(self.language_model)\n")
open(P, "w").write(s)
print("patched", P)
