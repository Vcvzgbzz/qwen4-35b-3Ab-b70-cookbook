#!/usr/bin/env python3
"""Accept other Qwen effort names in Qwen4's encoder and let enable_thinking win (backup *.bak-pre-effortalias)."""
import importlib.util, os, shutil, sys

p = sys.argv[1]
s = open(p).read()
if "Local: accept the effort names" in s:
    print("already patched")
else:
    anchor = '        """Validate and normalize the thinking control values."""\n'
    assert s.count(anchor) == 1, "anchor not found exactly once"
    add = anchor + (
        "        # Local: accept the effort names clients send for other Qwen releases, and let an\n"
        "        # explicit enable_thinking decide instead of raising on a combination.\n"
        "        if isinstance(reasoning_effort, str):\n"
        '            reasoning_effort = {"medium": "high", "none": "off", "minimal": "low", "max": "xhigh"}.get(\n'
        "                reasoning_effort.lower(), reasoning_effort.lower()\n"
        "            )\n"
        "        if enable_thinking is False:\n"
        '            return "off"\n'
        '        if enable_thinking is True and reasoning_effort == "off":\n'
        '            reasoning_effort = "high"\n'
    )
    shutil.copy2(p, p + ".bak-pre-effortalias")
    open(p, "w").write(s.replace(anchor, add))
    print("patched", p)

os.chdir(os.path.dirname(p))
spec = importlib.util.spec_from_file_location("enc", p)
m = importlib.util.module_from_spec(spec)
sys.modules["enc"] = m
spec.loader.exec_module(m)
E = m.Qwen4ChatEncoder
for args in [(None, "medium"), (None, "none"), (False, "medium"), (False, "low"), (True, "off"),
             (None, None), (True, "xhigh"), (None, "HIGH"), (None, "low")]:
    print(f"   {args} -> {E.normalize_thinking_controls(*args)}")
try:
    E.normalize_thinking_controls(None, "bogus")
    print("   bogus accepted (unexpected)")
except ValueError as e:
    print("   bogus still rejected:", str(e)[:60])
