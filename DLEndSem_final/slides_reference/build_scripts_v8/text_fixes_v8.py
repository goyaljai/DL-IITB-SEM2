#!/usr/bin/env python3
"""v8 wording fixes on the unpacked deck (article before a technique name)."""
import glob, sys
for f in glob.glob(sys.argv[1] + "/ppt/slides/slide*.xml"):
    s = open(f, encoding="utf-8").read(); o = s
    for a, b in (("the LoRA + Adapter", "LoRA + Adapter"), ("The LoRA + Adapter", "LoRA + Adapter"), ("the LoRA + Prefix", "LoRA + Prefix"), ("the SimplexLoRA", "SimplexLoRA")):
        s = s.replace(a, b)
    if s != o: open(f, "w", encoding="utf-8").write(s)
