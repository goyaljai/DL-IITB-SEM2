
s = open('compare_fill.py').read()
def rep(a, b, n=1):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b)
rep('("Learning rate", "Picked per technique from 3 candidate values by validation score (Prefix-Tuning: average validation score over the 4 tasks)."),',
    '("Learning rate", "Fixed per technique: the best of 3 candidate values on validation data in the initial sweep, then reused unchanged on all four tasks and seeds (Prefix-Tuning: 3e-3, best average validation over the 4 tasks)."),')
rep("(* = not tested on {andlist(MISSING)}).", "{'' if MISSING == ['–'] else ' (* = not tested on ' + andlist(MISSING) + ')'}.")
for a in ["{LBL['sentfin']['dataset']} sentences it scores", "with {min(LOWD)} sentences {lead(min(LOWD))} is best", "with {min(LOWD)} sentences); keep", "with {n0} sentences {lead(n0)} is best", 'f" sentences (3 seeds each)', 'f"{n0} sentences: ', 'f"{mids[0]:,}+ sentences: ', "best with {n0} sentences."]:
    rep(a, a.replace("sentences", "pairs"))
# low-data reasoning + title: data-driven
rep('"Likely because a small low-rank update is hard to overfit with so few examples; with more data, updating all weights pays off again.")',
    '("Likely because entity-level sentiment is a new answer format for the model: updating all weights adapts to it fastest, even from a few examples." if lead(min(LOWD)) == "Full fine-tuning" else "Likely because a small low-rank update is hard to overfit with so few examples; with more data, updating all weights pays off again."))')
rep('"Likely because a small low-rank update is hard to overfit with very few examples; with more data, updating all weights pays off.",',
    '("Likely because entity-level sentiment is a new answer format for the model: updating all weights adapts to it fastest, even from a few examples." if lead(n0) == "Full fine-tuning" else "Likely because a small low-rank update is hard to overfit with very few examples; with more data, updating all weights pays off."),')
rep('is best ({LOWD[n0][lead(n0)]:.1f}); with more data full fine-tuning leads again",',
    'is best ({LOWD[n0][lead(n0)]:.1f})" + ("; it stays best at every size" if all(lead(n) == lead(n0) for n in ns_[:-1]) else "; with more data full fine-tuning leads again"),')
# stability slide: data-driven top four (seed 42 vs 3-seed mean)
rep('h.sp_text(t, "Dataset 3", ["Verdict", "Seed 42 ranked the leaders right", "Gaps under 1 point are noise", f"Prefix-Tuning varies by ± {st_[\'prefix\']:.1f}"])',
    '''_s42 = {r["method"]: r["test"]["macro_f1"] for r in latest.values() if r.get("experiment") == "E1" and r.get("dataset") == "sentfin" and r.get("seed") == 42
       and r.get("status") == "ok" and not r.get("overrides") and r.get("method") != "zero_shot" and r.get("test")}
_mean = {m["key"]: m["scores"]["sentfin"]["score"] for m in CJ["methods"] if m["key"] != "zero_shot" and "sentfin" in m["scores"]}
_t42 = sorted(_s42, key=_s42.get, reverse=True)[:4]; _tm = sorted(_mean, key=_mean.get, reverse=True)[:4]
_same = set(_t42) == set(_tm)
h.sp_text(t, "Text 2", [f"{TL('sentfin')}, 3 seeds: " + ("the same top four with 1 or 3 seeds" if _same else f"{len(set(_t42) & set(_tm))} of the top four stay the same") + f"; largest spread ± {st_[mx]:.1f} ({nm(mx)})"], size=26)
h.sp_text(t, "Dataset 3", ["Verdict", "Seed 42 ranked the leaders right" if _same else "Seed 42 mostly ranked the leaders right", "Gaps under 1 point are noise", f"Prefix-Tuning varies by ± {st_['prefix']:.1f}"])
h.sp_text(t, "Text 11", ["Top 4 unchanged" if _same else f"Top 4: {len(set(_t42) & set(_tm))} of 4 kept"])
h.sp_text(t, "Metric explanation 1", [andlist([nm(k) for k in _tm]) + " lead on the 3-seed mean" + (" and with seed 42 alone." if _same else f"; seed 42 alone put {andlist([nm(k) for k in _t42 if k not in _tm])} in the top four.")])
h.sp_text(t, "Metric explanation 2", [f"Largest std of any method ({nm(mx)}): one of its seeds ended near a one-label answer." if st_[mx] > 10 else f"Largest std of any method ({nm(mx)})."])''')
# links slide label
rep('["Results", "Results file (runs_final_v3.jsonl)", "One record per trained model"]', '["Results", "Results file (runs_final_v4.jsonl)", "One record per trained model"]')
open('compare_fill.py', 'w').write(s)
f = open('final_fill.py').read()
f = f.replace('"Results file (runs_final_v3.jsonl)"', '"Results file (runs_final_v4.jsonl)"')
open('final_fill.py', 'w').write(f)
print("patched")
