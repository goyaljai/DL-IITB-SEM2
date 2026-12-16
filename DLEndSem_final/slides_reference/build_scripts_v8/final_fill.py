#!/usr/bin/env python3
"""Final submission deck (v3): fill slides 1, 2, 14, 21 (wording) and 22-39 (final results) from notebook-5 CSVs
in charts/ and runs.jsonl. Text pass: python3 final_fill.py  |  picture + hyperlink pass: python3 final_fill.py pictures IN OUT"""
import copy, csv, json, sys, re
import fill_g2 as h
from lxml import etree
ns, q, EMU = h.ns, h.q, h.EMU
C = h.W / "charts"
def rows(n): return list(csv.DictReader(open(C / f"{n}.csv")))
def fl(x): return float(x) if x not in ("", None) else None
f1 = lambda x: f"{x:.1f}"
NAVY, TEAL, MUTED, WHITE = "0F1B2D", "0B7F8F", "64748B", "FFFFFF"
# final artifacts (v7): results file, proof, executed notebook 5, outputs folder
LINKS_V2 = {"runs_final": "https://drive.google.com/file/d/16zwWPN97t3uSYPXUHHXWDW0seLMxtJQ_/view",
         "runs": "https://drive.google.com/file/d/15HRPpWjHaNvnntWAIB_mnMlZbx7qHr5F/view",
         "outputs": "https://drive.google.com/drive/folders/1mRQ4ebMhcxYgYr6SWulGjg8hFcK87CuL",
         "nb5": "https://drive.google.com/file/d/1go2Q56NgEG4eJNyn_JFThNZyGtnktGyM/view",
         "preds": "https://drive.google.com/drive/folders/1wHhlu7Q7yHw6ngi5b0Z1gj1FRdjPhSRO"}
LINKS = {"runs_final": "https://drive.google.com/file/d/1Eb2wgHRm27NykrFqNBnMvXdne4LorpnK/view",
         "proof": "https://docs.google.com/document/d/1Qkkb0gjWsmlWoHSy1j5TefUAQcmnRNHL/view",
         "nb5": "https://drive.google.com/file/d/1K32F9OYq6pFPhl09vW4CUc6xYOe3--m0/view",
         "outputs": "https://drive.google.com/drive/folders/1GvdlqajIfoInUJCGdLsTsQaV3wDgqeEc",
         "runs": LINKS_V2["runs"], "preds": LINKS_V2["preds"]}
LINK_TEXT = {"Results file (runs_final_v4.jsonl)": LINKS["runs_final"], "Notebook 5 (executed)": LINKS["nb5"],
             "Final outputs folder": LINKS["outputs"], "PROOF.md (score check)": LINKS["proof"]}
# keys = slide POSITION (python-pptx renames parts to slideN by order on prs.slides access)
PICTURES = {"slide23.xml": ("final_sentfin.png", 0.85, 2.2, 6.9), "slide24.xml": ("final_dolly.png", 0.85, 2.2, 6.9),
            "slide26.xml": ("final_chebi.png", 0.85, 2.2, 6.9), "slide25.xml": ("final_dialogsum.png", 0.95, 2.15, 6.4),
            "slide27.xml": ("final_tradeoff.png", 1.03, 1.62, 11.26), "slide29.xml": ("final_ood.png", 0.95, 2.15, 6.4),
            "slide35.xml": ("final_memory.png", 1.03, 1.62, 11.26), "slide36.xml": ("final_speed.png", 0.95, 2.15, 6.4),
            "slide31.xml": ("final_lora_rank.png", 0.95, 2.15, 6.4), "slide32.xml": ("final_virtual_tokens.png", 0.95, 2.15, 6.4),
            "slide33.xml": ("final_low_data.png", 0.95, 2.15, 6.4), "slide34.xml": ("final_forgetting.png", 0.95, 2.15, 6.4)}

def pictures(src, dst):
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation(src)
    for i, slide in enumerate(prs.slides, 1):
        name = f"slide{i}.xml"
        if name in PICTURES:
            png, x, y, w = PICTURES[name]
            for sh in list(slide.shapes):
                if sh.name.startswith("chart:"):
                    sh._element.getparent().remove(sh._element)
            pic = slide.shapes.add_picture(str(C / png), Inches(x), Inches(y), width=Inches(w))
            pic.name = f"chart:{png}"
        for sh in slide.shapes:
            if not sh.has_text_frame: continue
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    t = r.text.strip()
                    url = LINK_TEXT.get(t) or (re.search(r"https://\S+", t).group(0) if "https://" in t else None)
                    if url: r.hyperlink.address = url
    prs.save(dst)

# ---------- table helpers (from fill_g1.py) ----------
def set_text1(txbody, paras, size=None, color=None, bold=None):
    ps = txbody.findall("a:p", ns); p0 = ps[0]
    ppr = p0.find("a:pPr", ns); r0 = p0.find(".//a:r/a:rPr", ns)
    if r0 is None: r0 = etree.Element(q("rPr"))
    for p in ps: txbody.remove(p)
    for para in paras:
        runs = [(para, {})] if isinstance(para, str) else para
        p = etree.SubElement(txbody, q("p"))
        if ppr is not None: p.append(copy.deepcopy(ppr))
        for text, o in runs:
            r = etree.SubElement(p, q("r")); rpr = copy.deepcopy(r0); rpr.tag = q("rPr")
            sz, col, b = o.get("size", size), o.get("color", color), o.get("bold", bold)
            if sz: rpr.set("sz", str(int(sz * 100)))
            if b is not None: rpr.set("b", "1" if b else "0")
            if col: h.set_fill(rpr, col)
            r.append(rpr); etree.SubElement(r, q("t")).text = text
def cell(tpl, text, fill, color, bold, size):
    tc = copy.deepcopy(tpl)
    for k in ("gridSpan", "hMerge"): tc.attrib.pop(k, None)
    set_text1(tc.find("a:txBody", ns), text.split("\n") if isinstance(text, str) and "\n" in text else [text], size=size, color=color, bold=bold)
    pr = tc.find("a:tcPr", ns)
    for k, v in (("marL", "68580"), ("marR", "68580"), ("marT", "22860"), ("marB", "22860")): pr.set(k, v)
    for f in pr.findall("a:solidFill", ns): pr.remove(f)
    sf = etree.SubElement(pr, q("solidFill")); etree.SubElement(sf, q("srgbClr")).set("val", fill)
    return tc
def rebuild_table(t, frame, widths, trs_spec, row_h, y=None):
    fr = h.shape(t, frame); tbl = fr.find(".//a:tbl", ns); trs = tbl.findall("a:tr", ns)
    head_tc, body_tc = copy.deepcopy(trs[0].find("a:tc", ns)), copy.deepcopy(trs[1].find("a:tc", ns))
    for tr in trs: tbl.remove(tr)
    grid = tbl.find("a:tblGrid", ns)
    for g in list(grid): grid.remove(g)
    for w in widths: etree.SubElement(grid, q("gridCol")).set("w", str(int(w * EMU)))
    for kind, specs in trs_spec:
        tr = etree.SubElement(tbl, q("tr")); tr.set("h", str(int(row_h[kind] * EMU)))
        for s in specs:
            tr.append(cell(head_tc if kind == "head" else body_tc, s["text"], s["fill"], s["color"], s.get("bold"), s["size"]))
    ext = fr.find("p:xfrm/a:ext", ns)
    ext.set("cx", str(int(sum(widths) * EMU))); ext.set("cy", str(int(sum(row_h[k] for k, _ in trs_spec) * EMU)))
    if y is not None: fr.find("p:xfrm/a:off", ns).set("y", str(int(y * EMU)))

# ---------- data ----------
PB = {r["key"]: r for r in rows("main_sentfin")}; DO = {r["key"]: r for r in rows("main_dolly")}
DS = {r["key"]: r for r in rows("main_dialogsum")}; CH = {r["key"]: r for r in rows("main_chebi")}
GR = {r[""]: r for r in rows("gain_recovered")}; MEM = {r[""]: r for r in rows("memory_vs_batch")}
OOD = {r["method"]: r for r in rows("ood_tweets")}; RK = rows("simplexlora_ranks")
SPP = rows("speed_sentfin"); SPD = rows("speed_dialogsum")
runs = [json.loads(l) for l in open(h.W / "runs_current.jsonl") if l.strip()]
from collections import Counter
latest = {}
for r in runs: latest[r["run_id"]] = r
okc = Counter(r["plan"] for r in latest.values() if r.get("status") == "ok")
n_excl = sum(1 for r in latest.values() if r.get("status") != "ok")
FU = {"V2P": "Prefix LR re-check: lr 1e-3 and 3e-3 on all 4 datasets", "V2D": "DialogSum seeds 43 and 44 for the 8 trained main methods"}
fu = {k: sum(v for p, v in okc.items() if p.startswith(k)) for k in FU}
nfu = sum(fu.values())
last = max(r["finished"] for r in runs if r.get("plan") != "smoke")
import datetime as dt
last_ict = (dt.datetime.strptime(last, "%Y-%m-%d %H:%M:%S") + dt.timedelta(hours=7)).strftime("%H:%M")
nexp = sum(v for k, v in okc.items() if k != "smoke")
STAMP = f"Data: runs_final.jsonl ({len(runs)} lines: {nexp} experiment runs incl. {nfu} follow-ups, {okc['smoke']} smoke tests, {n_excl} excluded run; last run {last} UTC / {last_ict} ICT, 14 Dec 2026) and notebook 5 v2 tables."
def s(d, k): return fl(d[k]["score"])
def g(m, col): return fl(GR[GRK.get(m, m)][col])
H2 = {r["method"]: r for r in runs if r["plan"] == "H2"}
h2v = {m: H2[m]["val"]["rougeL"] for m in H2}; h2t = {m: H2[m]["test"]["rougeL"] for m in H2}
h2gain = 100 * (h2v["lora"] - h2v["zero_shot"]) / (h2v["full_ft"] - h2v["zero_shot"])
mg = {r["key"]: fl(r["forward_vs_base"]) for r in SPP if r["version"].startswith("merged")}
un = {r["key"]: fl(r["forward_vs_base"]) for r in SPP if r["version"] == "unmerged"}
mgd = {r["key"]: fl(r["forward_vs_base"]) for r in SPD if r["version"].startswith("merged")}
LOWAD = ["adapter", "dora", "ia3", "lora", "qlora", "simplexlora"]
def num(t, name, n): h.sp_text(t, name, [str(n)])
def notes(f, paras): h.notes(f, paras + [STAMP])

def text_pass():
    # ---------- proposal slides: wording that now has results ----------
    p, t = h.load("slide1.xml")
    h.sp_text(t, "Date", ["Paper analyses, experiments and final results  ·  End-sem submission, Dec 2026"]); h.save(p, t)
    p, t = h.load("slide2.xml")
    h.sp_text(t, "Flow", [[("The flow: ", {"bold": True, "color": "22C3D6"}),
        ("understand four ways to adapt a frozen model, pick the datasets, compare the methods, then report final results for plans H1–H8 (slides 22–39).", {"bold": False, "color": "FFFFFF"})]])
    h.save(p, t)
    p, t = h.load("slide14.xml")
    h.sp_text(t, "Text 2", ["Datasets and how we score them"])
    h.sp_text(t, "Text 6", ["Each method uses the same data split and scoring rules for a given task. ChEBI-20 (molecule description, ROUGE-L) was added as a fourth dataset."])
    h.save(p, t)
    p, t = h.load("slide21.xml")
    h.sp_text(t, "Text 8", ["Results"])
    h.sp_text(t, "Text 5", ["From plan to", "results"])
    h.sp_text(t, "Text 9", ["Prefix-Tuning steers attention.", "LoRA updates weights in low rank.", "SimplexLoRA decides where rank goes.",
                            f"Next: what {nexp} runs on FLAN-T5-small showed."])
    h.sp_text(t, "Text 4", ["What we ran on FLAN-T5-small", "SEntFiN, Dolly IE, DialogSum, ChEBI-20", "1  H1, H3: LR sweep and 3 seeds",
                            "2  H2, H4–H6: four datasets", "3  H7 memory, H8 speed", f"4  14 methods, {nexp} runs"])
    for tt in h.shape(t, "Text 13").iter(q("t")):
        if tt.text and tt.text.strip() == "3": tt.text = tt.text.replace("3", "14")
    h.save(p, t)

    # ---------- 22 divider ----------
    p, t = h.load("slide22.xml")
    h.sp_text(t, "Slide title", ["Results", "All eight plans complete"])
    ch_lo = min(g(m, "ChEBI-20 (molecules)") for m in LOWAD); ch_hi = max(g(m, "ChEBI-20 (molecules)") for m in LOWAD)
    o3 = [g(m, c) for m in LOWAD for c in ("SEntFiN (sentiment)", "Dolly (extraction)", "DialogSum (summaries)")]
    h.sp_text(t, "Fine-tuning problem", [f"{nexp} runs on FLAN-T5-small (77M): 14 methods, 4 datasets, H1–H8 + {nfu} follow-ups. All final."])
    h.sp_text(t, "LoRA approach", [f"Adapters and LoRA-family methods recover {min(o3):.0f}–{max(o3):.0f}% of full fine-tuning's gain on SEntFiN, Dolly and DialogSum, but only {ch_lo:.0f}–{ch_hi:.0f}% on ChEBI-20."])
    h.sp_text(t, "Reported GPU memory", [str(nexp)])
    h.sp_text(t, "Memory metric description", [f"experiment runs finished, plus {okc['smoke']} smoke tests"])
    h.shape(t, "Memory metric description").find("p:spPr/a:xfrm/a:ext", ns).set("cx", str(int(5.0 * EMU)))
    h.sp_text(t, "Source citation", [STAMP])
    h.shape(t, "Source citation").find("p:spPr/a:xfrm/a:ext", ns).set("cx", str(int(11.0 * EMU)))
    h.save(p, t)
    notes("slide22.xml", ["Results section. All eight plans (H1–H8) are finished; H9 was out of scope.",
                          "Numbers come from notebook 5 (official analysis) v2, run on runs_final.jsonl."])

    # ---------- 25 H1 + H3 SEntFiN (3 seeds) ----------
    p, t = h.load("slide25.xml")
    ft = PB["full_ft"]
    h.sp_text(t, "Kicker", ["RESULTS · H1 + H3: SENTFIN SENTIMENT, 3 SEEDS"])
    h.sp_text(t, "Title", [f"H1: Adapter ({f1(s(PB,'adapter'))}) and AdapterHub LoRA ({f1(s(PB,'lora_ah'))}) match full fine-tuning ({f1(s(PB,'full_ft'))} ± {fl(ft['std']):.1f})"], size=24)
    num(t, "Slide number", 25)
    h.sp_text(t, "Chart source", ["Test macro-F1, mean ± std over seeds 42, 43, 44 at each method's H1-picked LR."])
    h.sp_text(t, "Scope", [f"{f1(s(PB,'full_ft'))} ± {fl(ft['std']):.1f} full fine-tuning", f"{f1(s(PB,'zero_shot'))} zero-shot · 13 PEFT methods"])
    h.sp_text(t, "Caveats head", ["Verdict"])
    h.sp_text(t, "Caveat 1", ["PEFT matches full FT on sentiment"])
    h.sp_text(t, "Caveat 2", [f"LoRA {f1(s(PB,'lora'))} ({g('LoRA','SEntFiN (sentiment)'):.0f}% of gain), 0.45% of weights"], size=14)
    h.sp_text(t, "Caveat 3", [f"(IA)3 {f1(s(PB,'ia3'))} with 0.05% of weights"])
    h.place(t, "Caveat 2", w=4.4)
    h.sp_text(t, "Our question", [[("Trails: ", {"bold": True}), (f"prompt family {f1(s(PB,'prompt'))}–{f1(s(PB,'ptuning'))}", {"bold": False})]])
    h.save(p, t)
    notes("slide25.xml", ["SEntFiN test macro-F1, mean ± std over 3 seeds (H1 seed 42 + H3 seeds 43, 44): " +
                          "; ".join(f"{r['method']} {fl(r['score']):.2f}" + (f" ± {fl(r['std']):.2f}" if r['std'] else "") for r in PB.values()) + ".",
                          "Source table: main_sentfin.csv (notebook 5). Chart: charts/final_sentfin.png."])

    # ---------- 26 efficiency ----------
    p, t = h.load("slide26.xml")
    lo = min(g(GRK[m], "SEntFiN (sentiment)") for m in LOWAD + ["lora_ah"]); hi = max(g(GRK[m], "SEntFiN (sentiment)") for m in LOWAD + ["lora_ah"])
    maxpct = max(fl(PB[m]["pct_trainable"]) for m in LOWAD + ["lora_ah"])
    h.sp_text(t, "Slide title", [f"Adapters and LoRA-family methods train under {maxpct:.1f}% of the weights and recover {lo:.0f}–{hi:.0f}% of the SEntFiN gain"], size=26)
    dmem = [fl(r["peak_mb"]) for k, r in DO.items() if k not in ("full_ft", "zero_shot") and r["peak_mb"]]
    h.sp_text(t, "Figure citation", [f"Left: SEntFiN test macro-F1 (3 seeds) vs share of trainable weights. Right: Dolly peak training memory on an RTX 4090: PEFT methods {min(dmem):,.0f}–{max(dmem):,.0f} MB vs {fl(DO['full_ft']['peak_mb']):,.0f} MB for full fine-tuning.",
                                     "Prefix-based methods train the most weights (4–12%) yet trail the LoRA family; Prompt-Tuning scores lowest. SEntFiN memory was not logged on the T4 runs, so memory comes from Dolly."], size=11, color="64748B")
    h.save(p, t)
    notes("slide26.xml", ["Trainable share (%): " + "; ".join(f"{r['method']} {fl(r['pct_trainable']):.3f}" for r in PB.values() if r['key'] != 'zero_shot') + ".",
                          "Dolly peak MB: " + "; ".join(f"{r['method']} {fl(r['peak_mb']):,.0f}" for r in DO.values() if r['peak_mb']) + ".", "Chart: charts/final_efficiency.png."])

    # ---------- 27 OOD ----------
    p, t = h.load("slide27.xml")
    drops = [fl(r["drop"]) for r in OOD.values()]; avg = sum(drops) / len(drops)
    lowad_t = [fl(OOD[n]["tweets"]) for n in ("LoRA", "DoRA", "QLoRA", "SimplexLoRA", "Bottleneck adapter", "(IA)3")]
    top4 = sorted([r for r in OOD.values() if r["method"] != "Zero-shot"], key=lambda r: -fl(r["in_domain"]))[:4]
    mx = max(OOD.values(), key=lambda r: fl(r["drop"]))
    h.sp_text(t, "Kicker", ["RESULTS · OUT-OF-DOMAIN: FINANCIAL TWEETS"])
    h.sp_text(t, "Title", [f"On financial tweets scores drop {avg:.1f} points on average; low-rank and adapters still keep {(f'{min(lowad_t):.0f}–{max(lowad_t):.0f}' if round(min(lowad_t)) != round(max(lowad_t)) else f'about {min(lowad_t):.0f}')}"], size=28)
    num(t, "Slide number", 27)
    h.sp_text(t, "Point 1", ["Low-rank and adapters hold up", f"{min(lowad_t):.1f}–{max(lowad_t):.1f} on tweets vs {f1(fl(OOD['Full fine-tuning']['tweets']))} for full FT."])
    h.sp_text(t, "Point 2", ["Best in-domain lose most", f"The top four in-domain models drop {min(fl(r['drop']) for r in top4):.1f}–{max(fl(r['drop']) for r in top4):.1f}; largest: {mx['method'].replace(' control','')} {fl(mx['drop']):.1f}."])
    h.sp_text(t, "Point 3", [f"Zero-shot drops least ({fl(OOD['Zero-shot']['drop']):.1f})", f"But it scores only {f1(fl(OOD['Zero-shot']['tweets']))}; the lowest trained model is Prompt-Tuning at {f1(fl(OOD['Prompt-Tuning']['tweets']))}."])
    h.save(p, t)
    notes("slide27.xml", ["Q7: drop = in-domain SEntFiN test minus financial tweets macro-F1 (3-seed means; zero-shot 1 run): " +
                          "; ".join(f"{r['method']} {fl(r['drop']):.1f}" for r in OOD.values()) + f". Average {avg:.1f}.", "Source: ood_tweets.csv; chart charts/final_ood.png."])

    # ---------- 29 H3 (pills alt) ----------
    p, t = h.load("slide30.xml")
    trained = [r for k, r in PB.items() if k != "zero_shot"]
    stds = {r["key"]: fl(r["std"]) for r in trained}
    nonpre = dict(stds)
    mxk = max(nonpre, key=nonpre.get)
    h.sp_text(t, "Text 2", [f"H3: same top four with 3 seeds; spreads ≤ {nonpre[mxk]:.1f} points"])
    h.sp_text(t, "Text 5", ["Result"]); h.place(t, "Shape 3", w=1.224); h.place(t, "Text 5", w=0.824)
    h.sp_text(t, "Text 6", [f"Seeds 43 and 44 for all 14 methods at their H1 learning rate ({okc['H3']} runs; prefix re-run at lr 3e-3), so SEntFiN scores average 3 seeds."])
    cols = [["What it tested", "Is one seed enough?", "14 methods × seeds 43, 44", "Same LR as H1 (seed 42)"],
            ["Spread (std, 3 seeds)", f"Full FT ± {stds['full_ft']:.1f}, adapter ± {stds['adapter']:.1f}", f"LoRA ± {stds['lora']:.1f}, QLoRA ± {stds['qlora']:.1f}", f"LoRA + Adapter ± {stds['lora_adapter']:.1f}"],
            ["Verdict", "Seed 42 ranked the leaders right", "Gaps < 1 point are noise", f"Prefix stable at 3e-3 (± {stds['prefix']:.1f})"]]
    for i, col in enumerate(cols, 1): h.sp_text(t, f"Dataset {i}", col)
    for nm, tx in zip(["Text 11", "Text 17", "Text 21"], ["Top 4 unchanged", f"Max spread {nonpre[mxk]:.1f}", f"Prefix ± {stds['prefix']:.1f}"]):
        h.sp_text(t, nm, [tx])
    h.sp_text(t, "Metric explanation 1", ["Full FT, adapter, LoRA (AH), SimplexLoRA lead with 1 or 3 seeds."])
    h.sp_text(t, "Metric explanation 2", [f"Largest std of any method ({PB[mxk]['method']})."])
    h.sp_text(t, "Metric explanation 3", [f"Prefix-Tuning: {f1(s(PB,'prefix'))} mean over 3 seeds at lr 3e-3 ({g('Prefix-Tuning','SEntFiN (sentiment)'):.0f}% of gain)."])
    h.sp_text(t, "Text 26", ["29"])
    h.save(p, t)
    notes("slide30.xml", ["Std over 3 seeds: " + "; ".join(f"{r['method']} {fl(r['std']):.2f}" for r in trained) + ".",
                          "Seed-42 top four (H1): full FT, adapter, SimplexLoRA, LoRA (AdapterHub); 3-seed top four: full FT, adapter, LoRA (AdapterHub), SimplexLoRA."])

    # ---------- 30 H4 Dolly (chart + side) ----------
    p, t = h.load("slide36.xml")
    h.sp_text(t, "Kicker", ["RESULTS · H4: DOLLY INFORMATION EXTRACTION, 3 SEEDS"])
    h.sp_text(t, "Title", [f"H4: LoRA + Adapter beats full fine-tuning on Dolly ({f1(s(DO,'lora_adapter'))} vs {f1(s(DO,'full_ft'))} token F1)"], size=26)
    num(t, "Slide number", 30)
    h.sp_text(t, "Chart source", [f"Test token F1, mean ± std over seeds 42, 43, 44 (prefix: V2P runs at lr 3e-3)."])
    h.sp_text(t, "Scope", [f"{f1(s(DO,'full_ft'))} ± {fl(DO['full_ft']['std']):.1f} full fine-tuning", f"{f1(s(DO,'zero_shot'))} zero-shot · {len(DO) - 2} PEFT methods"])
    h.sp_text(t, "Caveats head", ["Verdict"])
    h.sp_text(t, "Caveat 1", [f"LoRA recovers {g('LoRA','Dolly (extraction)'):.0f}%, SimplexLoRA {g('SimplexLoRA','Dolly (extraction)'):.0f}%"], size=15)
    h.sp_text(t, "Caveat 2", [f"Adapter {f1(s(DO,'adapter'))} ({g('Bottleneck adapter','Dolly (extraction)'):.0f}%), QLoRA {f1(s(DO,'qlora'))} ({g('QLoRA','Dolly (extraction)'):.0f}%)"], size=15)
    h.sp_text(t, "Caveat 3", ["Prompt and prefix combos fall below zero-shot"], size=14)
    h.place(t, "Caveat 2", w=4.4)
    h.sp_text(t, "Our question", [[("Prefix-Tuning: ", {"bold": True}), (f"{f1(s(DO,'prefix'))} ± {fl(DO['prefix']['std']):.1f}, still below zero-shot ({f1(s(DO,'zero_shot'))})", {"bold": False})]])
    h.save(p, t)
    notes("slide36.xml", ["Dolly test token F1 (3 seeds): " + "; ".join(f"{r['method']} {fl(r['score']):.2f}" + (f" ± {fl(r['std']):.2f}" if r['std'] else "") for r in DO.values()) + ".",
                          "Source: main_dolly.csv, gain_recovered.csv. Chart: charts/final_dolly.png."])

    # ---------- 31 H5 DialogSum (chart + points) ----------
    p, t = h.load("slide37.xml")
    dsg = [g(m, "DialogSum (summaries)") for m in ("Bottleneck adapter", "SimplexLoRA", "DoRA", "QLoRA", "LoRA", "(IA)3")]
    h.sp_text(t, "Kicker", ["RESULTS · H5: DIALOGSUM SUMMARIES, 3 SEEDS"])
    h.sp_text(t, "Title", [f"H5: full fine-tuning leads on DialogSum ({f1(s(DS,'full_ft'))}); PEFT methods recover {min(dsg):.0f}–{max(dsg):.0f}% of the gain"], size=28)
    num(t, "Slide number", 31)
    h.sp_text(t, "Point 1", [f"Adapter best PEFT: {f1(s(DS,'adapter'))}", f"{g('Bottleneck adapter','DialogSum (summaries)'):.0f}% of full FT's gain with 0.69% of the weights."])
    h.sp_text(t, "Point 2", ["LoRA family bunched", f"SimplexLoRA {f1(s(DS,'simplexlora'))}, DoRA {f1(s(DS,'dora'))}, LoRA {f1(s(DS,'lora'))}, QLoRA {f1(s(DS,'qlora'))}."])
    h.sp_text(t, "Point 3", ["Prompt methods trail", f"Prompt {f1(s(DS,'prompt'))} ≈ zero-shot ({f1(s(DS,'zero_shot'))}); Prefix {f1(s(DS,'prefix'))} ± {fl(DS['prefix']['std']):.1f} ({g('Prefix-Tuning','DialogSum (summaries)'):.0f}% of gain)."])
    h.save(p, t)
    notes("slide37.xml", ["DialogSum test ROUGE-L, mean ± std over seeds 42, 43, 44 (zero-shot 1 run; seed-44 runs on an L40S): " + "; ".join(f"{r['method']} {fl(r['score']):.2f}" + (f" ± {fl(r['std']):.2f}" if r['std'] else "") for r in DS.values()) + ".", "Source: main_dialogsum.csv. Chart: charts/final_dialogsum.png."])

    # ---------- 32 H6 ChEBI (chart + side) ----------
    p, t = h.load("slide38.xml")
    h.sp_text(t, "Kicker", ["RESULTS · H6: CHEBI-20 MOLECULE DESCRIPTION (SEED 42)"])
    h.sp_text(t, "Title", [f"H6: ChEBI-20 shows the biggest gap: LoRA recovers {g('LoRA','ChEBI-20 (molecules)'):.0f}%, the adapter {g('Bottleneck adapter','ChEBI-20 (molecules)'):.0f}%"], size=26)
    num(t, "Slide number", 32)
    h.sp_text(t, "Chart source", ["Test ROUGE-L, seed 42 (SMILES string → English description)."])
    h.sp_text(t, "Scope", [f"{f1(s(CH,'full_ft'))} full fine-tuning", f"{f1(s(CH,'zero_shot'))} zero-shot · {len(CH) - 2} PEFT methods"])
    h.sp_text(t, "Caveats head", ["Verdict"])
    gap = s(CH, "full_ft") - max(s(CH, k) for k in CH if k not in ("full_ft", "zero_shot"))
    h.sp_text(t, "Caveat 1", [f"Every PEFT method trails by {gap:.1f}+ points"], size=15)
    h.sp_text(t, "Caveat 2", [f"Adapter {f1(s(CH,'adapter'))} and (IA)3 {f1(s(CH,'ia3'))} lead PEFT"], size=15)
    h.sp_text(t, "Caveat 3", [f"QLoRA {f1(s(CH,'qlora'))} beats LoRA {f1(s(CH,'lora'))} here"], size=15)
    h.sp_text(t, "Our question", [[("Prompt-Tuning ", {"bold": True}), (f"{f1(s(CH,'prompt'))}; Prefix {f1(s(CH,'prefix'))} ({g('Prefix-Tuning','ChEBI-20 (molecules)'):.0f}%)", {"bold": False})]])
    h.save(p, t)
    notes("slide38.xml", ["ChEBI-20 test ROUGE-L, seed 42: " + "; ".join(f"{r['method']} {fl(r['score']):.2f}" for r in CH.values()) + ".", "Source: main_chebi.csv. Chart: charts/final_chebi.png."])

    # ---------- 33 gain recovered table ----------
    p, t = h.load("slide39.xml")
    cols4 = ["SEntFiN (sentiment)", "Dolly (extraction)", "DialogSum (summaries)", "ChEBI-20 (molecules)"]
    others = [g("LoRA", c) for c in cols4[:3]]
    h.sp_text(t, "Text 5", ["Q8 · gain recovered"])
    h.sp_text(t, "Text 6", [f"Q8: LoRA gets {g('LoRA', cols4[3]):.0f}% on ChEBI-20, {sum(others)/3:.0f}% elsewhere"])
    head = [dict(text=x, fill="35CFDF", color="1F1F1F", bold=True, size=12) for x in ("Method", "SEntFiN", "Dolly", "DialogSum", "ChEBI-20")]
    spec = [("head", head)]
    order = sorted(GR.values(), key=lambda r: -fl(r[cols4[0]]))
    for i, r in enumerate(order):
        base = "FFFFFF" if i % 2 == 0 else "F4F7F9"
        row = [dict(text=r[""].replace(" control", ""), fill=base, color="404040", bold=True, size=11)]
        for c in cols4:
            v = fl(r[c])
            hl = r[""] == "LoRA" and c == cols4[3]
            row.append(dict(text=f"{v:.0f}%".replace("-0%", "0%") if v is not None else "–", fill=TEAL if hl else base,
                            color=WHITE if hl else ("404040" if v is not None else "94A3B8"), bold=hl, size=11))
        spec.append(("body", row))
    rebuild_table(t, "Comparison Table", [3.4, 2.2, 2.2, 2.2, 2.2], spec, {"head": 0.36, "body": 0.285}, y=1.68)
    fn = h.shape(t, "H1 footnote")
    x = fn.find("p:spPr/a:xfrm", ns); x.find("a:off", ns).set("y", str(int(6.12 * EMU)))
    set_text1(fn.find("p:txBody", ns), ["Gain recovered = (method − zero-shot) / (full FT − zero-shot) on each test metric: SEntFiN macro-F1, Dolly token F1, DialogSum and ChEBI-20 ROUGE-L. Over 100% beats full FT; below 0% is under zero-shot.",
                                        "– = not in that plan (DialogSum and ChEBI-20 ran the 9 main methods). SEntFiN, Dolly and DialogSum: 3-seed means; ChEBI-20: seed 42."], size=10, color=MUTED)
    h.sp_text(t, "Text 17", ["33"])
    h.save(p, t)
    notes("slide39.xml", ["Source: gain_recovered.csv (notebook 5). Q8 draft answer: LoRA recovers 63% on ChEBI-20 vs 97% SEntFiN, 86% Dolly, 92% DialogSum."])

    # ---------- 34 H7 memory (figure + caption) ----------
    p, t = h.load("slide40.xml")
    bsz = ["batch 8", "batch 16", "batch 32"]
    q_vs_l = [100 * (1 - fl(MEM["QLoRA"][b]) / fl(MEM["LoRA"][b])) for b in bsz]
    l_vs_f = [100 * (1 - fl(MEM["LoRA"][b]) / fl(MEM["Full fine-tuning"][b])) for b in bsz]
    h.sp_text(t, "Slide title", [f"Memory: QLoRA saves only {min(q_vs_l):.0f}–{max(q_vs_l):.0f}% memory over LoRA; LoRA uses {min(l_vs_f):.0f}–{max(l_vs_f):.0f}% less than full fine-tuning"], size=26)
    h.sp_text(t, "Figure citation", [f"Peak GPU memory over 100 training steps on Summaries (DialogSum), one 24 GB GPU; no run ran out of memory. At batch 16: full FT {fl(MEM['Full fine-tuning']['batch 16']):,.0f} MB, LoRA {fl(MEM['LoRA']['batch 16']):,.0f} MB, QLoRA {fl(MEM['QLoRA']['batch 16']):,.0f} MB.",
                                     "FLAN-T5-small has only 77M weights, so most memory likely goes to activations; storing the frozen base in 4 bits saves little at this size."], size=11, color="64748B")
    h.save(p, t)
    notes("slide40.xml", ["memory_vs_batch.csv: " + "; ".join(f"{k}: " + "/".join(f"{fl(v[b]):,.0f}" for b in bsz) for k, v in MEM.items()) + " MB at batch 8/16/32.", "Chart: charts/final_memory.png."])

    # ---------- 35 H8 speed (chart + points) ----------
    p, t = h.load("slide41.xml")
    low = ["lora", "dora", "simplexlora", "ia3", "qlora"]
    h.sp_text(t, "Kicker", ["RESULTS · INFERENCE SPEED, MERGED VS UNMERGED"])
    h.sp_text(t, "Title", [f"Speed: merging removes the adapter slowdown ({min(mg[k] for k in low):.2f}–{max(mg[k] for k in low):.2f}× base); unmerged QLoRA is slowest ({un['qlora']:.2f}×)"], size=28)
    num(t, "Slide number", 35)
    h.sp_text(t, "Point 1", ["Merge low-rank adapters", f"Merged LoRA {mg['lora']:.2f}×, DoRA {mg['dora']:.2f}×, SimplexLoRA {mg['simplexlora']:.2f}×, (IA)3 {mg['ia3']:.2f}× (SEntFiN, batch 1)."])
    h.sp_text(t, "Point 2", ["Combinations stay slower", f"Merged LoRA + Prefix {mg['lora_prefix']:.2f}×, LoRA + Adapter {mg['lora_adapter']:.2f}×, AdapterHub LoRA {mg['lora_ah']:.2f}×."])
    within = all(abs(v - 1) <= 0.15 for v in mgd.values())
    h.sp_text(t, "Point 3", ["DialogSum agrees", ("All merged models are within 15% of the base" if within else "Most merged models are near base speed") + f"; {okc['H8']} of 30 timings ran."])
    h.save(p, t)
    notes("slide41.xml", ["Forward time vs base (SEntFiN, batch 1): unmerged " + "; ".join(f"{k} {v:.2f}" for k, v in un.items()) + "; merged " + "; ".join(f"{k} {v:.2f}" for k, v in mg.items()) + ".",
                          "DialogSum merged: " + "; ".join(f"{k} {v:.2f}" for k, v in mgd.items()) + ". Some timings used untrained same-architecture stand-in models (speed does not depend on weight values).",
                          "Source: speed_sentfin.csv, speed_dialogsum.csv. Chart: charts/final_speed.png."])

    # ---------- 36 SimplexLoRA ranks (formula layout) ----------
    p, t = h.load("slide34.xml")
    tr = [int(r["total_rank"]) for r in RK]; lg = [int(r["largest"]) for r in RK]; es = [fl(r["encoder_share"]) for r in RK]
    ss = [fl(r["search_seconds"]) for r in RK]; rem = sum(int(r["removed"]) for r in RK)
    dlt = [round(g("SimplexLoRA", c), 1) - round(g("LoRA", c), 1) for c in cols4]
    h.sp_text(t, "Text 2", [f"SimplexLoRA beats LoRA on all four datasets"], size=30)
    h.sp_text(t, "Text 5", ["Result"])
    h.sp_text(t, "Text 6", ["Answers slide 11's question on a 77M model: the rank search barely trims the budget, but the reshaped ranks help most on Dolly and ChEBI-20."])
    cols = [["Rank budget", f"Total rank {min(tr)}–{max(tr)} of 384", f"{'No' if rem == 0 else rem} adapter{'' if rem == 1 else 's'} removed on any dataset", f"Search takes {min(ss):.0f}–{max(ss):.0f} s"],
            ["Where rank goes", f"Largest single rank {min(lg)}–{max(lg)}", f"Encoder share {100*min(es):.0f}–{100*max(es):.0f}%", "The rest goes to the decoder"],
            ["Vs LoRA (gain recovered)", f"SEntFiN {g('SimplexLoRA',cols4[0]):.1f}% vs {g('LoRA',cols4[0]):.1f}%", f"Dolly {g('SimplexLoRA',cols4[1]):.1f}% vs {g('LoRA',cols4[1]):.1f}%", f"ChEBI-20 {g('SimplexLoRA',cols4[3]):.1f}% vs {g('LoRA',cols4[3]):.1f}%"]]
    for i, col in enumerate(cols, 1): h.sp_text(t, f"Dataset {i}", col)
    h.sp_text(t, "QLoRA forward pass", ["SimplexLoRA − LoRA:  " + "  ·  ".join(f"{d:+.1f}" for d in dlt) + "  points of gain recovered"], size=19)
    h.sp_text(t, "QLoRA formula key", [f"SEntFiN · Dolly · DialogSum · ChEBI-20. Same budget as LoRA: {fl(PB['simplexlora']['pct_trainable']):.2f}% vs {fl(PB['lora']['pct_trainable']):.2f}% of the weights trainable."])
    h.sp_text(t, "Text 26", ["36"])
    h.save(p, t)
    notes("slide34.xml", ["simplexlora_ranks.csv: " + "; ".join(f"{r['dataset']} total {r['total_rank']}, removed {r['removed']}, largest {r['largest']}, encoder share {fl(r['encoder_share']):.2f}, search {fl(r['search_seconds']):.1f} s" for r in RK) + ".",
                          "Gain recovered from gain_recovered.csv. Notebook 5 sections Q2/Q4/Q5/Q6 have no results because plans H9b–H9e were not run."])

    # ---------- 37 conclusions ----------
    p, t = h.load("slide28.xml")
    lf = [g(m, c) for m in ("LoRA", "DoRA", "QLoRA", "SimplexLoRA") for c in cols4[:3]]
    h.sp_text(t, "Kicker", ["CONCLUSIONS"])
    h.sp_text(t, "Title", ["PEFT nearly matches full fine-tuning, except on molecule description"], size=28)
    num(t, "Slide number", 37)
    h.sp_text(t, "TextBox 7", [f"Adapter {f1(s(PB,'adapter'))} vs full FT {f1(s(PB,'full_ft'))} on SEntFiN; LoRA + Adapter beats full FT on Dolly ({f1(s(DO,'lora_adapter'))} vs {f1(s(DO,'full_ft'))})."], size=14)
    h.sp_text(t, "TextBox 11", [f"LoRA family: {min(lf):.0f}–{max(lf):.0f}% of the gain on three datasets with <0.5% of weights; base speed once merged."], size=14)
    h.sp_text(t, "TextBox 15", [f"ChEBI-20: LoRA {g('LoRA',cols4[3]):.0f}%, best PEFT {max(g(m,cols4[3]) for m in LOWAD):.0f}%. Prompt methods trail; QLoRA saves just {min(q_vs_l):.0f}–{max(q_vs_l):.0f}% memory."], size=14)
    h.sp_text(t, "Watch-outs", [[("Watch-outs: ", {"bold": True}),
        ("one model size (77M); ChEBI-20 uses one seed; prefix's LR was re-chosen after H1 and it stays below zero-shot on Dolly; the H9b–H9e studies (rank, virtual tokens, data size, forgetting) were not run.", {"bold": False})]], size=15)
    h.save(p, t)
    notes("slide28.xml", ["Conclusions computed from notebook 5 tables (main_*.csv, gain_recovered.csv, memory_vs_batch.csv, speed_*.csv)."])

    # ---------- 38 caveats (dark table) ----------
    p, t = h.load("slide42.xml")
    h.sp_text(t, "Slide title", ["Caveats and limitations"])
    h.sp_text(t, "Slide subtitle", ["What the results above do and do not cover."])
    CV = [("Prefix LR re-chosen", "lr 1e-2 (H1 pick) diverged on long tasks; 3e-3 chosen on validation averaged over all 4 datasets (31.7 vs 29.2 for 1e-3)", "Not the SEntFiN-only H1 rule"),
          ("Prefix on Dolly", f"Prefix-family methods stay below zero-shot ({f1(s(DO,'zero_shot'))}) on Dolly", "A real finding, not a bug"),
          ("H8 coverage", "6 of 30 combinations not run: no DialogSum model for those methods", "DialogSum speed covers 9 methods"),
          ("H8 stand-in models", "Some timings used untrained models with the same architecture", "Speed does not depend on weight values"),
          ("H7 hardware", "Measured on a 24 GB RTX 4090, not a 16 GB T4", "No out-of-memory seen; T4 limit untested"),
          ("Mixed compute", "Colab T4, Kaggle T4, RunPod RTX 4090; DialogSum seed-44 runs on an L40S", "Memory/time partly blank for T4 runs; scores unaffected"),
          ("Seeds", "ChEBI-20 (H6) still uses seed 42 only", "Small gaps there may be noise"),
          ("Scope", "H9b–H9e (rank, virtual tokens, data size, forgetting) not run; notebook 5 Q2, Q4, Q5, Q6 empty", "Future work")]
    spec = [("head", [dict(text=x, fill="101C2C", color="F9FCFB", bold=True, size=13) for x in ("Caveat", "Detail", "Effect on results")])]
    for i, (a, b, c) in enumerate(CV):
        fill = "EFEEE7" if i % 2 == 0 else "FFFFFF"
        spec.append(("body", [dict(text=a, fill=fill, color="101C2C", bold=True, size=11.5), dict(text=b, fill=fill, color="101C2C", bold=False, size=11.5),
                              dict(text=c, fill=fill, color=TEAL, bold=False, size=11.5)]))
    rebuild_table(t, "Table 1", [2.3, 6.0, 3.5], spec, {"head": 0.38, "body": 0.42})
    h.sp_text(t, "Common evaluation rule", ["Scores are test-set metrics after picking each method's LR on validation (H1; prefix re-chosen as above). Sources: runs_final.jsonl and notebook 5 v2."], size=12)
    h.save(p, t)
    notes("slide42.xml", ["Caveats from the run logs and notebook 5 v2: prefix LR re-check (V2P plans), DialogSum seeds 43/44 (V2D plans; seed 44 on an L40S); H8 and H7 details from the run records (host, GPU)."])

    # ---------- 39 links (formula layout) ----------
    p, t = h.load("slide31.xml")
    h.sp_text(t, "Text 2", ["Artifacts and links"])
    h.sp_text(t, "Text 5", ["Links"])
    h.sp_text(t, "Text 6", ["Everything behind these slides is in the project's Google Drive (blue text is clickable)."])
    cols = [["Results data", "runs_final.jsonl", "runs.jsonl (Drive log)", f"{nexp} runs + {okc['smoke']} smoke tests"],
            ["Analysis", "Executed notebook 5 (v2)", "final_outputs_v2 folder"],
            ["Model outputs", "Predictions folder", "Test answers for every run"]]
    for i, col in enumerate(cols, 1): h.sp_text(t, f"Dataset {i}", col)
    h.sp_text(t, "QLoRA forward pass", [f"4 datasets  ·  14 methods  ·  8 plans + follow-ups  ·  {nexp} runs"], size=22)
    h.sp_text(t, "QLoRA formula key", [f"runs_final.jsonl: {LINKS['runs_final']}", f"runs.jsonl: {LINKS['runs']}", f"Notebook 5 v2: {LINKS['nb5']}", f"final_outputs_v2: {LINKS['outputs']}", f"Predictions: {LINKS['preds']}"], size=10, color="0B7F8F")
    h.place(t, "QLoRA formula key", h=1.0)
    h.sp_text(t, "Text 26", ["39"])
    h.save(p, t)
    notes("slide31.xml", [f"{k}: {v}" for k, v in LINKS.items()])
    # stale page numbers inherited from the template
    for f, shp, n in [("slide12.xml", "Text 26", "12"), ("slide14.xml", "Text 26", "14"), ("slide15.xml", "Text 26", "15"), ("slide16.xml", "Text 17", "16"), ("slide21.xml", "Text 28", "21")]:
        p, t = h.load(f); h.sp_text(t, shp, [n]); h.save(p, t)
    _g = dict(globals()); _g.update(locals())
    exec(open(h.W / "compare_fill.py").read(), _g)
    print("text pass done")

GRK = {"adapter": "Bottleneck adapter", "dora": "DoRA", "ia3": "(IA)3", "lora": "LoRA", "qlora": "QLoRA", "simplexlora": "SimplexLoRA",
       "lora_ah": "LoRA (AdapterHub control)"}
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pictures": pictures(sys.argv[2], sys.argv[3])
    else: text_pass()
