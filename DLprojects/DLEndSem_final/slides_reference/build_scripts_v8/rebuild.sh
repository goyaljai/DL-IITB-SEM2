#!/bin/bash
# Full v3 pipeline from start.pptx (idempotent).
set -e
cd "$(dirname "$0")"; export PATH=/opt/sand/sand-host/officekit-ts/bin:$PATH
rm -rf unpacked && office unpack start.pptx unpacked >/dev/null
python3 reorder.py "$PWD" $(for i in $(seq 1 27); do echo slide$i.xml; done) slide29.xml slide30.xml slide25.xml slide27.xml slide25.xml slide24.xml slide26.xml slide27.xml slide34.xml slide28.xml slide23.xml slide31.xml | grep -E "removed|slide (2[2-9]|3[0-9])"
# sources (v5+: runs_final.jsonl + notebook 5 v2 tables); override with RUNS=... TABLES=...
# RESULTS=/workspace/nb5run/results_v3 ./rebuild.sh  -> newest runs_final*.jsonl (e.g. runs_final_v3.jsonl) + tables/ in that folder
RESULTS=${RESULTS:-/workspace/nb5run/results_v2}
RUNS=${RUNS:-$(ls "$RESULTS"/runs_final*.jsonl | sort | tail -1)}; TABLES=${TABLES:-$RESULTS/tables}
echo "sources: $RUNS + $TABLES"
cp "$RUNS" runs_current.jsonl && cp "$TABLES"/*.csv charts/
rm -f charts/proof.md; [ -f "$RESULTS/PROOF.md" ] && cp "$RESULTS/PROOF.md" charts/proof.md || true
python3 make_results.py runs_current.jsonl charts >/dev/null
python3 make_final_charts.py
python3 make_comparison.py
python3 make_compare_charts.py
python3 fill_g1.py >/dev/null
# v6 final-study order: setup + techniques, comparison section, detailed questions, conclusions, appendix (drops proposal architecture/plan, status, H1 sweep, H2 slides)
python3 reorder.py "$PWD" $(for i in $(seq 1 17); do echo slide$i.xml; done) slide20.xml slide20.xml slide21.xml slide22.xml slide39.xml slide25.xml slide36.xml slide37.xml slide38.xml slide26.xml slide20.xml slide27.xml slide30.xml slide40.xml slide41.xml slide34.xml slide28.xml slide42.xml slide31.xml slide39.xml slide39.xml | grep -E "removed|slide (19|2[0-9]|3[0-9]):"
# v6.1: "Why these results" slide (copy of the decision-list layout, becomes slide47.xml) just before Conclusions
python3 reorder.py "$PWD" $(for i in $(seq 1 17); do echo slide$i.xml; done) slide20.xml slide43.xml slide21.xml slide22.xml slide39.xml slide25.xml slide36.xml slide37.xml slide38.xml slide26.xml slide44.xml slide27.xml slide30.xml slide27.xml slide27.xml slide27.xml slide27.xml slide40.xml slide41.xml slide34.xml slide44.xml slide28.xml slide42.xml slide31.xml slide45.xml slide46.xml | grep -E "removed|slide (3[0-9]|4[0-9]):"
python3 final_fill.py
office pack unpacked preview.pptx >/dev/null
python3 final_fill.py pictures preview.pptx preview.pptx
office validate preview.pptx --repair | tail -1
rm -rf unpacked && office unpack preview.pptx unpacked >/dev/null
# v4+: light consistent theme (same backgrounds, title style/position, cards, tables, page numbers)
python3 theme.py "$PWD"
python3 text_fixes_v8.py unpacked
office pack unpacked preview.pptx >/dev/null
