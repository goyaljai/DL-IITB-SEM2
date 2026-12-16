#!/bin/bash
# Usage: ./finish.sh 4   -> peft-project-results-v4.pptx/.pdf (run after ./rebuild.sh)
set -e
cd "$(dirname "$0")"; export PATH=/opt/sand/sand-host/officekit-ts/bin:$PATH
V=$1; OUT=peft-project-results-v$V
office pptx clean unpacked >/dev/null
office pack unpacked $OUT.pptx --original start.pptx >/dev/null
office validate $OUT.pptx --repair | tail -1
office validate $OUT.pptx --original start.pptx | tail -2
rm -rf renders/final-v$V && office render $OUT.pptx renders/final-v$V >/dev/null
cp renders/final-v$V/*.pdf $OUT.pdf
office pptx thumbnail-grid $OUT.pptx renders/final-v$V/grid.jpg --cols 4 --per-grid 20 >/dev/null
