#!/usr/bin/env bash
# retry a v4 launch: RTX 4090 first (12 tries, 1/min), then any of the preferred GPUs
cd /workspace/runpod
k=$1
ART=$(python3 -c "import json;print(' '.join(json.load(open('/workspace/sentfin/jobs/fg_artifacts.json'))))")
PL=$(python3 -c "import json;print(' '.join(json.load(open('/workspace/sentfin/jobs/pods.json'))['v4-$k']['plans']))")
EXTRA=""; [ $k = fg ] && EXTRA="--art-only $ART"
for i in $(seq 1 20); do
  if [ $i -le 12 ]; then
    python3 v4/launch_v4.py v4-$k --plans $PL --custom v4/custom_v4-$k.json --runs-file v4/start_runs.jsonl --max-age-min 100000000 --gpu "NVIDIA GeForce RTX 4090" $EXTRA >> logs/v4/launch_$k.log 2>&1 && exit 0
  else
    python3 v4/launch_v4.py v4-$k --plans $PL --custom v4/custom_v4-$k.json --runs-file v4/start_runs.jsonl --max-age-min 100000000 --gpu "NVIDIA GeForce RTX 4090" --gpu "NVIDIA L40S" --gpu "NVIDIA RTX 6000 Ada Generation" --gpu "NVIDIA RTX A6000" --gpu "NVIDIA GeForce RTX 3090" $EXTRA >> logs/v4/launch_$k.log 2>&1 && exit 0
  fi
  grep -q "created dlendsem" logs/v4/launch_$k.log && exit 1
  sleep 60
done
