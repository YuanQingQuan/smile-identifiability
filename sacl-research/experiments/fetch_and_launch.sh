#!/bin/bash
# Fetch relay artifacts -> preprocess -> smoke validate -> launch parallel matrix
set -e
cd "$(dirname "$0")/.."
mkdir -p data/raw
echo "[1/4] downloading artifacts"
for art in esa-mission1-select esa-mission2-select; do
  if [ ! -d "data/art_$art" ]; then
    mkdir -p "data/art_$art"
    gh api "/repos/YuanQingQuan/smile-identifiability/actions/artifacts" \
      --jq ".artifacts[] | select(.name==\"$art\" and .expired==false) | .id" | head -1 > /tmp/artid
    AID=$(cat /tmp/artid)
    if [ -z "$AID" ]; then echo "artifact $art not available yet"; exit 1; fi
    curl -sL -H "Authorization: token $(gh auth token)" \
      "https://api.github.com/repos/YuanQingQuan/smile-identifiability/actions/artifacts/$AID/zip" \
      -o "data/art_$art.zip"
    cd "data/art_$art" && unzip -oq "../art_$art.zip" && cd ../..
    echo "$art extracted"
  fi
done
echo "[2/4] arranging raw mission dirs"
python3 - <<'PYEOF'
import os, shutil, glob
for art, mission in [("esa-mission1-select","ESA-Mission1"),("esa-mission2-select","ESA-Mission2")]:
    dst = f"data/raw/{mission}"
    os.makedirs(dst, exist_ok=True)
    # find extracted content regardless of nesting
    root = f"data/art_{art}"
    for p in glob.glob(root+"/**", recursive=True):
        b = os.path.basename(p)
        if os.path.isfile(p) and (b.startswith("channel_") or b in ("labels.csv","anomaly_types.csv")):
            target = os.path.join(dst, b)
            if b.startswith("channel_") and b.endswith(".zip"):
                os.makedirs(os.path.join(dst,"channels"), exist_ok=True)
                target = os.path.join(dst,"channels",b)
            if not os.path.exists(target):
                shutil.copy(p, target)
    print(mission, "files:", len(os.listdir(dst)), os.listdir(dst)[:8])
PYEOF
echo "[3/4] preprocessing"
python sacl/preprocessing.py 2>&1 | tail -5
echo "[4/4] launching matrix shards"
for k in 0 1 2 3 4 5; do
  if [ -f "results/shards/shard$k.txt" ]; then
    nohup python experiments/run_matrix.py --jobs-file "results/shards/shard$k.txt" \
      > "results/logs/shard$k.log" 2>&1 &
    echo "shard$k pid=$!"
  fi
done
echo "launched. monitor with: tail -f results/logs/shard*.log"
