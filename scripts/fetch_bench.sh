#!/usr/bin/env bash
# Fetch the two benchmark samples into bench/ (git-ignored). The datasets are not ours:
#   GNHK (GoodNotes, CC-BY-4.0)  https://www.goodnotes.com/gnhk  (mirror on Hugging Face: aryaman27/goodnotes-handwritten-dataset)
#   OmniDocBench (opendatalab)   https://huggingface.co/datasets/opendatalab/OmniDocBench  (check its licence before any reuse)
set -euo pipefail
cd "$(dirname "$0")/.."
GNHK=https://huggingface.co/datasets/aryaman27/goodnotes-handwritten-dataset/resolve/main/test_data/test
OMNI=https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/main

mkdir -p bench/gnhk bench/omnidoc/images
while read -r n; do
  for ext in jpg json; do
    [ -s "bench/gnhk/$n.$ext" ] || curl -fsSL "$GNHK/$n.$ext" -o "bench/gnhk/$n.$ext"
  done
done < benchmarks/gnhk_images.txt
echo "GNHK: $(ls bench/gnhk/*.jpg | wc -l) images"

[ -s bench/omnidoc/OmniDocBench.json ] || curl -fsSL "$OMNI/OmniDocBench.json" -o bench/omnidoc/OmniDocBench.json
while read -r f; do
  enc=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$f")
  [ -s "bench/omnidoc/images/$f" ] || curl -fsSL "$OMNI/images/$enc" -o "bench/omnidoc/images/$f" || echo "skip $f"
done < benchmarks/omnidoc_pages.txt
python3 -I - bench/omnidoc/OmniDocBench.json benchmarks/omnidoc_pages.txt bench/omnidoc/sample.json <<'PY'
import json, sys
src, names, dst = sys.argv[1:]
want = set(open(names).read().split("\n")) - {""}
pages = [p for p in json.load(open(src)) if p["page_info"]["image_path"].split("/")[-1] in want]
json.dump(pages, open(dst, "w"))
print(f"OmniDocBench: {len(pages)} pages")
PY
