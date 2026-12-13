#!/usr/bin/env bash
# Run every chunked test clip through llama.cpp-omni's duplex profiler (real-time 1 s pacing).
# Usage: run_clips_llamacpp.sh <quant> <chunks_dir> <out_root> [clip-name-glob] [extra perf args...]
set -uo pipefail
Q=${1:-Q4_K_M}; CH=${2:-/mnt/c/livex_minicpm/chunks}; OUT=${3:-$HOME/livex/out/clips_$Q}; GLOB=${4:-*}
shift 4 2>/dev/null || shift $#
SRC=/mnt/c/livex_minicpm/models/MiniCPM-o-4_5-gguf
DST=$HOME/livex/models/MiniCPM-o-4_5-gguf
REPO=$HOME/livex/llama.cpp-omni
mkdir -p "$DST" "$OUT"
# Local copy of the GGUF set (WSL ext4 is far faster than /mnt/c for repeated loads)
for f in "MiniCPM-o-4_5-$Q.gguf" audio tts token2wav-gguf vision; do
  [ -e "$DST/$f" ] || cp -r "$SRC/$f" "$DST/"
done
cd "$REPO"
for d in "$CH"/$GLOB/; do
  name=$(basename "$d"); n=$(cat "$d/n_chunks.txt")
  o="$OUT/$name"; mkdir -p "$o"
  if [ -s "$o/perf_report.json" ]; then echo "skip $name"; continue; fi
  cp "$d/ann.json" "$o/" 2>/dev/null
  t0=$(date +%s)
  # Persona clips carry a system prompt (needs patch_llamacpp_sysprompt.py applied to the build)
  export OMNI_DUPLEX_SYSTEM="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('system',''))" "$d/ann.json" 2>/dev/null)"
  timeout 900 ./build/bin/llama-omni-perf-duplex -m "$DST/MiniCPM-o-4_5-$Q.gguf" \
     --test "$d/${name}_" "$n" --out-json "$o/perf_report.json" -o "$o" "$@" > "$o/run.log" 2>&1
  echo "$name rc=$? chunks=$n wall=$(( $(date +%s) - t0 ))s"
done
