#!/usr/bin/env bash
# Run the official llama.cpp-omni duplex profiler and its analyzer for one GGUF quant.
# Usage: run_perf_duplex.sh <quant: Q4_K_M|Q8_0|F16> <out_dir> [extra perf-duplex args...]
set -uo pipefail
Q=${1:-Q4_K_M}; O=${2:-$HOME/livex/out/perf_$Q}; shift 2 || true
MODELS=${MODELS:-/mnt/c/livex_minicpm/models/MiniCPM-o-4_5-gguf}
REPO=${REPO:-$HOME/livex/llama.cpp-omni}
mkdir -p "$O"
cd "$REPO"
nvidia-smi --query-gpu=name,memory.used,memory.total,power.draw --format=csv > "$O/gpu_before.csv"
( while sleep 1; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader; done ) > "$O/gpu_trace.csv" &
MON=$!
timeout 1200 ./build/bin/llama-omni-perf-duplex -m "$MODELS/MiniCPM-o-4_5-$Q.gguf" \
  --out-json "$O/perf_report.json" -o "$O" "$@" > "$O/run.log" 2>&1
echo "perf_rc=$?"
kill $MON 2>/dev/null
tr -d '\r' < tools/omni/perf/analyze_perf.py > /tmp/analyze_perf.py
python3 /tmp/analyze_perf.py "$O/perf_report.json" --interval-ms 1000 --md "$O/perf_report.md"
echo "analyze_rc=$?"
echo "peak_vram_mib=$(cut -d, -f2 "$O/gpu_trace.csv" | tr -dc '0-9\n' | sort -n | tail -1)"
