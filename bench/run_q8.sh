#!/usr/bin/env bash
O=~/livex/out/clips_Q8_0; mkdir -p $O
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $O/vram_mb.txt; sleep 1; done ) & S=$!
~/livex/run_clips.sh Q8_0 /mnt/c/livex_minicpm/chunks2 $O "persona*"
for g in "vision_0*" "negative_0*" "latency_qa" "gesture_*"; do ~/livex/run_clips.sh Q8_0 /mnt/c/livex_minicpm/chunks $O "$g"; done
kill $S; echo "peak_vram_mb=$(sort -n $O/vram_mb.txt | tail -1)"; echo ALL_DONE