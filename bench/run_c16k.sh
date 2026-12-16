#!/usr/bin/env bash
O=~/livex/out/clips_Q4_K_M_c16k; mkdir -p $O
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $O/vram_mb.txt; sleep 1; done ) & S=$!
for g in "memory*" ; do ~/livex/run_clips.sh Q4_K_M /mnt/c/livex_minicpm/chunks2 $O "$g" -c 16384; done
~/livex/run_clips.sh Q4_K_M /mnt/c/livex_minicpm/chunks $O "distract_tv" -c 16384
kill $S; echo "peak_vram_mb=$(sort -n $O/vram_mb.txt | tail -1)"; echo ALL_DONE