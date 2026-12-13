"""Split a test clip (mp4 + audio) into the per-second jpg/wav pairs that llama.cpp-omni's
duplex tools read (<prefix>NNNN.jpg / <prefix>NNNN.wav, 16 kHz mono, 1.0 s each).

Chunk k covers clip time [k, k+1). Its frame is taken at k+0.9 s, the latest frame available when the
chunk is pushed, which matches a live 1 fps camera feed.

Usage: python clip_to_chunks.py <clip.mp4|dir> <out_dir>
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def convert(mp4: Path, out_root: Path):
    name = mp4.stem
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    wav_all = out / "_full.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-ac", "1", "-ar", str(SR), str(wav_all)],
                   check=True)
    y, _ = sf.read(wav_all, dtype="float32")
    n = int(np.ceil(len(y) / SR))
    y = np.pad(y, (0, n * SR - len(y)))
    for k in range(n):
        sf.write(out / f"{name}_{k:04d}.wav", y[k * SR:(k + 1) * SR], SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{k + 0.9:.2f}", "-i", str(mp4),
                        "-frames:v", "1", "-q:v", "2", str(out / f"{name}_{k:04d}.jpg")], check=True)
    wav_all.unlink()
    ann = mp4.with_suffix(".json")
    if ann.exists():
        (out / "ann.json").write_text(ann.read_text(encoding="utf-8"), encoding="utf-8")
    (out / "n_chunks.txt").write_text(str(n))
    return name, n


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    clips = sorted(src.glob("*.mp4")) if src.is_dir() else [src]
    for c in clips:
        print(*convert(c, dst))
