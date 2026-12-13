"""Full-duplex benchmark harness for MiniCPM-o 4.5 (PyTorch / official `as_duplex` API).

Feeds a clip (mp4 with audio, or frames dir + wav) through the duplex loop one 1-second chunk at a
time and records, for every chunk: compute time, LISTEN/SPEAK decision, emitted text and audio.

Real-time simulation: chunk k becomes available at wall time (k+1) s, when its 1 s of audio has been
captured. Processing starts at max(arrival_k, finish_{k-1}). So if the model is slower than real time,
lag accumulates exactly as it would live. The "playback time" of a chunk's audio is its finish time.

With an annotation file, each user utterance is scored for:
  * response latency = first emitted audio time after the utterance ends - utterance end
  * answer text (concatenated speak text until end_of_turn) vs expected keywords
  * talk-over: model speaking while the user is still speaking

Usage:
  python duplex_harness.py --model <path> --clip data/clips/obj_01.mp4 \
      --ann data/clips/obj_01.json --out results/pt_bf16/obj_01 [--system "..."] [--ref-audio x.wav]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np


def load_model(model_path: str, dtype: str, sliding_window: str):
    import torch
    from transformers import AutoModel

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "auto": "auto"}[dtype]
    model = AutoModel.from_pretrained(
        model_path, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch_dtype
    )
    model.eval().cuda()
    kw = {}
    if sliding_window != "off":
        kw["sliding_window_mode"] = sliding_window
    return model.as_duplex(**kw)


def score_utterances(ann: dict, chunks: list[dict]) -> list[dict]:
    """Match each annotated user utterance with the model's next spoken turn."""
    out = []
    utts = [e for e in ann.get("events", []) if e.get("type") == "user_utterance"]
    for i, u in enumerate(utts):
        next_start = utts[i + 1]["start"] if i + 1 < len(utts) else float("inf")
        # Speak chunks whose input window ends after (utterance end - 0.5 s) and before the next utterance.
        cand = [c for c in chunks if not c["is_listen"] and c["input_end_s"] > u["end"] - 0.5
                and c["input_end_s"] <= next_start + 1.0]
        talk_over = [c for c in chunks if not c["is_listen"] and u["start"] + 1.0 < c["input_end_s"] <= u["end"]]
        rec = {"id": u.get("id", i), "text": u.get("text"), "start": u["start"], "end": u["end"],
               "talk_over_chunks": len(talk_over)}
        if not cand:
            rec.update(answered=False, latency_s=None, answer="", correct=None)
        else:
            first = cand[0]
            first_audio_t = next((c["finish_wall_s"] for c in cand if c["audio_s"] > 0), None)
            answer, prev = [], None
            for c in cand:
                if prev is not None and c["chunk_idx"] != prev + 1:
                    break
                answer.append(c["text"])
                prev = c["chunk_idx"]
                if c["end_of_turn"]:
                    break
            answer_txt = "".join(answer).strip()
            exp = u.get("expect") or []
            neg = u.get("reject") or []
            correct = None
            if exp:
                hit = any(re.search(rf"\b{re.escape(k)}", answer_txt, re.I) for k in exp)
                bad = any(re.search(rf"\b{re.escape(k)}", answer_txt, re.I) for k in neg)
                correct = bool(hit and not bad)
            rec.update(answered=True,
                       latency_s=None if first_audio_t is None else round(first_audio_t - u["end"], 3),
                       latency_text_s=round(first["finish_wall_s"] - u["end"], 3),
                       answer=answer_txt, correct=correct)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--clip", required=True, help="mp4 with audio track")
    ap.add_argument("--ann", help="annotation json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default="Streaming Omni Conversation.")
    ap.add_argument("--ref-audio", default=None, help="voice reference wav (16 kHz mono ok)")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--stack-frames", type=int, default=1, help="5 = high-refresh mode")
    ap.add_argument("--max-slice-nums", type=int, default=1)
    ap.add_argument("--sliding-window", default="off", choices=["off", "basic", "context"])
    ap.add_argument("--max-speak-tokens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true", help="skip rendering output mp4")
    args = ap.parse_args()

    import librosa
    import soundfile as sf
    import torch
    from minicpmo.utils import generate_duplex_video, get_video_frame_audio_segments

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = load_model(args.model, args.dtype, args.sliding_window)
    load_s = time.time() - t0

    ref_path = args.ref_audio or str(Path(args.model) / "assets" / "HT_ref_audio.wav")
    ref_audio, _ = librosa.load(ref_path, sr=16000, mono=True)

    frames, audio_segs, stacked = get_video_frame_audio_segments(
        args.clip, stack_frames=args.stack_frames, use_ffmpeg=True, adjust_audio_length=True
    )
    model.prepare(prefix_system_prompt=args.system, ref_audio=ref_audio, prompt_wav_path=ref_path)

    torch.cuda.reset_peak_memory_stats()
    chunks, timed_audio, results_log = [], [], []
    finish_prev = 0.0
    for k in range(len(audio_segs)):
        frame_list = []
        if k < len(frames) and frames[k] is not None:
            frame_list.append(frames[k])
            if stacked is not None and k < len(stacked) and stacked[k] is not None:
                frame_list.append(stacked[k])
        torch.cuda.synchronize()
        t_a = time.time()
        model.streaming_prefill(audio_waveform=audio_segs[k], frame_list=frame_list,
                                max_slice_nums=args.max_slice_nums, batch_vision_feed=False)
        torch.cuda.synchronize()
        t_b = time.time()
        res = model.streaming_generate(prompt_wav_path=ref_path,
                                       max_new_speak_tokens_per_chunk=args.max_speak_tokens,
                                       decode_mode="sampling")
        torch.cuda.synchronize()
        t_c = time.time()
        prefill_s, gen_s = t_b - t_a, t_c - t_b
        arrival = k + 1.0
        start = max(arrival, finish_prev)
        finish = start + prefill_s + gen_s
        finish_prev = finish
        wav = res.get("audio_waveform")
        audio_s = 0.0 if wav is None else len(wav) / 24000.0
        if wav is not None and not res["is_listen"]:
            timed_audio.append((k, wav))
        rec = {
            "chunk_idx": k, "input_end_s": arrival, "is_listen": bool(res["is_listen"]),
            "text": res.get("text") or "", "end_of_turn": bool(res.get("end_of_turn")),
            "prefill_s": round(prefill_s, 4), "generate_s": round(gen_s, 4),
            "compute_s": round(prefill_s + gen_s, 4), "lag_s": round(start - arrival, 4),
            "finish_wall_s": round(finish, 4), "audio_s": round(audio_s, 3),
            "cost_llm": res.get("cost_llm"), "cost_tts": res.get("cost_tts"),
            "kv_len": getattr(model.model, "_get_kv_cache_length", lambda: None)(),
        }
        chunks.append(rec)
        results_log.append({"chunk_idx": k, "is_listen": rec["is_listen"], "text": rec["text"],
                            "end_of_turn": rec["end_of_turn"], "current_time": res.get("current_time"),
                            "audio_length": int(audio_s * 24000)})
        print(f"[{k:4d}] {'LISTEN' if rec['is_listen'] else 'SPEAK '} compute={rec['compute_s']:.3f}s "
              f"lag={rec['lag_s']:.2f}s {rec['text']!r}", flush=True)

    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    comp = np.array([c["compute_s"] for c in chunks])
    summary = {
        "clip": args.clip, "model": args.model, "dtype": args.dtype, "system": args.system,
        "stack_frames": args.stack_frames, "sliding_window": args.sliding_window,
        "gpu": torch.cuda.get_device_name(0), "load_s": round(load_s, 1),
        "n_chunks": len(chunks), "compute_p50_s": float(np.percentile(comp, 50)),
        "compute_p95_s": float(np.percentile(comp, 95)), "compute_max_s": float(comp.max()),
        "realtime_ok": bool(np.percentile(comp, 95) < 1.0), "final_lag_s": chunks[-1]["lag_s"],
        "speak_chunks": sum(not c["is_listen"] for c in chunks),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "transcript": "".join(c["text"] for c in chunks if not c["is_listen"]),
    }
    if args.ann:
        ann = json.loads(Path(args.ann).read_text(encoding="utf-8"))
        summary["utterances"] = score_utterances(ann, chunks)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Output audio on the clip timeline (for listening / viseme checks)
    total = int((len(audio_segs) + 2) * 24000)
    track = np.zeros(total, dtype=np.float32)
    for c, (k, wav) in zip([c for c in chunks if not c["is_listen"] and c["audio_s"] > 0], timed_audio):
        s = int(c["finish_wall_s"] * 24000)
        e = min(total, s + len(wav))
        track[s:e] += np.asarray(wav, dtype=np.float32)[: e - s]
    sf.write(out / "model_audio_timeline.wav", track, 24000)
    if not args.no_video:
        try:
            generate_duplex_video(video_path=args.clip, output_video_path=str(out / "duplex_output.mp4"),
                                  results_log=results_log, timed_output_audio=timed_audio,
                                  output_sample_rate=24000)
        except Exception as e:  # noqa: BLE001
            print("video render failed:", e)
    print(json.dumps({k: v for k, v in summary.items() if k != "utterances"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
