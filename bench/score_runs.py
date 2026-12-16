"""Score duplex runs against clip annotations.

Input: an output root with one folder per clip, each holding ann.json and either
  * perf_report.json (llama.cpp-omni llama-omni-perf-duplex), or
  * chunks.jsonl (PyTorch duplex_harness.py).

Timeline convention (clip seconds): chunk k carries clip time [k, k+1) and is only available
live at t = k+1. The llama.cpp profiler pushes chunk k at k*interval, so event times there are
shifted by +1 s to get user-perceived clip time.

Per utterance:
  answered     model spoke after the utterance ended (before the next utterance + 1 s)
  latency_s    first model audio after the utterance end, minus the utterance end (user-perceived)
  correct      answer text matches an expected keyword (and no reject keyword)
  talk_over    model speech frames while the user was still talking (>1 s into the utterance)
Per clip:
  false_trigger_s   seconds of model speech during annotated background speech (distract suite)
  bargein_stop_s    barge-in only: time from barge-in start until the model's previous turn stops
                    producing audio

Usage: python score_runs.py <out_root> <results_csv_prefix>
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path


def load_llamacpp(d: Path):
    r = json.loads((d / "perf_report.json").read_text(encoding="utf-8"))
    off = 1.0
    frames = [{"k": i, "t_in_end": i + 1.0, "speak": f["is_speak"], "text": f.get("text", ""),
               "turn": f.get("speak_turn_id", -1), "t_done": f["t_done_ms"] / 1000 + off,
               "ms_total": f["ms_total"], "n_past": f.get("n_past_after")} for i, f in enumerate(r["frames"])]
    audio = [{"t": a["t_complete_ms"] / 1000 + off, "dur": a["duration_s"], "turn": a["audio_turn_id"]}
             for a in r["audio_chunks"]]
    # audio chunks arrive at t_complete; playback of chunk j starts at t - dur at the earliest.
    # First-audio time = completion time of the turn's first chunk (when playback can start).
    return frames, audio


def load_pytorch(d: Path):
    rows = [json.loads(line) for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    frames, audio, turn, prev_speak = [], [], -1, False
    for r in rows:
        sp = not r["is_listen"]
        if sp and not prev_speak:
            turn += 1
        frames.append({"k": r["chunk_idx"], "t_in_end": r["input_end_s"], "speak": sp, "text": r["text"],
                       "turn": turn if sp else -1, "t_done": r["finish_wall_s"], "ms_total": r["compute_s"] * 1000,
                       "n_past": r.get("kv_len")})
        if sp and r["audio_s"] > 0:
            audio.append({"t": r["finish_wall_s"], "dur": r["audio_s"], "turn": turn})
        prev_speak = sp and not r["end_of_turn"]
    return frames, audio


def match(text: str, keys: list[str]) -> bool:
    # llama.cpp-omni's per-frame text sometimes drops inter-word spaces, so also compare space-free.
    t = text.lower()
    t_ns = re.sub(r"\s+", "", t)
    return any(re.search(rf"(?<![a-z]){re.escape(k.lower())}", t) or re.sub(r"\s+", "", k.lower()) in t_ns
               for k in keys)


def score_clip(d: Path):
    ann = json.loads((d / "ann.json").read_text(encoding="utf-8"))
    if (d / "perf_report.json").exists():
        frames, audio = load_llamacpp(d)
    else:
        frames, audio = load_pytorch(d)
    events = ann.get("events", [])
    utts = [e for e in events if e["type"] == "user_utterance"]
    rows = []
    for i, u in enumerate(utts):
        nxt = utts[i + 1]["start"] if i + 1 < len(utts) else 1e9
        # A turn counts as the response if it starts after the user has (nearly) finished.
        cand = [f for f in frames if f["speak"] and f["t_in_end"] > u["end"] - 0.5 and f["t_in_end"] <= nxt + 1.0]
        over = [f for f in frames if f["speak"] and u["start"] + 1.0 < f["t_in_end"] <= u["end"]]
        if u.get("pause"):
            p0, p1 = u["pause"]
            over += [f for f in frames if f["speak"] and p0 < f["t_in_end"] <= p1 + 1.0 and f not in over]
        row = {"clip": d.name, "suite": ann.get("suite"), "utt": u.get("id"), "question": u["text"],
               "u_end": u["end"], "talk_over_frames": len(over), "answered": bool(cand)}
        if cand:
            turn_start = {}
            for f in frames:
                if f["speak"]:
                    turn_start.setdefault(f["turn"], f["t_in_end"])
            turns = []
            for f in cand:
                if f["turn"] not in turns:
                    turns.append(f["turn"])
            # A turn already running when the user started speaking is "ongoing" (the model talked
            # through the question). The response is the first turn that starts after u_start;
            # text the ongoing turn produced after the question also counts toward the answer.
            ongoing = [t for t in turns if turn_start[t] <= u["start"] + 1.0]
            new = [t for t in turns if turn_start[t] > u["start"] + 1.0]
            resp_turns = ongoing + new[:1]
            ans = "".join(f["text"] for f in cand if f["turn"] in resp_turns).strip()
            first_audio = None
            if new:
                a_times = [a["t"] for a in audio if a["turn"] == new[0]]
                first_audio = min(a_times) if a_times else None
            row.update(answer=ans, model_was_speaking=bool(ongoing), new_turn=bool(new),
                       latency_s=None if first_audio is None else round(first_audio - u["end"], 3),
                       decision_latency_s=(round(next(f for f in cand if f["turn"] == new[0])["t_done"] - u["end"], 3)
                                           if new else None),
                       correct=match(ans, u["expect"]) and not match(ans, u.get("reject", [])) if u.get("expect") else None)
        else:
            row.update(answer="", latency_s=None, decision_latency_s=None, correct=False if u.get("expect") else None)
        rows.append(row)

    clip = {"clip": d.name, "suite": ann.get("suite"), "n_frames": len(frames),
            "speak_frames": sum(f["speak"] for f in frames),
            "decision_ms_p50": round(st.median(f["ms_total"] for f in frames), 1),
            "decision_ms_max": round(max(f["ms_total"] for f in frames), 1),
            "max_ctx_tokens": max((f["n_past"] or 0) for f in frames),
            "n_turns": len({f["turn"] for f in frames if f["speak"]}),
            "speech_s_per_turn": round(sum(a["dur"] for a in audio) / max(1, len({a["turn"] for a in audio})), 2),
            "transcript": " | ".join(
                f"[{f['t_in_end']:.0f}s] " + "".join(g["text"] for g in frames if g["turn"] == t and g["speak"])
                for t in sorted({f['turn'] for f in frames if f['speak']})
                for f in [next(g for g in frames if g['turn'] == t and g['speak'])])}
    bg = [e for e in events if e["type"] == "background_speech"]
    if bg:
        clip["false_trigger_frames"] = sum(1 for f in frames if f["speak"] for b in bg
                                           if b["start"] < f["t_in_end"] <= b["end"] + 1.0)
    barge = [u for u in utts if u.get("barge_in")]
    if barge:
        b = barge[0]
        prev_turns = {f["turn"] for f in frames if f["speak"] and f["t_in_end"] <= b["start"] + 0.01}
        speaking_at_barge = any(a["t"] >= b["start"] for a in audio if a["turn"] in prev_turns)
        last_prev_audio = max([a["t"] for a in audio if a["turn"] in prev_turns], default=None)
        clip["model_speaking_at_bargein"] = speaking_at_barge
        clip["bargein_stop_s"] = (round(last_prev_audio - b["start"], 3)
                                  if (last_prev_audio is not None and speaking_at_barge) else None)
    return rows, clip


def main():
    root, prefix = Path(sys.argv[1]), sys.argv[2]
    all_rows, clips = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "ann.json").exists()):
        try:
            r, c = score_clip(d)
        except FileNotFoundError:
            continue
        all_rows += r
        clips.append(c)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    for name, data in (("utterances", all_rows), ("clips", clips)):
        keys = sorted({k for r in data for k in r}, key=lambda k: (k not in ("clip", "suite", "utt"), k))
        with open(f"{prefix}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    # suite summary
    out = ["| suite | utterances | answered | correct | latency p50 (s) | latency p90 (s) | talk-over frames |",
           "|---|---|---|---|---|---|---|"]
    for s in sorted({r["suite"] for r in all_rows}):
        rs = [r for r in all_rows if r["suite"] == s]
        lat = sorted(r["latency_s"] for r in rs if r["latency_s"] is not None)
        sc = [r["correct"] for r in rs if r["correct"] is not None]
        p = lambda q: f"{lat[min(len(lat) - 1, int(q * len(lat)))]:.2f}" if lat else "-"
        out.append(f"| {s} | {len(rs)} | {sum(r['answered'] for r in rs)}/{len(rs)} | "
                   f"{sum(sc)}/{len(sc)} | {p(0.5)} | {p(0.9)} | {sum(r['talk_over_frames'] for r in rs)} |")
    extra = [c for c in clips if "false_trigger_frames" in c or "bargein_stop_s" in c]
    for c in extra:
        out.append(f"\n- {c['clip']}: " + ", ".join(f"{k}={c[k]}" for k in
                   ("false_trigger_frames", "model_speaking_at_bargein", "bargein_stop_s") if k in c))
    Path(f"{prefix}_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
