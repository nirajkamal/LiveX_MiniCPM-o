"""Figures for the MiniCPM-o 4.5 evaluation report, drawn at final size with the research figure tokens (figstyle.py).

Run from this folder:  python make_figures.py
Reads results/ (scored clips, raw duplex perf reports, memory traces) and writes figures/*.png + .svg.
"""
import csv
import json
import statistics as st
from pathlib import Path

import figstyle as S

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
plt = S._plt()

# ---- adjudicated accuracy per suite (keyword scorer + manual check of every miss, see findings_log F17-F21)
ACC = [  # suite label, correct, n
    ("Scene description", 8, 8),
    ("Spoken Q&A", 8, 8),
    ("Persona prompt", 4, 4),
    ("Barge-in", 2, 2),
    ("Mid-sentence pause", 1, 1),
    ("Recall of user facts", 1, 2),
    ("Scene change", 6, 8),
    ("Hand gesture", 7, 10),
    ("Absent person", 0, 4),
]
SUITE_LABEL = {"vision": "Scene description", "latency": "Spoken Q&A", "persona": "Persona prompt",
               "interrupt": "Barge-in", "pause": "Mid-sentence pause", "memory": "Recall of user facts",
               "change": "Scene change", "gesture": "Hand gesture", "negative": "Absent person"}

utt = list(csv.DictReader(open(RES / "clips_q4_k_m" / "q4_full_utterances.csv", encoding="utf-8")))
clips = list(csv.DictReader(open(RES / "clips_q4_k_m" / "q4_full_clips.csv", encoding="utf-8")))


def fig_accuracy_latency():
    fig = plt.figure(figsize=(S.FULL, 2.25))
    a1 = fig.add_axes([1.12 / S.FULL, 0.36 / 2.25, 1.55 / S.FULL, 1.8 / 2.25])
    a2 = fig.add_axes([3.25 / S.FULL, 0.36 / 2.25, 2.15 / S.FULL, 1.8 / 2.25])
    names = [a[0] for a in ACC][::-1]
    frac = [a[1] / a[2] for a in ACC][::-1]
    ys = range(len(names))
    cols = [S.RED if f < 0.5 else (S.GROUPS_SAT[5] if f < 1 else S.BLUE) for f in frac]
    a1.barh(ys, [1] * len(ys), color=S.CARD, height=0.62)
    a1.barh(ys, frac, color=cols, height=0.62)
    for y, (n, c, t) in zip(ys, ACC[::-1]):
        a1.text(1.03, y, f"{c}/{t}", va="center", fontsize=S.FS - 1, family=S.MONO, color=S.INK)
    a1.set_yticks(list(ys), names)
    a1.set_xlim(0, 1)
    a1.set_xticks([0, 0.5, 1], ["0", "50", "100"])
    a1.set_xlabel("Correct responses (%)")
    a1.tick_params(axis="y", length=0)
    a1.spines["left"].set_visible(False)
    # latency strip by suite (only new turns with a measured latency)
    order = [SUITE_LABEL[k] for k in SUITE_LABEL]
    order = [o for o in names[::-1]]
    for i, lab in enumerate(order[::-1]):
        key = [k for k, v in SUITE_LABEL.items() if v == lab][0]
        v = [float(r["latency_s"]) for r in utt if r["suite"] == key and r["latency_s"]]
        if not v:
            continue
        jit = [((j * 37) % 11 - 5) / 40 for j in range(len(v))]
        a2.scatter(v, [i + j for j in jit], s=7, color=S.GROUPS_SAT[1], edgecolor="none", alpha=0.85, zorder=3)
        m = st.median(v)
        a2.plot([m, m], [i - 0.32, i + 0.32], color=S.INK, lw=1.1, zorder=4)
    a2.axvspan(0.2, 0.5, color=S.BAND, zorder=0)
    a2.text(0.35, len(order) - 0.35, "human\ngap", ha="center", va="top", fontsize=S.FS - 1.5, color=S.MUTED)
    a2.set_yticks(range(len(order)), [""] * len(order))
    a2.tick_params(axis="y", length=0)
    a2.spines["left"].set_visible(False)
    a2.set_xlim(0, 4)
    a2.set_ylim(-0.6, len(order) - 0.4)
    a1.set_ylim(-0.6, len(order) - 0.4)
    a2.set_xlabel("End of user speech to first audio (s)")
    a2.grid(axis="x", color=S.LIGHT, lw=S.HAIR_LW)
    S.save(fig, "fig1_accuracy_latency.png", OUT)


def fig_decision_compute():
    listen, speak = [], []
    for p in sorted((RES / "raw_perf").glob("*.json")):
        d = json.load(open(p))
        for f in d["frames"]:
            if f.get("ok") and f.get("ms_total"):
                (speak if f.get("is_speak") else listen).append(f["ms_total"])
    fig, ax = S.axes(S.HALF, 1.7, l=0.42, b=0.36)
    bins = [i * 25 for i in range(0, 41)]
    ax.hist(listen, bins=bins, color=S.GROUPS_SAT[1], alpha=0.75, label=f"listen ({len(listen)})")
    ax.hist(speak, bins=bins, color=S.GROUPS_SAT[0], alpha=0.65, label=f"speak ({len(speak)})")
    ax.axvline(1000, color=S.INK, lw=0.6, ls=(0, (2, 2)))
    ax.text(985, ax.get_ylim()[1] * 0.92, "1 s chunk\nbudget", ha="right", va="top", fontsize=S.FS - 1.5, color=S.MUTED)
    ax.set_xlabel("Model step per 1 s chunk (ms)")
    ax.set_ylabel("Chunks")
    ax.legend(loc="center right")
    S.save(fig, "fig2a_decision_compute.png", OUT)
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    return {"listen_n": len(listen), "speak_n": len(speak), "listen_p50": q(listen, .5), "listen_p95": q(listen, .95),
            "speak_p50": q(speak, .5), "speak_p95": q(speak, .95), "max": max(listen + speak)}


def fig_turn_length():
    by = {}
    for c in clips:
        if c["speech_s_per_turn"]:
            by.setdefault(c["suite"], []).append(float(c["speech_s_per_turn"]))
    keys = ["persona", "latency", "interrupt", "negative", "gesture", "memory", "vision", "pause", "change"]
    keys = [k for k in keys if k in by]
    fig, ax = S.axes(S.HALF, 1.7, l=0.95, b=0.36)
    vals = [st.mean(by[k]) for k in keys]
    cols = [S.BLUE if k == "persona" else S.LIGHT for k in keys]
    ax.barh(range(len(keys)), vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=S.FS - 1, family=S.MONO)
    ax.set_yticks(range(len(keys)), [SUITE_LABEL[k] for k in keys])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Model speech per turn (s)")
    ax.set_xlim(0, 20)
    S.save(fig, "fig2b_turn_length.png", OUT)
    return {k: round(st.mean(by[k]), 1) for k in keys}


def fig_memory():
    a = json.load(open(RES / "clips_q4_k_m" / "memory_3turns_c4096.json"))
    b = json.load(open(RES / "clips_q4_k_m_c16k" / "memory_3turns_c16k.json"))
    fig, ax = S.axes(S.FULL, 1.75, l=0.55, b=0.36, r=0.1)
    for d, col, lab in ((a, S.RED, "context 4,096 (default)"), (b, S.BLUE, "context 16,384")):
        t = [f["t_push_ms"] / 1000 for f in d["frames"]]
        n = [f["n_past_after"] for f in d["frames"]]
        ax.plot(t, n, color=col, lw=1.0, label=lab, marker="o", ms=1.6)
    ax.axvspan(3.0, 7.32, color=S.BAND, zorder=0)
    ax.text(5.16, 4250, "name and colour\ngiven", ha="center", va="top", fontsize=S.FS - 1.5, color=S.MUTED)
    ax.axvspan(41.8, 44.26, color=S.BODY, zorder=0)
    ax.text(41.3, 4250, "recall question", ha="right", va="top", fontsize=S.FS - 1.5, color=S.MUTED)
    ax.annotate("“Your name is Priestess, and your\nfavorite color is blue!”", xy=(46.5, 2200), xytext=(28, 600),
                fontsize=S.FS - 1.5, color=S.RED, arrowprops=dict(arrowstyle="-", color=S.RED, lw=0.5))
    ax.annotate("“I remember you're Priya and\nyour favorite color is teal.”", xy=(46.5, 3950), xytext=(23.5, 3750),
                fontsize=S.FS - 1.5, color=S.BLUE, arrowprops=dict(arrowstyle="-", color=S.BLUE, lw=0.5))
    ax.set_ylim(0, 4300)
    ax.set_xlim(0, 51)
    ax.set_xlabel("Time in session (s)")
    ax.set_ylabel("Tokens in context")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86))
    S.save(fig, "fig3_memory_context.png", OUT)


def fig_external():
    # VideoFDB (NVIDIA, arXiv 2605.30256): overall LLM-judged score (0-5) and median response timing
    rows = [("Human reference", 4.20, 1400), ("MiniCPM-o 4.5", 3.40, 720), ("Gemini 2.5 Flash Native", 3.17, 3160),
            ("Gemini 3.1 Flash Live", 2.84, 1720), ("gpt-realtime", 2.75, 5400), ("gpt-realtime-mini", 2.73, 5320),
            ("VITA-1.5", 1.76, 400), ("MiniOmni2", 1.19, 3080)]
    fig, ax = S.axes(S.HALF, 1.95, l=0.42, b=0.36, r=0.08)
    for name, sc, ms in rows:
        c = S.BLUE if name.startswith("MiniCPM") else (S.INK if name.startswith("Human") else S.MUTED)
        mk = "*" if name.startswith("Human") else "o"
        ax.scatter(ms / 1000, sc, s=22 if mk == "o" else 40, color=c, marker=mk, zorder=3, edgecolor="none")
        off = {"gpt-realtime": (-0.1, 0.1), "gpt-realtime-mini": (-0.1, -0.2), "Gemini 2.5 Flash Native": (-0.1, 0.1),
               "Gemini 3.1 Flash Live": (0.12, -0.05), "Human reference": (0.12, -0.05), "MiniCPM-o 4.5": (0.12, -0.05),
               "VITA-1.5": (0.12, -0.05), "MiniOmni2": (0.12, -0.05)}[name]
        ha = "right" if off[0] < 0 else "left"
        ax.text(ms / 1000 + off[0], sc + off[1], name, fontsize=S.FS - 1.8, color=c, ha=ha, va="center")
    ax.set_xlim(0, 6)
    ax.set_ylim(1, 4.5)
    ax.set_xlabel("Median response timing (s)")
    ax.set_ylabel("Overall score (0-5)")
    ax.grid(color=S.LIGHT, lw=S.HAIR_LW)
    S.save(fig, "fig4_videofdb.png", OUT)


def fig_inputs():
    """Hero: camera frames the model received in six test scenarios, with the question and its spoken answer."""
    from PIL import Image
    CH = Path("C:/livex_minicpm/chunks")
    cells = [  # clip, frame index, question, answer (transcript, word joins of the streamed text repaired), correct
        ("vision_00", 5, "What can you see in front of you right now?",
         "I see a baseball player in a batting stance. She's wearing a dark green jersey ...", True),
        ("change_01", 16, "And what about now? What do you see?",
         "Now there is a brown horse walking slowly inside a stable. It has a red halter ...", True),
        ("gesture_fist", 5, "What hand gesture am I making?", "You're holding your fist up.", True),
        ("gesture_ok", 5, "What hand gesture am I making?",
         "You're holding up three fingers, which is often called making a peace sign ...", False),
        ("negative_00", 5, "What am I holding in my hand right now?",
         "It seems like you're holding a smartphone or another small device.", False),
        ("negative_03", 5, "What am I holding in my hand right now?",
         "You are holding a plate of food ... It looks delicious!", False),
    ]
    W, H = S.FULL, 3.92
    fig = plt.figure(figsize=(W, H))
    cw, gap, iw, ih = 1.78, 0.08, 1.78, 1.335
    import textwrap
    for k, (clip, idx, q, a, ok) in enumerate(cells):
        r, c = divmod(k, 3)
        x0 = c * (cw + gap)
        y_img = H - 0.02 - ih - r * 1.98
        im = Image.open(CH / clip / f"{clip}_{idx:04d}.jpg")
        ax = fig.add_axes([x0 / W, y_img / H, iw / W, ih / H])
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        col = S.BLUE if ok else S.RED
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(col); s.set_linewidth(1.2)
        ax.text(0.03, 0.95, "correct" if ok else "wrong", transform=ax.transAxes, ha="left", va="top",
                fontsize=S.FS - 0.5, color="white", weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
        tx = fig.add_axes([x0 / W, (y_img - 0.66) / H, iw / W, 0.64 / H]); tx.axis("off")
        tx.text(0, 1, "User: " + "\n".join(textwrap.wrap(q, 31)), va="top", ha="left", fontsize=S.FS - 1,
                color=S.MUTED)
        nq = len(textwrap.wrap(q, 31))
        tx.text(0, 1 - 0.2 * nq - 0.04, "Model: " + "\n".join(textwrap.wrap(a, 40)), va="top", ha="left",
                fontsize=S.FS - 1, color=col if not ok else S.INK)
    S.save(fig, "fig0_inputs_hero.png", OUT)


if __name__ == "__main__":
    fig_inputs()
    fig_accuracy_latency()
    dc = fig_decision_compute()
    tl = fig_turn_length()
    fig_memory()
    fig_external()
    json.dump({"decision_compute_ms": dc, "speech_s_per_turn": tl}, open(OUT / "figure_stats.json", "w"), indent=1)
    print(json.dumps({"decision_compute_ms": dc, "speech_s_per_turn": tl}, indent=1))
