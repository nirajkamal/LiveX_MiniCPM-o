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
    # two rows on one time axis (no translucent overlap); the budget line is labelled at its foot
    w, h = S.HALF, 1.7
    fig = plt.figure(figsize=(w, h))
    bins = [i * 25 for i in range(0, 47)]
    rows = ((listen, S.GROUPS_SAT[1], "listening"), (speak, S.GROUPS_SAT[0], "speaking"))
    for i, (v, col, lab) in enumerate(rows):
        ax = fig.add_axes([0.42 / w, (1.06 - i * 0.70) / h, (w - 0.48) / w, 0.60 / h])
        ax.hist(v, bins=bins, color=col)
        ax.axvline(1000, color=S.INK, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlim(0, 1150)
        ax.set_ylim(0, 150)
        ax.set_yticks([0, 50, 100, 150])
        ax.text(0.36, 0.92, f"{lab} ({len(v)} chunks)", transform=ax.transAxes, ha="left", va="top",
                fontsize=S.FS - 0.5, color=col, fontweight="bold")
        if i == 0:
            ax.set_xticklabels([])
            ax.text(985, 75, "1 s budget", ha="right", va="center", fontsize=S.FS - 0.5, color=S.MUTED)
        else:
            ax.set_xlabel("Model step per 1 s chunk (ms)")
        S.mono(ax)
    fig.text(0.035, (0.36 + 1.30 / 2) / h, "Chunks", rotation=90, ha="center", va="center", fontsize=S.FS)
    S.save(fig, "fig2a_decision_compute.png", OUT)
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    return {"listen_n": len(listen), "speak_n": len(speak), "listen_p50": q(listen, .5), "listen_p95": q(listen, .95),
            "speak_p50": q(speak, .5), "speak_p95": q(speak, .95), "max": max(listen + speak)}


def fig_turn_length():
    by = {}
    for c in clips:
        if c["speech_s_per_turn"]:
            by.setdefault(c["suite"], []).append(float(c["speech_s_per_turn"]))
    keys = sorted(by, key=lambda k: st.mean(by[k]))
    fig, ax = S.axes(S.HALF, 1.7, l=0.95, b=0.36)
    vals = [st.mean(by[k]) for k in keys]
    # blue: the one suite whose prompt asked for short answers; red: default prompt (the finding is the long turns)
    cols = [S.BLUE if k == "persona" else S.RED for k in keys]
    ax.barh(range(len(keys)), vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=S.FS - 0.5, family=S.MONO)
    ax.text(19.9, 1.0, "asked to be brief", ha="right", va="center", fontsize=S.FS - 0.5, color=S.BLUE)
    ax.text(19.9, 0.0, "default prompt", ha="right", va="center", fontsize=S.FS - 0.5, color=S.RED)
    ax.set_yticks(range(len(keys)), [SUITE_LABEL[k] for k in keys])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Model speech per turn (s)")
    ax.set_xlim(0, 20)
    for t in ax.get_xticklabels():
        t.set_fontfamily(S.MONO)
    S.save(fig, "fig2b_turn_length.png", OUT)
    return {k: round(st.mean(by[k]), 1) for k in ["persona", "latency", "interrupt", "negative", "gesture", "memory",
                                                  "vision", "pause", "change"] if k in by}


def fig_memory():
    a = json.load(open(RES / "clips_q4_k_m" / "memory_3turns_c4096.json"))
    b = json.load(open(RES / "clips_q4_k_m_c16k" / "memory_3turns_c16k.json"))
    fig, ax = S.axes(S.FULL, 2.0, l=0.55, b=0.36, r=0.1)
    F7 = S.FS - 0.5
    for d, col, lab in ((a, S.RED, "context 4,096 (default)"), (b, S.BLUE, "context 16,384")):
        t = [f["t_push_ms"] / 1000 for f in d["frames"]]
        n = [f["n_past_after"] for f in d["frames"]]
        ax.plot(t, n, color=col, lw=1.0, label=lab, marker="o", ms=1.6)
    ta = [f["t_push_ms"] / 1000 for f in a["frames"]]
    na = [f["n_past_after"] for f in a["frames"]]
    drops = [(ta[i], na[i]) for i in range(1, len(na)) if na[i] < na[i - 1]]  # the runtime discarded old tokens here
    ax.axvspan(3.0, 7.32, color=S.BAND, zorder=0)
    ax.text(7.8, 4850, "name and colour given", ha="left", va="top", fontsize=F7, color=S.MUTED)
    ax.axvspan(41.8, 44.26, color=S.BODY, zorder=0)
    ax.text(41.3, 4850, "recall question", ha="right", va="top", fontsize=F7, color=S.MUTED)
    for k, (x, y) in enumerate(drops):
        ax.annotate("old tokens deleted" if k == 0 else "", xy=(x, y - 60), xytext=(28, 1560), ha="center",
                    va="top", fontsize=F7, color=S.RED, arrowprops=dict(arrowstyle="-", color=S.RED, lw=S.HAIR_LW,
                                                                        shrinkA=1, shrinkB=1))
        if k:
            ax.annotate("", xy=(x, y - 20), xytext=(32.2, 1440), arrowprops=dict(arrowstyle="-", color=S.RED,
                                                                              lw=S.HAIR_LW, shrinkA=0, shrinkB=1))
    ax.annotate("“Your name is Priestess, and your\nfavorite color is blue!”", xy=(48.3, na[-1] - 90),
                xytext=(41.0, 400), ha="right", va="center", fontsize=F7, color=S.RED,
                arrowprops=dict(arrowstyle="-", color=S.RED, lw=S.HAIR_LW, shrinkB=1))
    ax.annotate("“I remember you're Priya and\nyour favorite color is teal.”", xy=(48.3, 4060), xytext=(39.6, 4080),
                ha="right", va="center", fontsize=F7, color=S.BLUE,
                arrowprops=dict(arrowstyle="-", color=S.BLUE, lw=S.HAIR_LW, shrinkB=1))
    ax.set_ylim(0, 4900)
    ax.set_xlim(0, 51)
    ax.set_xlabel("Time in session (s)")
    ax.set_ylabel("Tokens in context")
    ax.legend(loc="upper left", bbox_to_anchor=(0.14, 0.88), fontsize=F7)
    S.mono(ax)
    S.save(fig, "fig3_memory_context.png", OUT)
    print("discard events (s, tokens):", drops)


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


def fig_baselines():
    """Comparison with baselines: (a) published VideoFDB scores by dimension, (b) 4-bit against 8-bit weights here."""
    # (a) docs/03_external_evidence.md (VideoFDB, audio + video input): fluency, conversation flow, visual grounding
    rows = [("Human reference", 4.16, 4.20, 4.24), ("MiniCPM-o 4.5", 3.03, 3.54, 3.63),
            ("Gemini 2.5 Flash Native", 3.33, 2.81, 3.37), ("Gemini 3.1 Flash Live", 3.15, 2.20, 3.16),
            ("gpt-realtime", 2.72, 2.50, 3.02), ("gpt-realtime-mini", 2.91, 2.37, 2.90),
            ("VITA-1.5", 1.19, 1.57, 2.53), ("MiniOmni2", 0.65, 1.37, 1.54)]
    dims = [("fluency", S.GROUPS_SAT[5]), ("conversation flow", S.GROUPS_SAT[4]), ("visual grounding", S.GROUPS_SAT[6])]
    # (b) findings_log F24: same 24 clips with 4-bit and 8-bit weights (correct, n)
    acc = [("Scene description", (8, 8), (8, 8)), ("Spoken Q&A", (8, 8), (8, 8)), ("Persona prompt", (4, 4), (4, 4)),
           ("Hand gesture", (7, 10), (7, 10)), ("Absent person", (0, 4), (0, 4))]
    wait, mem, cascade = (2.2, 2.4), (10.7, 14.0), (2.8, 3.5)
    C4, C8 = S.BLUE, S.GROUPS[1]
    W, H, F7 = S.FULL, 2.62, S.FS - 0.5
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")

    def heading(x, letter, text):
        bg.text(x, H - 0.13, letter, fontsize=9, fontweight="bold", va="center")
        bg.text(x + 0.16, H - 0.135, text, fontsize=7, family=S.MONO, style="italic", color=S.MUTED, va="center")

    heading(0.04, "a", "PUBLISHED VIDEOFDB SCORES")
    ax = fig.add_axes([1.30 / W, 0.36 / H, 1.95 / W, 1.86 / H], zorder=0)
    bg.set_zorder(5)
    n = len(rows)
    for i, (name, *v) in enumerate(rows):
        y = n - 1 - i
        for j, (val, (lab, col)) in enumerate(zip(v, dims)):
            ax.barh(y + 0.26 - j * 0.26, val, height=0.24, color=col)
        me = name.startswith("MiniCPM")
        bg.text(1.24, 0.36 + 1.86 * (y + 0.5) / n, name, ha="right", va="center", fontsize=S.FS if me else F7,
                color=S.BLUE if me else S.INK, fontweight="bold" if me else "normal")
    ax.set_ylim(-0.5, n - 0.5); ax.set_xlim(0, 5); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=S.LIGHT, lw=S.HAIR_LW); ax.set_axisbelow(True)
    ax.set_xlabel("Score (0–5)")
    S.mono(ax)
    for j, (lab, col) in enumerate(dims):  # legend above the axes, one mark per series
        bg.add_patch(plt.Rectangle((2.42, 0.71 - j * 0.125), 0.09, 0.06, fc=col, lw=0))
    # legend labels sit in the free band right of the bars
    for j, (lab, col) in enumerate(dims):
        bg.text(2.54, 0.74 - j * 0.125, lab, fontsize=F7, va="center", color=S.MUTED)
    bg.plot([3.42, 3.42], [0.10, H - 0.06], color=S.LIGHT, lw=0.45)

    heading(3.50, "b", "MEASURED HERE: 4-BIT, 8-BIT")
    X0, XW = 4.40, 0.62
    a1 = fig.add_axes([X0 / W, 1.24 / H, XW / W, 1.06 / H], zorder=0)
    m = len(acc)
    for i, (name, q4, q8) in enumerate(acc):
        y = m - 1 - i
        for k, ((c, t), col) in enumerate(((q4, C4), (q8, C8))):
            yy = y + 0.19 - k * 0.38
            a1.barh(yy, 100 * c / t, height=0.34, color=col)
            a1.text(100 * c / t + 4, yy, f"{c}/{t}", va="center", fontsize=F7, family=S.MONO,
                    color=S.RED if c == 0 else S.INK)
        bg.text(X0 - 0.06, 1.24 + 1.06 * (y + 0.5) / m, name, ha="right", va="center", fontsize=F7)
    a1.set_xlim(0, 100); a1.set_ylim(-0.5, m - 0.5); a1.set_yticks([]); a1.set_xticks([0, 50, 100], ["0", "50", "100%"])
    a1.spines["left"].set_visible(False)
    S.mono(a1)
    ya = 1.24 + 1.06 * 0.5 / m
    bg.add_patch(plt.Rectangle((4.82, ya + 0.015), 0.09, 0.06, fc=C4, lw=0)); bg.text(4.94, ya + 0.045, "4-bit", fontsize=F7, va="center")
    bg.add_patch(plt.Rectangle((4.82, ya - 0.075), 0.09, 0.06, fc=C8, lw=0)); bg.text(4.94, ya - 0.045, "8-bit", fontsize=F7, va="center")

    def pair(y0, lab, vals, xmax, unit, band=None):
        a = fig.add_axes([X0 / W, y0 / H, XW / W, 0.24 / H])
        if band:
            a.axvspan(*band, color=S.BAND, zorder=0)
        for k, (v, col) in enumerate(zip(vals, (C4, C8))):
            a.barh(1 - k, v, height=0.8, color=col, zorder=2)
            a.text(xmax * 1.04, 1 - k, f"{v:.1f} {unit}", va="center", fontsize=F7, family=S.MONO, clip_on=False)
        a.set_xlim(0, xmax); a.set_ylim(-0.5, 1.5); a.set_yticks([]); a.set_xticks([])
        a.spines["left"].set_visible(False)
        bg.text(X0 - 0.06, y0 + 0.12, lab, ha="right", va="center", fontsize=F7)

    pair(0.70, "Median wait", wait, 3.5, "s", band=cascade)
    pair(0.16, "Peak GPU memory", mem, 16, "GB")
    bg.text(5.46, 0.565, "grey: cascades 2.8–3.5 s (published)", ha="right", va="center",
            fontsize=F7, color=S.MUTED)
    S.save(fig, "fig4_baselines.png", OUT)


def fig_absent():
    """The four absent-person frames with the answer of the 4-bit and of the 8-bit weights."""
    import textwrap
    from PIL import Image
    CH = Path("C:/livex_minicpm/chunks")
    # answers from q4_full_utterances.csv and q8_subset_utterances.csv (word joins of the streamed text repaired)
    cells = [("negative_00", "It seems like you're holding a smartphone or another small device. ...",
              "You are holding a smartphone."),
             ("negative_01", "You're holding a camera.", "You're holding a phone."),
             ("negative_02", "You are holding a smartphone.", "You are holding a smartphone."),
             ("negative_03", "You are holding a plate of food. ... It looks delicious!",
              "You are holding a plate with a dish that looks like a meatloaf ...")]
    W, F7, LH, gap = S.FULL, S.FS - 0.5, 0.118, 0.08
    iw = (W - 3 * gap) / 4
    ih = iw * 0.75
    H = ih + 0.03 + 0.06 + LH * 6 + 0.07
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
    y_img = H - 0.03 - ih
    for k, (clip, a4, a8) in enumerate(cells):
        x0 = k * (iw + gap)
        ax = fig.add_axes([(x0 + 0.01) / W, y_img / H, (iw - 0.02) / W, ih / H])
        ax.imshow(Image.open(CH / clip / f"{clip}_0005.jpg"), aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(S.RED); s.set_linewidth(1.2)
        l4 = textwrap.wrap("4-bit: " + a4, 27)
        l8 = textwrap.wrap("8-bit: " + a8, 27)
        y = y_img - 0.06
        bg.text(x0, y, "\n".join(l4), va="top", ha="left", fontsize=F7, color=S.RED, linespacing=1.12)
        bg.text(x0, y - LH * 3 - 0.05, "\n".join(l8), va="top", ha="left", fontsize=F7, color=S.RED, linespacing=1.12)
    S.save(fig, "fig5_absent_person.png", OUT)


if __name__ == "__main__":
    fig_inputs()
    fig_accuracy_latency()
    dc = fig_decision_compute()
    tl = fig_turn_length()
    fig_memory()
    fig_external()
    fig_baselines()
    fig_absent()
    json.dump({"decision_compute_ms": dc, "speech_s_per_turn": tl}, open(OUT / "figure_stats.json", "w"), indent=1)
    print(json.dumps({"decision_compute_ms": dc, "speech_s_per_turn": tl}, indent=1))
