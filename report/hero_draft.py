"""Hero draft (full width, 5.5 in): where MiniCPM-o 4.5 stands (VideoFDB) and what the scripted tests found.

Run from this folder:  python hero_draft.py   ->  figures/drafts/hero_draft.png + .svg
Numbers: VideoFDB rows and ACC are the ones in make_figures.py; timings are read from results/clips_q4_k_m/*.csv.
"""
import csv
import statistics as st
from pathlib import Path

from matplotlib.patches import FancyBboxPatch

import figstyle as S

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "clips_q4_k_m"
OUT = Path(__file__).resolve().parent / "figures" / "drafts"
plt = S._plt()

# same rows as make_figures.fig_external (VideoFDB, arXiv 2605.30256): name, overall score 0-5, median timing ms
VFDB = [("Human reference", 4.20, 1400), ("MiniCPM-o 4.5", 3.40, 720), ("Gemini 2.5 Flash Native", 3.17, 3160),
        ("Gemini 3.1 Flash Live", 2.84, 1720), ("gpt-realtime", 2.75, 5400), ("gpt-realtime-mini", 2.73, 5320),
        ("VITA-1.5", 1.76, 400), ("MiniOmni2", 1.19, 3080)]
# same list as make_figures.ACC (adjudicated): suite, correct, n
ACC = [("Scene description", 8, 8), ("Spoken Q&A", 8, 8), ("Persona prompt", 4, 4), ("Barge-in", 2, 2),
       ("Mid-sentence pause", 1, 1), ("Recall of user facts", 1, 2), ("Scene change", 6, 8), ("Hand gesture", 7, 10),
       ("Absent person", 0, 4)]
HUMAN_GAP = (0.2, 0.5)  # typical gap between human speakers, as shaded in fig. 1

utt = list(csv.DictReader(open(RES / "q4_full_utterances.csv", encoding="utf-8")))
clips = list(csv.DictReader(open(RES / "q4_full_clips.csv", encoding="utf-8")))
lat = [float(r["latency_s"]) for r in utt if r["latency_s"]]
stop = [float(c["bargein_stop_s"]) for c in clips if c["bargein_stop_s"]]
print("latency n, median:", len(lat), st.median(lat), "| barge-in stop:", stop)

W, H = S.FULL, 2.52
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, W)
bg.set_ylim(0, H)
bg.axis("off")
SM = S.FS - 1


def heading(x, letter, text):
    bg.text(x, H - 0.13, letter, fontsize=9, fontweight="bold", va="center")
    bg.text(x + 0.16, H - 0.135, text, fontsize=7, family=S.MONO, style="italic", color=S.MUTED, va="center")


# ---------------- a: the landscape
heading(0.04, "a", "PUBLISHED BENCHMARK (VIDEOFDB)")
ax = fig.add_axes([0.40 / W, 0.36 / H, 2.08 / W, 1.80 / H])
LAB = {  # dx (s), dy (score), ha
    "Human reference": (0.2, 0, "left"), "MiniCPM-o 4.5": (0.2, 0.0, "left"),
    "Gemini 2.5 Flash Native": (0.2, 0.0, "left"), "Gemini 3.1 Flash Live": (0.0, -0.2, "center"),
    "gpt-realtime": (0.12, 0.2, "right"), "gpt-realtime-mini": (0.12, -0.2, "right"),
    "VITA-1.5": (0.2, 0, "left"), "MiniOmni2": (0.2, 0, "left")}
for name, sc, ms in VFDB:
    me, hum = name.startswith("MiniCPM"), name.startswith("Human")
    col = S.BLUE if me else (S.INK if hum else S.MUTED)
    ax.scatter(ms / 1000, sc, s=62 if me else (46 if hum else 20), marker="*" if hum else "o", color=col,
               edgecolor="none", zorder=4 if me else 3)
    dx, dy, ha = LAB[name]
    ax.text(ms / 1000 + dx, sc + dy, name, ha=ha, va="center", color=col, zorder=5,
            fontsize=S.FS if me else SM, fontweight="bold" if me else "normal")
ax.set_xlim(0, 6)
ax.set_ylim(1, 4.5)
ax.set_xticks(range(0, 7))
ax.set_yticks([1, 2, 3, 4])
ax.grid(color=S.LIGHT, lw=S.HAIR_LW)
ax.set_axisbelow(True)
ax.set_xlabel("Median response timing (s)")
ax.set_ylabel("Overall score (0–5)")
S.mono(ax)

# ---------------- divider
bg.plot([2.67, 2.67], [0.10, H - 0.06], color=S.LIGHT, lw=0.45)

# ---------------- b: scripted tests, one tile per test utterance
heading(2.78, "b", "SCRIPTED TESTS: ONE TILE PER RESPONSE")
X0, PITCH, T = 3.86, 0.108, 0.086       # tiles: left edge, pitch, size (in)
Y0, ROW = 2.18, 0.146
for i, (name, c, n) in enumerate(ACC):
    y = Y0 - i * ROW
    bad = c == 0
    bg.text(X0 - 0.07, y, name, ha="right", va="center", fontsize=S.FS, color=S.INK,
            fontweight="bold" if bad else "normal")
    for k in range(n):
        bg.add_patch(FancyBboxPatch((X0 + k * PITCH + 0.012, y - T / 2 + 0.012), T - 0.024, T - 0.024,
                                    boxstyle="round,pad=0.012,rounding_size=0.018", lw=0,
                                    fc=S.BLUE if k < c else S.RED))
    bg.text(X0 + 10 * PITCH + 0.05, y, f"{c}/{n}", va="center", fontsize=SM, family=S.MONO,
            color=S.RED if c < n else S.MUTED, fontweight="bold" if bad else "normal")
# legend, right of the short rows (every mark used)
lx, ly = X0 + 4.2 * PITCH, Y0 - 3 * ROW
for j, (col, lab) in enumerate(((S.BLUE, "correct"), (S.RED, "wrong"))):
    yy = ly - j * ROW
    bg.add_patch(FancyBboxPatch((lx + 0.012, yy - T / 2 + 0.012), T - 0.024, T - 0.024,
                                boxstyle="round,pad=0.012,rounding_size=0.018", lw=0, fc=col))
    bg.text(lx + T + 0.04, yy, lab, va="center", fontsize=SM, color=S.MUTED)

# ---------------- timing rows on one seconds axis
at = fig.add_axes([X0 / W, 0.36 / H, (W - 0.12 - X0) / W, 0.48 / H])
rows = [("Gap between people", HUMAN_GAP[0], HUMAN_GAP[1], S.BAND_LINE, S.MUTED, f"{HUMAN_GAP[0]}–{HUMAN_GAP[1]} s"),
        ("Response delay", 0, st.median(lat), S.SWING, S.INK, f"{st.median(lat):.1f} s"),
        ("Speech after barge-in", 0, max(stop), S.RED, S.RED, f"{max(stop):.1f} s")]
for i, (lab, a, b, col, tc, txt) in enumerate(rows):
    y = 2 - i
    at.barh(y, b - a, left=a, height=0.6, color=col, zorder=2)
    at.text(b + 0.07, y, txt, va="center", fontsize=SM, family=S.MONO, color=tc, zorder=3)
    bg.text(X0 - 0.07, 0.36 + 0.48 * (y + 0.5) / 3, lab, ha="right", va="center", fontsize=S.FS,
            color=S.MUTED if i == 0 else S.INK)
at.set_xlim(0, 4.6)
at.set_ylim(-0.5, 2.5)
at.set_yticks([])
at.set_xticks([0, 1, 2, 3, 4])
at.spines["left"].set_visible(False)
at.set_xlabel("Seconds")
S.mono(at)

S.save(fig, "hero_draft.png", OUT)
print("saved", OUT / "hero_draft.png")
