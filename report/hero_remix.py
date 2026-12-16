"""Hero remix (full width, 5.5 in): camera frames the model received with its quoted answers (top), the VideoFDB
landscape and one tile per scripted response (bottom).

Run from this folder:  python hero_remix.py   ->  figures/drafts/hero_remix.png + .svg
Frames and quotes are the ones of make_figures.fig_inputs; VideoFDB rows and ACC as in hero_draft.py; timings are
read from results/clips_q4_k_m/*.csv.
"""
import csv
import statistics as st
import textwrap
from pathlib import Path

from matplotlib.patches import FancyBboxPatch
from PIL import Image

import figstyle as S

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "clips_q4_k_m"
OUT = Path(__file__).resolve().parent / "figures" / "drafts"
CH = Path("C:/livex_minicpm/chunks")
plt = S._plt()

CELLS = [  # clip, frame index, question, answer (verbatim from fig_inputs), correct
    ("change_01", 16, "And what about now? What do you see?",
     "Now there is a brown horse walking slowly inside a stable. It has a red halter ...", True),
    ("gesture_fist", 5, "What hand gesture am I making?", "You're holding your fist up.", True),
    ("gesture_ok", 5, "What hand gesture am I making?",
     "You're holding up three fingers, which is often called making a peace sign ...", False),
    ("negative_00", 5, "What am I holding in my hand right now?",
     "It seems like you're holding a smartphone or another small device.", False),
]
VFDB = [("Human reference", 4.20, 1400), ("MiniCPM-o 4.5", 3.40, 720), ("Gemini 2.5 Flash Native", 3.17, 3160),
        ("Gemini 3.1 Flash Live", 2.84, 1720), ("gpt-realtime", 2.75, 5400), ("gpt-realtime-mini", 2.73, 5320),
        ("VITA-1.5", 1.76, 400), ("MiniOmni2", 1.19, 3080)]
ACC = [("Scene description", 8, 8), ("Spoken Q&A", 8, 8), ("Persona prompt", 4, 4), ("Barge-in", 2, 2),
       ("Mid-sentence pause", 1, 1), ("Recall of user facts", 1, 2), ("Scene change", 6, 8), ("Hand gesture", 7, 10),
       ("Absent person", 0, 4)]
HUMAN_GAP = (0.2, 0.5)

utt = list(csv.DictReader(open(RES / "q4_full_utterances.csv", encoding="utf-8")))
clips = list(csv.DictReader(open(RES / "q4_full_clips.csv", encoding="utf-8")))
lat = [float(r["latency_s"]) for r in utt if r["latency_s"]]
stop = [float(c["bargein_stop_s"]) for c in clips if c["bargein_stop_s"]]

W = S.FULL
BH = 2.26                                   # bottom block height
GAPX = 0.08
IW = (W - 3 * GAPX) / 4
IH = IW * 0.75
TXT = 0.79                                  # text block under a frame
H = BH + 0.10 + TXT + IH + 0.03
SM = S.FS - 0.5                             # 7 pt
LH = 0.118                                  # line pitch for 7 pt (in)
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")

# ---------------- top: frames with question and answer
y_img = H - 0.03 - IH
for k, (clip, idx, q, a, ok) in enumerate(CELLS):
    x0 = k * (IW + GAPX)
    col = S.BLUE if ok else S.RED
    ax = fig.add_axes([(x0 + 0.01) / W, y_img / H, (IW - 0.02) / W, IH / H])
    ax.imshow(Image.open(CH / clip / f"{clip}_{idx:04d}.jpg"), aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(col); s.set_linewidth(1.2)
    ax.text(0.04, 0.94, "correct" if ok else "wrong", transform=ax.transAxes, ha="left", va="top", fontsize=SM,
            color="white", weight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
    ql = textwrap.wrap("User: " + q, 27)
    al = textwrap.wrap("Model: " + a, 27)
    y = y_img - 0.06
    bg.text(x0, y, "\n".join(ql), va="top", ha="left", fontsize=SM, color=S.MUTED, linespacing=1.12)
    bg.text(x0, y - LH * len(ql) - 0.03, "\n".join(al), va="top", ha="left", fontsize=SM,
            color=S.INK if ok else S.RED, linespacing=1.12)
bg.plot([0, W], [BH + 0.04, BH + 0.04], color=S.LIGHT, lw=0.45)


def heading(x, letter, text):
    bg.text(x, BH - 0.13, letter, fontsize=9, fontweight="bold", va="center")
    bg.text(x + 0.16, BH - 0.135, text, fontsize=7, family=S.MONO, style="italic", color=S.MUTED, va="center")


# ---------------- a: the landscape
heading(0.04, "a", "PUBLISHED BENCHMARK (VIDEOFDB)")
ax = fig.add_axes([0.40 / W, 0.36 / H, 2.08 / W, 1.56 / H])
LAB = {"Human reference": (0.2, 0, "left"), "MiniCPM-o 4.5": (0.2, 0.0, "left"),
       "Gemini 2.5 Flash Native": (0.2, 0.0, "left"), "Gemini 3.1 Flash Live": (0.0, -0.23, "center"),
       "gpt-realtime": (-0.2, 0.04, "right"), "gpt-realtime-mini": (0.12, -0.23, "right"),
       "VITA-1.5": (0.2, 0, "left"), "MiniOmni2": (0.2, 0, "left")}
for name, sc, ms in VFDB:
    me, hum = name.startswith("MiniCPM"), name.startswith("Human")
    col = S.BLUE if me else (S.INK if hum else S.MUTED)
    ax.scatter(ms / 1000, sc, s=62 if me else (46 if hum else 20), marker="*" if hum else "o", color=col,
               edgecolor="none", zorder=4 if me else 3)
    dx, dy, ha = LAB[name]
    ax.text(ms / 1000 + dx, sc + dy, name, ha=ha, va="center", color=col, zorder=5,
            fontsize=S.FS if me else SM, fontweight="bold" if me else "normal")
ax.set_xlim(0, 6); ax.set_ylim(1, 4.5)
ax.set_xticks(range(0, 7)); ax.set_yticks([1, 2, 3, 4])
ax.grid(color=S.LIGHT, lw=S.HAIR_LW); ax.set_axisbelow(True)
ax.set_xlabel("Median response timing (s)"); ax.set_ylabel("Overall score (0–5)")
S.mono(ax)
bg.plot([2.67, 2.67], [0.10, BH - 0.04], color=S.LIGHT, lw=0.45)

# ---------------- b: one tile per scripted response
heading(2.78, "b", "SCRIPTED TESTS: ONE TILE PER RESPONSE")
X0, PITCH, T = 3.86, 0.108, 0.086
Y0, ROW = 1.955, 0.132


def tile(x, y, col):
    bg.add_patch(FancyBboxPatch((x + 0.012, y - T / 2 + 0.012), T - 0.024, T - 0.024,
                                boxstyle="round,pad=0.012,rounding_size=0.018", lw=0, fc=col))


for i, (name, c, n) in enumerate(ACC):
    y = Y0 - i * ROW
    bad = c == 0
    bg.text(X0 - 0.07, y, name, ha="right", va="center", fontsize=S.FS, fontweight="bold" if bad else "normal")
    for k in range(n):
        tile(X0 + k * PITCH, y, S.BLUE if k < c else S.RED)
    bg.text(X0 + 10 * PITCH + 0.05, y, f"{c}/{n}", va="center", fontsize=SM, family=S.MONO,
            color=S.RED if c < n else S.MUTED, fontweight="bold" if bad else "normal")
lx = X0 + 4.2 * PITCH
for j, (col, lab) in enumerate(((S.BLUE, "correct"), (S.RED, "wrong"))):
    yy = Y0 - (3 + j) * ROW
    tile(lx, yy, col)
    bg.text(lx + T + 0.04, yy, lab, va="center", fontsize=SM, color=S.MUTED)

TH = 0.42
at = fig.add_axes([X0 / W, 0.36 / H, (W - 0.12 - X0) / W, TH / H])
rows = [("Gap between people", HUMAN_GAP[0], HUMAN_GAP[1], S.BAND_LINE, S.MUTED, f"{HUMAN_GAP[0]}–{HUMAN_GAP[1]} s"),
        ("Response delay", 0, st.median(lat), S.SWING, S.INK, f"{st.median(lat):.1f} s"),
        ("Speech after barge-in", 0, max(stop), S.RED, S.RED, f"{max(stop):.1f} s")]
for i, (lab, a, b, col, tc, txt) in enumerate(rows):
    y = 2 - i
    at.barh(y, b - a, left=a, height=0.6, color=col, zorder=2)
    at.text(b + 0.07, y, txt, va="center", fontsize=SM, family=S.MONO, color=tc, zorder=3)
    bg.text(X0 - 0.07, 0.36 + TH * (y + 0.5) / 3, lab, ha="right", va="center", fontsize=S.FS,
            color=S.MUTED if i == 0 else S.INK)
at.set_xlim(0, 4.6); at.set_ylim(-0.5, 2.5)
at.set_yticks([]); at.set_xticks([0, 1, 2, 3, 4])
at.spines["left"].set_visible(False)
at.set_xlabel("Seconds")
S.mono(at)

S.save(fig, "hero_remix.png", OUT)
print("saved", OUT / "hero_remix.png", W, round(H, 2))
