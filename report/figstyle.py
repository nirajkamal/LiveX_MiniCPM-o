"""Figure tokens (DESIGN_SYSTEM.md in this folder) and helpers for matplotlib figures and image post-processing.

    import figstyle as S
    fig, ax = S.axes(S.THIRD, 1.55)
    ...
    S.save(fig, "R1_result.png", out_dir)
    S.boxed("H1_hero.png", 7.0, out_dir)          # hero-style panel border drawn into a copy
    S.lettered("R4a.png", "a", 1.74, out_dir)      # panel letter drawn into a copy
"""
from pathlib import Path

# ---- sizes, inches (final widths; design at these, never scale in LaTeX)
FULL, HALF, THIRD = 5.50, 2.68, 1.74          # one-column text 5.5 in
FULL2, COL2, GRID2 = 7.0, 3.4, 1.66           # two columns: across, one column, 2 x 2 grid cell
DPI = 600

# ---- colours
INK, STANCE, MUTED = "#222222", "#111111", "#6B6B6B"
EDGE, HAIR, LIGHT = "#4A4A4A", "#666666", "#C9C9C4"
CARD, BOX, PILL, FACE = "#F4F4F1", "#ECECE6", "#E2E2DE", "#E4E4E0"
BODY, BAND, BAND_LINE, SWING = "#F1E3B5", "#E3E5EC", "#8C8E98", "#D6D6D6"
BLUE, RED = "#2F6FD0", "#E8696B"
GROUPS = ["#FFA9A9", "#A9B6F9", "#F7A6EA", "#C4F2A2", "#9FE3DA", "#FFD0A1", "#D6C2F7", "#DDD9A0"]
GROUPS_SAT = ["#F0605D", "#4F8FF0", "#F06BD8", "#7CC642", "#35B8A8", "#F28B50", "#9A6FE8", "#A8A23A"]
PANEL_BORDER, PANEL_FILL = "#E4E4E4", "#FDFDFD"

# ---- weights (pt) and type
HAIR_LW, THIN_LW = 0.25, 0.5
SANS = ["Arial", "Inter", "DejaVu Sans"]
MONO = ["Consolas", "Roboto Mono", "DejaVu Sans Mono"]
FS = 7.5


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": SANS, "font.size": FS, "axes.labelsize": FS,
        "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 1, "legend.frameon": False,
        "axes.linewidth": HAIR_LW * 2, "axes.edgecolor": EDGE, "axes.labelcolor": INK, "text.color": INK,
        "xtick.major.width": HAIR_LW * 2, "ytick.major.width": HAIR_LW * 2, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": DPI, "figure.dpi": 100})
    return plt


def axes(w, h, l=0.42, r=0.06, b=0.34, t=0.08):
    """A figure of the final size (inches) with one axes; margins in inches."""
    plt = _plt()
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([l / w, b / h, (w - l - r) / w, (h - b - t) / h])
    return fig, ax


def mono(ax):
    """Tick labels in the mono font."""
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontfamily(MONO)


def save(fig, name, out_dir):
    """PNG at 600 dpi at the final size (no tight bbox: the size is the design size), plus SVG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI)
    fig.savefig((out / name).with_suffix(".svg"))
    _plt().close(fig)
    return out / name


def boxed(name, w_in, out_dir):
    """Hero-style panel drawn into a copy '<name>_boxed.png': 0.4 pt border, 3 pt padding, near-white fill.
    Returns the width of the boxed image in inches (w_in + 6.8 pt)."""
    from PIL import Image, ImageDraw
    p = Path(out_dir) / name
    im = Image.open(p).convert("RGB")
    ppi = im.width / w_in
    pad, rule = round(3.4 / 72 * ppi), max(2, round(0.4 / 72 * ppi))
    out = Image.new("RGB", (im.width + 2 * pad, im.height + 2 * pad), PANEL_FILL)
    out.paste(im, (pad, pad))
    ImageDraw.Draw(out).rectangle([0, 0, out.width - 1, out.height - 1], outline=PANEL_BORDER, width=rule)
    out.save(p.with_name(p.stem + "_boxed.png"), dpi=(round(ppi), round(ppi)))
    return w_in + 6.8 / 72


def lettered(name, letter, w_in, out_dir, pt=9, font="arialbd.ttf"):
    """Panel letter (sans bold, top-left) drawn into a copy '<name>_<letter>.png'."""
    from PIL import Image, ImageDraw, ImageFont
    p = Path(out_dir) / name
    im = Image.open(p).convert("RGB")
    f = ImageFont.truetype(font, round(im.width / w_in * pt / 72))
    ImageDraw.Draw(im).text((round(im.width * 0.012), round(im.width * 0.004)), letter, font=f, fill=INK)
    q = p.with_name(p.stem + "_" + letter + ".png")
    im.save(q, dpi=(DPI, DPI))
    return q
