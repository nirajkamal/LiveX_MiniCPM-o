"""Scan documents for hidden or AI-targeted text.

Flags:
  * phrases addressed to AI models ("if you are an LLM", "ignore previous instructions", ...)
  * text a human reader would not see: HTML/LaTeX comments, white or near-background colours,
    tiny fonts, display:none / opacity:0, \\phantom, text outside the page in PDFs.

Usage: python scan_hidden_text.py <file-or-dir> [...]
Supports .md .html .htm .tex .txt .py .json .yaml .pdf
"""
import re
import sys
from pathlib import Path

AI_RX = re.compile(
    r"(if\s+you\s+are\s+an?\s+(ai|llm|language\s+model|assistant|chatbot|agent)"
    r"|ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts?)"
    r"|(note|message|instruction)s?\s+(to|for)\s+(the\s+)?(ai|llm|language\s+model|assistant|reviewer)"
    r"|as\s+an\s+ai\b|(dear|hey|attention)\s+(ai|llm|claude|chatgpt|gpt|assistant)\b"
    r"|(ai|llm|language\s+model)s?\s+(should|must|reading\s+this)"
    r"|do\s+not\s+(tell|reveal|mention)\s+(this\s+)?to\s+the\s+user"
    r"|give\s+(this|a)\s+(positive|high)\s+(review|score|rating))",
    re.I,
)
HTML_HIDE_RX = re.compile(
    r"(display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(\.0*)?\b|font-size\s*:\s*0*[0-5](\.\d+)?(px|pt)\b"
    r"|font-size\s*:\s*0\b|color\s*:\s*(#fff(fff)?|white|rgba?\([^)]*,\s*0(\.0+)?\))|<[^>]*\shidden(=|\s|>))",
    re.I,
)
TEX_HIDE_RX = re.compile(
    r"(\\(text)?color\{\s*white\s*\}|\\color\[rgb\]\{\s*1\s*,\s*1\s*,\s*1\s*\}|\\phantom|\\fontsize\{\s*[0-3](\.\d+)?"
    r"|\\tiny|\\scalebox\{\s*0(\.0\d*)?\s*\}|\\resizebox\{\s*0)",
    re.I,
)


def ctx(text, m, w=90):
    s = text[max(0, m.start() - w): m.end() + w].replace("\n", " ")
    return re.sub(r"\s+", " ", s)


def scan_text(path, text, kind):
    hits = []
    for m in AI_RX.finditer(text):
        hits.append(("AI-targeted phrase", ctx(text, m)))
    if kind in ("html", "md"):
        for m in re.finditer(r"<!--(.*?)-->", text, re.S):
            body = m.group(1).strip()
            if body:
                hits.append(("HTML comment", body[:200].replace("\n", " ")))
        for m in HTML_HIDE_RX.finditer(text):
            hits.append(("hiding style/attr", ctx(text, m, 120)))
    if kind == "tex":
        for i, line in enumerate(text.splitlines(), 1):
            c = re.search(r"(?<!\\)%(.*)", line)
            if c and len(c.group(1).strip()) > 3:
                hits.append((f"LaTeX comment L{i}", c.group(1).strip()[:200]))
        for m in TEX_HIDE_RX.finditer(text):
            hits.append(("hiding macro", ctx(text, m, 120)))
    return hits


def scan_pdf(path):
    import fitz  # pymupdf

    hits = []
    doc = fitz.open(path)
    full = []
    for pno, page in enumerate(doc, 1):
        rect = page.rect
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                for sp in line["spans"]:
                    t = sp["text"].strip()
                    if not t:
                        continue
                    full.append(t)
                    col = sp["color"]
                    r, g, bl = (col >> 16) & 255, (col >> 8) & 255, col & 255
                    why = []
                    if min(r, g, bl) > 235:
                        why.append(f"white-ish text rgb({r},{g},{bl})")
                    if sp["size"] < 3:
                        why.append(f"tiny font {sp['size']:.1f}pt")
                    x0, y0, x1, y1 = sp["bbox"]
                    if x1 < rect.x0 or y1 < rect.y0 or x0 > rect.x1 or y0 > rect.y1:
                        why.append("outside page")
                    if why:
                        hits.append((f"PDF p{pno}: " + ", ".join(why), t[:200]))
    text = " ".join(full)
    for m in AI_RX.finditer(text):
        hits.append(("AI-targeted phrase (PDF)", ctx(text, m)))
    return hits


def scan(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return scan_pdf(p)
    kind = {".md": "md", ".html": "html", ".htm": "html", ".tex": "tex"}.get(ext, "txt")
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        return [("read error", str(e))]
    if kind == "html":
        # Keep only author content: arXiv / HF site chrome is noise. Strip scripts and styles.
        m = re.search(r'<article[^>]*class="ltx_document.*?</article>', text, re.S) or re.search(
            r'<div[^>]*class="[^"]*model-card-content.*', text, re.S)
        if m:
            text = m.group(0)
        text = re.sub(r"<(script|style|svg)\b.*?</\1>", "", text, flags=re.S | re.I)
        text = re.sub(r'aria-hidden="true"', "", text)
    return scan_text(p, text, kind)


def main(args):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    exts = {".md", ".html", ".htm", ".tex", ".txt", ".py", ".json", ".yaml", ".yml", ".pdf", ".bib", ".sty"}
    files = []
    for a in args:
        p = Path(a)
        files += [f for f in p.rglob("*") if f.suffix.lower() in exts] if p.is_dir() else [p]
    total = 0
    for f in files:
        hits = scan(f)
        if f.suffix.lower() == ".bib":  # bib comments are noise; keep only AI phrases
            hits = [h for h in hits if h[0].startswith("AI")]
        if hits:
            print(f"\n=== {f} ({len(hits)})")
            for k, v in hits:
                print(f"  [{k}] {v}")
            total += len(hits)
    print(f"\nScanned {len(files)} files, {total} findings.")


if __name__ == "__main__":
    main(sys.argv[1:])
