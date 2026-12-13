"""OCR for image-only pages (RapidOCR, runs offline on CPU)."""
import numpy as np

DPI = 150
_engine = None


def available():
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def ocr_page(page):
    """Return [(bbox_in_pdf_points, text, confidence)] for one PyMuPDF page."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    pix = page.get_pixmap(dpi=DPI)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
    res, _ = _engine(img)
    k = 72 / DPI
    out = []
    for box, text, conf in res or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        out.append(([min(xs) * k, min(ys) * k, max(xs) * k, max(ys) * k], text, float(conf)))
    out.sort(key=lambda r: (round(r[0][1] / 6), r[0][0]))   # reading order: rows, then left to right
    return out


# ---------------------------------------------------------------- clean-up
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[A-Za-z]+|\d[\d/.,%:-]*\d%?|\d|[^\sA-Za-z\d]")
BASE_WORDS = """a an the of and or to in on at by for with from after before as is was be been are not no yes
date service patient pain low back neck neck work injury lifting initial evaluation therapy physical core manual
records treatment discharge return residual intermittent heavy flexion deg prolonged standing reports tolerated well
history have had this you your yes got better prior injections surgery auto accident attorney represented where now
completed new name referred questionnaire intake""".split()


def build_vocab(texts):
    c = Counter(BASE_WORDS * 50)
    for t in texts:
        c.update(w.lower() for w in re.findall(r"[A-Za-z]{2,}", t))
    total = sum(c.values())
    return {w: math.log(total / n) for w, n in c.items()}, math.log(total) + 6


def _segment(word, cost, unknown):
    """Split a run of letters into the cheapest sequence of known words (dynamic programming)."""
    s = word.lower()
    best = [(0.0, 0)] + [(float("inf"), 0)] * len(s)
    for i in range(1, len(s) + 1):
        for j in range(max(0, i - 20), i):
            piece = s[j:i]
            c = best[j][0] + cost.get(piece, unknown * len(piece) if len(piece) > 1 else unknown)
            if c < best[i][0]:
                best[i] = (c, j)
    out, i = [], len(s)
    while i > 0:
        j = best[i][1]
        out.append(word[j:i])
        i = j
    return list(reversed(out))


def normalize(text, vocab):
    """Re-insert spaces that low-resolution OCR drops ('Lowbackpain6/10' -> 'Low back pain 6/10')."""
    cost, unknown = vocab
    out = []
    for raw in text.split(" "):
        if re.match(r"^\(?[A-Z]\d{2}\.\w+\)?[.,]?$", raw):      # ICD-10 codes stay as they are
            out.append(raw)
            continue
        parts = []
        for tok in _TOKEN.findall(raw):
            if tok.isalpha() and len(tok) >= 7 and tok.lower() not in cost:
                seg = _segment(tok, cost, unknown)
                # accept a split only when every piece is a known word ("Continue" stays whole)
                ok = all(x.lower() in cost for x in seg) and sum(len(x) == 1 for x in seg) <= 1
                parts.extend(seg if ok else [tok])
            else:
                parts.append(tok)
        s = ""
        for k, tok in enumerate(parts):
            if not s:
                s = tok
            elif re.match(r"[^\w(]", tok) and tok not in "&":
                s += tok                                    # punctuation sticks to the word before
            elif s[-1] in "/(-" or (tok[0].isdigit() and len(parts[k - 1]) == 1 and parts[k - 1].isalpha()):
                s += tok                                    # keep L4-L5, S33.5, 3/10 together
            else:
                s += " " + tok
        out.append(s)
    joined = re.sub(r"([,.;])(?=[A-Za-z])", r"\1 ", " ".join(out))
    return re.sub(r":(?=[A-Za-z\d])", ": ", joined).replace(" .", ".")
