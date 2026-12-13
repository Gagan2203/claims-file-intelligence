"""Component 1 - Ingest + parse.

Reads every page (OCR for image-only pages), keeps text blocks with their
position on the page, separates running headers/footers, classifies each
page, groups pages into documents, finds duplicates and tags sensitive pages.
"""
import hashlib
import re
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
import datetime as dt

import numpy as np
import pymupdf

from . import ocr


@dataclass
class Page:
    claim: str
    page: int                      # 1-based, as printed in citations
    text: str
    status: str = "ok"             # ok | ocr | needs_review
    confidence: float = 1.0
    doc_type: str = "other"
    doc_id: int = 0
    tags: set = field(default_factory=set)
    duplicate_of: int | None = None
    sha: str = ""
    width: float = 612
    height: float = 792
    blocks: list = field(default_factory=list)   # [{"bbox": [x0,y0,x1,y1], "text": str, "chrome": bool}]
    date: dt.date | None = None
    title: str = ""


# ---------------------------------------------------------------- reading
def _is_chrome(bbox, h):
    """Running header / footer band (page number, provider name, claim number)."""
    return bbox[3] < 0.085 * h or bbox[1] > 0.925 * h


def read_pdf(path, claim, use_ocr=True, on_page=None):
    pages = []
    can_ocr = use_ocr and ocr.available()
    with pymupdf.open(path) as doc:
        for i, pg in enumerate(doc, start=1):
            w, h = pg.rect.width, pg.rect.height
            raw = pg.get_text("blocks")
            blocks = [{"bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)],
                       "text": b[4].strip(), "chrome": _is_chrome(b, h)} for b in raw if b[6] == 0 and b[4].strip()]
            p = Page(claim, i, "\n".join(b["text"] for b in blocks), width=w, height=h, blocks=blocks)
            if len(p.text) < 30 and pg.get_images():
                # Image-only page (scan or fax): OCR it if we can; never drop it silently.
                if can_ocr:
                    lines = ocr.ocr_page(pg)
                    p.blocks = [{"bbox": [round(v, 1) for v in bb], "text": t, "raw": t, "conf": round(c, 2),
                                 "chrome": _is_chrome(bb, h) or "FROM:" in t} for bb, t, c in lines]
                    p.text = "\n".join(b["text"] for b in p.blocks)
                    p.status = "ocr"
                    p.confidence = round(float(np.mean([c for _, _, c in lines])), 3) if lines else 0.0
                else:
                    p.status, p.confidence = "needs_review", 0.0
            if on_page:
                on_page(i, len(doc))
            pages.append(p)
    # OCR clean-up: re-insert dropped spaces using the vocabulary of this file's text pages
    ocr_pages = [p for p in pages if p.status == "ocr"]
    if ocr_pages:
        vocab = ocr.build_vocab([p.text for p in pages if p.status == "ok"])
        for p in ocr_pages:
            for b in p.blocks:
                b["text"] = ocr.normalize(b["raw"], vocab)
            p.text = "\n".join(b["text"] for b in p.blocks)
    return pages


# ---------------------------------------------------------------- dates
DATE_PATTERNS = [
    re.compile(r"(?:Date\s*of\s*service|Visit\s*date|Exam\s*date|DOS|Collected|Date)\s*:?\s*(\d{1,2})/(\d{1,2})/(\d{2,4})", re.I),
    re.compile(r"(?:Date\s*of\s*service|Visit\s*date|Exam\s*date|DOS|Collected|Date)\s*:?\s*(\d{4})-(\d{2})-(\d{2})", re.I),
]


def find_date(text):
    """First labelled date on a page (formats vary by provider)."""
    m = DATE_PATTERNS[1].search(text)
    m1 = DATE_PATTERNS[0].search(text)
    if m1 and (not m or m1.start() < m.start()):
        mo, dy, yr = int(m1[1]), int(m1[2]), int(m1[3])
        yr = yr + 2000 if yr < 100 else yr
    elif m:
        yr, mo, dy = int(m[1]), int(m[2]), int(m[3])
    else:
        return None
    try:
        return dt.date(yr, mo, dy)
    except ValueError:
        return None


# ---------------------------------------------------------------- classify
DOC_RULES = [
    ("siu_note", ["SIU REFERRAL", "Special Investigations"]),
    ("legal_privileged", ["PRIVILEGED AND CONFIDENTIAL", "ATTORNEY-CLIENT"]),
    ("fnol", ["FIRST NOTICE OF LOSS"]),
    ("police_report", ["POLICE CRASH REPORT", "CRASH REPORTING FORM"]),
    ("repair_estimate", ["REPAIR ESTIMATE", "COLLISION ESTIMATE"]),
    ("photos", ["DAMAGE PHOTOGRAPHS"]),
    ("recorded_statement", ["RECORDED STATEMENT"]),
    ("adjuster_notes", ["ADJUSTER NOTES", "CLAIM DIARY"]),
    ("attorney_letter", ["LETTER OF REPRESENTATION", "represents James", "this office represents"]),
    ("demand_letter", ["POLICY LIMITS DEMAND", "TIME-LIMITED"]),
    ("ime_report", ["INDEPENDENT MEDICAL EXAMINATION"]),
    ("prior_claims_report", ["ISO CLAIMSEARCH", "CLAIM HISTORY REPORT"]),
    ("medical_bill", ["MEDICAL BILL", "ITEMIZED STATEMENT", "Amount billed", "CMS-1500", "UB-04", "HEALTH INSURANCE CLAIM FORM"]),
    ("imaging", ["MRI REPORT", "MRI LUMBAR", "MRI CERVICAL", "X-RAY REPORT", "Radiologist"]),
    ("pharmacy", ["PHARMACY PRESCRIPTION"]),
    ("wage_loss", ["WAGE AND SALARY"]),
    ("lien", ["SUBROGATION LIEN"]),
    ("lab_report", ["LABORATORY REPORT"]),
    ("authorization", ["AUTHORIZATION FOR RELEASE"]),
    ("correspondence", ["Sincerely", "Re: Acknowledgment", "Re: Records request"]),
    ("medical_record", ["EMERGENCY DEPARTMENT", "OFFICE VISIT", "PHYSICAL THERAPY", "DISCHARGE", "ORTHOPEDIC", "EMS PATIENT",
                        "PROCEDURE NOTE", "INTAKE QUESTIONNAIRE", "MEDICAL RECORDS", "NURSING NOTES", "Date of service",
                        "Diagnosis", "Assessment"]),
]
MEDICAL_TYPES = {"medical_record", "imaging", "medical_bill", "pharmacy", "lab_report"}


def classify(text):
    """Keyword-rule classifier on the page body. Returns (doc_type, confidence)."""
    head, best, score = text[:260].upper(), "other", 0.0
    up = text.upper()
    for dtype, keys in DOC_RULES:
        hits = sum(1 for k in keys if k.upper() in up)
        title_hit = any(k.upper() in head for k in keys)
        s = hits + (4 if title_hit else 0)      # the document title outweighs words used in its body
        if s > score:
            best, score = dtype, s
    return best, min(1.0, score / 3)


PAGE_X_OF_Y = re.compile(r"Page\s*(\d+)\s*of\s*(\d+)")
FAX_PAGE = re.compile(r"P\.?\s?0?(\d+)\b")


def segment(pages):
    """New document at 'Page 1 of N' (or fax page 01); otherwise when the title changes."""
    doc_id, prev = 0, None
    for p in pages:
        body = [b["text"] for b in p.blocks if not b.get("chrome")]
        chrome = " ".join(b["text"] for b in p.blocks if b.get("chrome"))
        p.title = (body[0].split("\n")[0] if body else (p.text.split("\n")[0] if p.text else f"Unreadable page {p.page}"))[:90]
        m, f = PAGE_X_OF_Y.search(chrome or p.text), FAX_PAGE.search(chrome)
        if m:
            new = m[1] == "1"
        elif p.status == "ocr" and f:
            new = f[1] == "1"
        else:
            base = re.sub(r"\s*-\s*(continued|page \d+)$", "", p.title, flags=re.I)
            new = base != prev or "VISIT" in base or "DAILY NOTE" in base
            prev = base
        if new or doc_id == 0:
            doc_id += 1
        p.doc_id = doc_id
    # one type per document: the type of its first page, unless a later page is more specific
    by_doc = {}
    for p in pages:
        by_doc.setdefault(p.doc_id, []).append(p)
    for ps in by_doc.values():
        t = Counter(x.doc_type for x in ps if x.doc_type != "other").most_common(1)
        dtype = ps[0].doc_type if ps[0].doc_type != "other" else (t[0][0] if t else "other")
        for x in ps:
            x.doc_type = dtype


# ---------------------------------------------------------------- dedupe
_P = (1 << 61) - 1
_rng = np.random.default_rng(42)
_A = _rng.integers(1, _P, 64, dtype=np.uint64)
_B = _rng.integers(0, _P, 64, dtype=np.uint64)


def body_text(p):
    return "\n".join(b["text"] for b in p.blocks if not b.get("chrome")) or p.text


def _norm(text):
    text = re.sub(r"\((?:copy|resubmitted)[^)]*\)", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text.lower()).strip()


def _minhash(text):
    words = _norm(text).split()
    sh = {zlib.crc32(" ".join(words[i:i + 4]).encode()) for i in range(max(1, len(words) - 3))}
    x = np.fromiter(sh, dtype=np.uint64)
    return ((np.outer(_A, x) + _B[:, None]) % _P).min(axis=1)


def dedupe(pages, threshold=0.85, bands=16):
    """Exact (SHA-256 of the page body) then near-duplicate (MinHash + LSH banding)."""
    seen = {}
    for p in pages:
        p.sha = hashlib.sha256(_norm(body_text(p)).encode()).hexdigest()
        if p.text and p.sha in seen:
            p.duplicate_of = seen[p.sha]
        else:
            seen.setdefault(p.sha, p.page)
    sigs = {p.page: _minhash(body_text(p)) for p in pages if p.text and p.duplicate_of is None}
    rows = 64 // bands
    buckets = {}
    for pg, sig in sigs.items():
        for b in range(bands):
            buckets.setdefault((b, sig[b * rows:(b + 1) * rows].tobytes()), []).append(pg)
    by_page = {p.page: p for p in pages}
    for members in buckets.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                pb = by_page[b]
                if pb.duplicate_of is None and by_page[a].doc_type == pb.doc_type:
                    if (sigs[a] == sigs[b]).mean() >= threshold:
                        pb.duplicate_of = a


# ---------------------------------------------------------------- sensitivity
TAG_RULES = {
    "siu": re.compile(r"\bSIU\b|Special Investigations", re.I),
    "privileged": re.compile(r"PRIVILEGED|ATTORNEY-CLIENT|WORK PRODUCT", re.I),
    "phi": re.compile(r"\bDOB\b|Patient:|\bMRN\b|Diagnosis|Assessment|\bSSN\b|\b[A-TV-Z]\d{2}\.\d", re.I),
}


def tag(pages):
    for p in pages:
        p.tags = {t for t, rx in TAG_RULES.items() if rx.search(p.text)}
        # A diary line that merely mentions an SIU referral is not SIU content; the SIU document itself is.
        if "siu" in p.tags and p.doc_type not in ("siu_note",):
            p.tags.discard("siu")
        if "privileged" in p.tags and p.doc_type not in ("legal_privileged",):
            p.tags.discard("privileged")
    # A whole document inherits the strongest restriction of any of its pages.
    by_doc = {}
    for p in pages:
        by_doc.setdefault(p.doc_id, set()).update(p.tags & {"siu", "privileged"})
    for p in pages:
        p.tags |= by_doc[p.doc_id]


def ingest(path, claim, trace=None, use_ocr=True):
    """Run the ingest steps. `trace(step, seconds, summary)` is called after each step."""
    t = time.perf_counter()

    def mark(step, summary):
        nonlocal t
        if trace:
            trace(step, round(time.perf_counter() - t, 2), summary)
        t = time.perf_counter()

    pages = read_pdf(path, claim, use_ocr=use_ocr)
    mark("extract", {"pages": len(pages), "text_pages": sum(p.status == "ok" for p in pages),
                     "ocr_pages": [p.page for p in pages if p.status == "ocr"],
                     "unreadable": [p.page for p in pages if p.status == "needs_review"],
                     "blocks": sum(len(p.blocks) for p in pages),
                     "chrome_blocks": sum(1 for p in pages for b in p.blocks if b.get("chrome"))})
    for p in pages:
        p.doc_type, conf = classify(body_text(p)) if p.text else ("unreadable", 0.0)
        if p.status == "ok":
            p.confidence = round(max(conf, 0.34), 2)
        p.date = find_date(body_text(p))
    segment(pages)
    mark("classify", {"doc_types": dict(Counter(p.doc_type for p in pages).most_common()),
                      "documents": len({p.doc_id for p in pages}),
                      "dated_pages": sum(1 for p in pages if p.date)})
    dedupe(pages)
    mark("dedupe", {"duplicates": [{"page": p.page, "duplicate_of": p.duplicate_of} for p in pages if p.duplicate_of]})
    tag(pages)
    mark("tag", {t: [p.page for p in pages if t in p.tags] for t in ("siu", "privileged", "phi")})
    return pages


def report(pages):
    return {
        "pages": len(pages),
        "documents": len({p.doc_id for p in pages}),
        "doc_types": dict(Counter(p.doc_type for p in pages).most_common()),
        "needs_review": [p.page for p in pages if p.status == "needs_review"],
        "ocr_pages": [{"page": p.page, "confidence": p.confidence} for p in pages if p.status == "ocr"],
        "duplicates": [{"page": p.page, "duplicate_of": p.duplicate_of} for p in pages if p.duplicate_of],
        "restricted": {t: [p.page for p in pages if t in p.tags] for t in ("siu", "privileged")},
        "phi_pages": sum(1 for p in pages if "phi" in p.tags),
    }
