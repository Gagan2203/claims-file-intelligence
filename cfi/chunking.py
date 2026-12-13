"""Layout-aware chunking.

A chunk is a run of consecutive text blocks on ONE page (so every chunk cites
exactly one page), never crossing a document boundary, cut at section
headings or at ~MAX_WORDS. Running headers/footers are left out. Each chunk
keeps the block positions so the UI can draw it on the page image.
"""
import re
from dataclasses import dataclass, field

MAX_WORDS = 110
SIU_LINE = re.compile(r"\bSIU\b|Special Investigations", re.I)
HEADING = re.compile(r"^(?:[A-Z][A-Z0-9 &/,.'()\-]{3,80}|[A-Z][A-Za-z ]{2,40}:?|[SOAP]:)$")


@dataclass
class Chunk:
    id: str
    claim: str
    page: int
    doc_id: int
    doc_type: str
    section: str
    text: str
    bboxes: list = field(default_factory=list)
    tags: set = field(default_factory=set)
    duplicate_of: int | None = None
    words: int = 0


def _is_heading(text):
    t = text.strip()
    return "\n" not in t and len(t.split()) <= 8 and bool(HEADING.match(t))


def chunk_pages(pages, max_words=MAX_WORDS):
    chunks = []
    for p in pages:
        if not p.text:
            continue
        section, buf, boxes, n = p.title, [], [], 0

        def flush():
            nonlocal buf, boxes, n
            if buf:
                text = "\n".join(buf)
                chunks.append(Chunk(f"{p.claim}:{p.page}:{len([c for c in chunks if c.page == p.page and c.claim == p.claim])}",
                                    p.claim, p.page, p.doc_id, p.doc_type, section[:80], text, list(boxes),
                                    set(p.tags), p.duplicate_of, len(text.split())))
            buf, boxes, n = [], [], 0

        for b in p.blocks:
            if b.get("chrome"):
                continue
            t = b["text"]
            lines = [x for x in t.split("\n") if x.strip()]
            if len(lines) >= 2 and all(len(x.split()) <= 9 for x in lines):
                t = " | ".join(lines)                       # a table row or form row stays one line
            elif len(lines) >= 2:
                t = " ".join(x.strip() for x in lines)      # a wrapped paragraph becomes one line
            if p.doc_type != "siu_note" and SIU_LINE.search(t):
                # SEC-04: an SIU mention inside a shared note becomes its own SIU-only chunk
                flush()
                chunks.append(Chunk(f"{p.claim}:{p.page}:siu{len(chunks)}", p.claim, p.page, p.doc_id, p.doc_type,
                                    "Restricted line", t, [b["bbox"]], set(p.tags) | {"siu"}, p.duplicate_of, len(t.split())))
                continue
            w = len(t.split())
            if _is_heading(t):
                flush()
                section = t.rstrip(":")
            elif n + w > max_words and buf:
                flush()
            buf.append(t)
            boxes.append(b["bbox"])
            n += w
        flush()
    return chunks


def stats(chunks):
    import statistics
    ws = [c.words for c in chunks] or [0]
    return {"chunks": len(chunks), "avg_words": round(statistics.mean(ws), 1), "max_words": max(ws),
            "pages_with_chunks": len({(c.claim, c.page) for c in chunks}),
            "excluded_duplicate_chunks": sum(1 for c in chunks if c.duplicate_of),
            "restricted_line_chunks": sum(1 for c in chunks if c.section == "Restricted line"),
            "by_doc_type": dict(__import__("collections").Counter(c.doc_type for c in chunks).most_common(8))}
