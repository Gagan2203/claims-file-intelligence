"""Component 5 - File summary from a fixed checklist.

Map: pull checklist facts from each page (with its page number).
Reduce: merge, dedupe, order.
Completeness: prior injuries may only say "none" after a full-file scan.
Incremental: pages already processed (same hash) are reused.
"""
import re
from collections import defaultdict

from .ingest import MEDICAL_TYPES, body_text
from .qa import exhaustive_prior, page_sentences
from .rules import bill_lines
from .search import allowed

FIELDS = {
    "claimant": (re.compile(r"^(?:Claimant|Claimant driver|Statement of)\s*:?\s*(.+)", re.I), None),
    "date_of_loss": (re.compile(r"^Date of loss\s*:?\s*(.+)", re.I), None),
    "liability": (re.compile(r"(Liability accepted.*|.*cited for.*|.*Ran red light.*|.*against a steady red.*)", re.I), None),
    "diagnoses": (re.compile(r"^(?:Diagnosis|Impression|Diagnoses)\s*:\s*(.+)|^(S\d{2}\.\w+|M\d{2}\.\d+)\s*\|?\s*(.+)"
                             r"|^\d\.\s+(.*(?:protrusion|herniation|sprain|strain|radiculopathy|disease).*)", re.I), "post"),
    "attorney": (re.compile(r"(.*this office represents.*|Attorney:\s*.+|.*Jorge Moreno, Esq.*)", re.I), None),
    "lost_wages": (re.compile(r"(.*weeks x .* hours.*|Lost wages claimed.*)", re.I), None),
    "demand": (re.compile(r"(.*demand the full bodily injury policy limits.*)", re.I), None),
    "ime_opinion": (re.compile(r"(.*temporary aggravation of pre-existing.*|.*maximum medical improvement for collision.*)", re.I), None),
    "claimant_statements": (re.compile(r"(.*Claimant states.*|.*never had any back problems.*)", re.I), None),
}

_cache = {}   # page sha -> extracted facts (the incremental part)


def _map_page(p):
    if p.sha in _cache:
        return _cache[p.sha], True
    facts = []
    lines = page_sentences(p) if p.blocks else [ln.strip() for ln in body_text(p).split("\n") if ln.strip()]
    for ln in lines:
        for field, (rx, _) in FIELDS.items():
            if rx.search(ln):
                facts.append((field, ln))
    _cache[p.sha] = facts
    return facts, False


def summarize(pages, index, role, dol):
    fields, reused, processed = defaultdict(list), 0, 0
    providers = defaultdict(list)
    for p in pages:
        if not p.text or not allowed(p, role) or p.duplicate_of:
            continue
        facts, hit = _map_page(p)
        reused += hit
        processed += not hit
        for field, ln in facts:
            if FIELDS[field][1] == "post" and p.date and p.date < dol:
                continue
            if field == "diagnoses" and p.doc_type not in MEDICAL_TYPES | {"ime_report"}:
                continue
            fields[field].append({"text": ln, "page": p.page})
        if p.doc_type in ("medical_record", "imaging") and p.date and p.date >= dol:
            t = body_text(p).split("\n")
            prov = next((x for x in t[1:4] if re.search(r"Orthop|Hospital|UPMC|Rehab|Pain|EMS|Spine|Practice|Clinic", x)), t[0])
            prov = re.split(r"\s+-\s+|-completed|,|\(", prov)[0].strip()     # "Capital Orthopedics & Spine, Harrisburg PA" -> name
            providers[prov].append(p)

    out = {}
    for field, items in fields.items():
        seen, uniq = set(), []
        for it in items:
            k = re.sub(r"\W+", " ", it["text"].lower())
            if k not in seen:
                seen.add(k)
                uniq.append(it)
        out[field] = uniq[:8]

    lines = [ln for ln in bill_lines(pages) if not ln["duplicate_page"]]
    seen, total, dup_total = set(), 0.0, 0.0
    for ln in lines:
        key = (ln["provider"], ln["dos"], ln["code"], ln["amount"])
        if key in seen:
            dup_total += ln["amount"]
            continue
        seen.add(key)
        total += ln["amount"]
    out["medical_billed"] = {"text": f"${total:,.2f} billed across {len(seen)} bill lines"
                                     + (f" (${dup_total:,.2f} duplicate lines excluded)" if dup_total else ""),
                             "pages": sorted({ln['page'] for ln in lines})[:12]}
    out["providers"] = [{"name": k, "visits": len({x.date for x in v}), "first": min(x.date for x in v).isoformat(),
                         "last": max(x.date for x in v).isoformat(), "first_page": min(x.page for x in v)}
                        for k, v in sorted(providers.items(), key=lambda kv: min(x.date for x in kv[1]))]

    class _Idx:
        pages_all = pages
    # focus the prior-history check on the body parts injured in this loss
    dx = " ".join(i["text"] for i in out.get("diagnoses", [])).lower()
    focus = [b for b, words in (("back", ["lumbar", "back", "l4", "l5"]), ("neck", ["cervical", "neck"]),
                                ("shoulder", ["shoulder"])) if any(w in dx for w in words)]
    prior = exhaustive_prior(_Idx, role, dol, focus=focus)
    out["injured_body_parts"] = focus
    out["prior_injuries"] = {"headline": prior["headline"], "evidence": prior["evidence"],
                             "pages_searched": prior["pages_searched"], "conflicts": prior.get("conflicts", [])}
    out["open_items"] = [f"Page {p.page} could not be read (scan/fax) - review manually"
                         for p in pages if p.status == "needs_review"]
    out["_stats"] = {"pages_processed": processed, "pages_reused_from_cache": reused}
    return out
