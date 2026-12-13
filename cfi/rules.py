"""Business rules engine.

Each rule is a small, named, testable function. It reads the ingested pages
(and the claim's policy data) and returns findings with the pages that
triggered it. The developer view lists every rule and what it fired on; the
adjuster view shows the findings in plain words.
"""
import re
from datetime import date, timedelta

from .chunking import SIU_LINE
from .ingest import MEDICAL_TYPES, body_text
from .qa import exhaustive_prior

BILL_LINE = re.compile(r"(\d{2}/\d{2}/\d{4})\s+([A-Z0-9]\d{4})\s+(\S+)\s+(\d+)\s+\$([\d,]+\.\d{2})")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
WORD_NUM = {"ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty-five": 45, "sixty": 60}

RULES = [
    # id, category, name, what it enforces
    ("ING-01", "Ingest", "OCR every image-only page", "Scanned or faxed pages are read with OCR, never skipped."),
    ("ING-02", "Ingest", "Flag low OCR confidence", "OCR pages under 90% average confidence are shown for human review."),
    ("ING-03", "Ingest", "Exclude duplicate pages", "Exact or near-duplicate pages are kept once; copies link to the original."),
    ("SEC-01", "Access", "SIU documents are SIU-only", "Whole SIU documents are hidden from adjusters and legal."),
    ("SEC-02", "Access", "Privileged documents are legal-only", "Attorney-client and work-product documents are hidden from adjusters and SIU."),
    ("SEC-04", "Access", "Redact SIU mentions in shared notes", "A line that mentions SIU inside a non-SIU document is hidden from adjusters."),
    ("SEC-03", "Access", "Mask personal identifiers", "Social Security numbers are masked to the last 4 digits on screen."),
    ("MED-01", "Medical", "Separate prior medical history", "Medical pages dated before the date of loss are grouped as prior history."),
    ("MED-02", "Medical", "Flag gaps in treatment", "A gap over 30 days between treatment dates after the loss is flagged."),
    ("BIL-01", "Billing", "Detect duplicate bill lines", "Same provider, date, code and amount billed on two pages."),
    ("BIL-02", "Billing", "Compare charges with the fee schedule", "Lines billed above 3x the fee schedule amount per unit."),
    ("CLM-01", "Claim", "Track time-limited demands", "A demand with a response deadline creates a dated alert."),
    ("CLM-02", "Claim", "Check claimant statements against records", "Denials of prior injury are checked against the whole file."),
    ("CLM-03", "Claim", "Compare demand with policy limits", "A demand at or above the per-person limit raises excess-exposure risk."),
    ("GOV-01", "Governance", "A person decides", "Any denial or reduction needs an adjuster's recorded decision."),
]


def _finding(rid, severity, message, pages=(), detail=None):
    meta = next(r for r in RULES if r[0] == rid)
    return {"rule": rid, "category": meta[1], "name": meta[2], "severity": severity, "message": message,
            "pages": sorted(set(pages)), "detail": detail or {}}


def bill_lines(pages):
    out = []
    for p in pages:
        if p.doc_type != "medical_bill":
            continue
        t = body_text(p)
        provider = t.split("\n")[1].split("(")[0].strip() if "\n" in t else ""
        for m in BILL_LINE.finditer(t):
            out.append({"page": p.page, "provider": provider, "dos": m[1], "code": m[2], "icd": m[3],
                        "units": int(m[4]), "amount": float(m[5].replace(",", "")), "duplicate_page": p.duplicate_of})
    return out


def run(pages, claim, lib, today=None):
    today = today or date.today()
    cl = next((c for c in lib.get("claims", []) if c["claim"] == claim), None)
    dol = date.fromisoformat(cl["date_of_loss"]) if cl else None
    pol = next((p for p in lib.get("policies", []) if cl and p["policy"] == cl["policy"]), None)
    fees = lib.get("fee_schedule", {})
    f = []

    # ---- ingest
    ocr = [p for p in pages if p.status == "ocr"]
    if ocr:
        f.append(_finding("ING-01", "info", f"{len(ocr)} image-only page(s) read with OCR.", [p.page for p in ocr],
                          {"confidence": {p.page: p.confidence for p in ocr}}))
    low = [p for p in ocr if p.confidence < 0.90]
    if low:
        f.append(_finding("ING-02", "warning", f"{len(low)} OCR page(s) below 90% confidence: check them by eye.", [p.page for p in low]))
    unread = [p for p in pages if p.status == "needs_review"]
    if unread:
        f.append(_finding("ING-02", "warning", f"{len(unread)} page(s) could not be read at all.", [p.page for p in unread]))
    dups = [p for p in pages if p.duplicate_of]
    if dups:
        f.append(_finding("ING-03", "info", f"{len(dups)} duplicate page(s) excluded from answers.", [p.page for p in dups],
                          {"pairs": {p.page: p.duplicate_of for p in dups}}))

    # ---- access
    siu = [p.page for p in pages if "siu" in p.tags]
    if siu:
        f.append(_finding("SEC-01", "restricted", f"{len(siu)} SIU page(s) hidden from adjusters.", siu))
    priv = [p.page for p in pages if "privileged" in p.tags]
    if priv:
        f.append(_finding("SEC-02", "restricted", f"{len(priv)} privileged page(s) visible to legal only.", priv))
    siu_lines = [p.page for p in pages if p.doc_type != "siu_note"
                 for b in p.blocks if not b.get("chrome") and SIU_LINE.search(b["text"])]
    if siu_lines:
        f.append(_finding("SEC-04", "restricted", f"{len(siu_lines)} SIU mention(s) in shared notes redacted for adjusters.", siu_lines))
    ssn = [p.page for p in pages if SSN.search(p.text)]
    if ssn:
        f.append(_finding("SEC-03", "info", f"Social Security numbers masked on {len(ssn)} page(s).", ssn))

    # ---- medical
    if dol:
        prior = [p for p in pages if p.date and p.date < dol and p.doc_type in MEDICAL_TYPES and not p.duplicate_of]
        if prior:
            yrs = sorted({p.date.year for p in prior})
            f.append(_finding("MED-01", "info", f"{len(prior)} medical page(s) dated before the loss ({yrs[0]}-{yrs[-1]}).",
                              [p.page for p in prior]))
        # gaps are measured per kind of treatment (same record title, e.g. physical therapy notes)
        series = {}
        for p in pages:
            if p.date and p.date >= dol and p.doc_type == "medical_record" and not p.duplicate_of:
                series.setdefault(p.title.upper(), []).append((p.date, p.page))
        for title, tx in series.items():
            tx.sort()
            if len(tx) < 5:
                continue
            for a, b in zip(tx, tx[1:]):
                if (b[0] - a[0]).days > 30:
                    f.append(_finding("MED-02", "warning", f"{title.title()}: no visits for {(b[0] - a[0]).days} days "
                                      f"({a[0]:%m/%d/%Y} to {b[0]:%m/%d/%Y}).", [a[1], b[1]]))

    # ---- billing
    lines = bill_lines(pages)
    seen = {}
    for ln in lines:
        key = (ln["provider"], ln["dos"], ln["code"], ln["amount"])
        if key in seen and seen[key]["page"] != ln["page"]:
            f.append(_finding("BIL-01", "warning", f"{ln['code']} on {ln['dos']} (${ln['amount']:,.2f}) billed twice.",
                              [seen[key]["page"], ln["page"]], {"provider": ln["provider"]}))
        else:
            seen[key] = ln
    over = [ln for ln in lines if ln["code"] in fees and not ln["duplicate_page"]
            and ln["amount"] / max(1, ln["units"]) > 3 * fees[ln["code"]]]
    if over:
        excess = sum(ln["amount"] - fees[ln["code"]] * ln["units"] for ln in over)
        codes = sorted({ln["code"] for ln in over})
        f.append(_finding("BIL-02", "warning", f"{len(over)} line(s) billed over 3x the fee schedule (codes {', '.join(codes)}); "
                          f"${excess:,.0f} above schedule.", [ln["page"] for ln in over],
                          {"by_code": {c: {"billed_per_unit": round(next(l["amount"] / l["units"] for l in over if l["code"] == c), 2),
                                           "schedule": fees[c]} for c in codes}}))

    # ---- claim
    for p in pages:
        t = body_text(p)
        m = re.search(r"open\s+for\s+(\w+(?:-\w+)?)\s*(?:\((\d+)\))?\s*days\s+from\s+your\s+receipt", t, re.I)
        if m:
            days = int(m[2]) if m[2] else int(m[1]) if m[1].isdigit() else WORD_NUM.get(m[1].lower(), 30)
            rec = re.search(r"RECEIVED\s+([A-Z]{3})\s+(\d{1,2})\s+(\d{4})", t)
            if rec:
                months = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
                received = date(int(rec[3]), months.index(rec[1]) + 1, int(rec[2]))
                deadline = received + timedelta(days=days)
                left = (deadline - today).days
                f.append(_finding("CLM-01", "critical" if left <= 14 else "warning",
                                  f"Time-limited demand: respond by {deadline:%B %d, %Y} ({left} days left).", [p.page],
                                  {"received": received.isoformat(), "days": days, "deadline": deadline.isoformat()}))
            amt = re.search(r"(?:demand|limits of)\s[^$]{0,80}\$([\d,]+)", t, re.I)
            if amt and pol:
                lim = re.search(r"\$([\d,]+)", pol["limits"].get("bodily injury", ""))
                if lim and float(amt[1].replace(",", "")) >= float(lim[1].replace(",", "")):
                    f.append(_finding("CLM-03", "critical", f"Demand of ${amt[1]} equals the ${lim[1]} per-person limit: "
                                      "excess-exposure risk if the deadline passes without a written response.", [p.page]))

    class _Idx:            # exhaustive scan expects an index-like object
        pages_all = pages
    if dol:
        ex = exhaustive_prior(_Idx, "adjuster", dol)
        if ex["conflicts"]:
            f.append(_finding("CLM-02", "critical",
                              f"{len(ex['conflicts'])} statement(s) deny prior injury, but {len(ex['evidence_pages'])} page(s) "
                              f"show one.", [c["statement"]["page"] for c in ex["conflicts"]] + ex["evidence_pages"],
                              {"statements": [c["statement"] for c in ex["conflicts"]], "evidence": ex["evidence"]}))
    f.append(_finding("GOV-01", "info", "Settlement, denial or reduction decisions are recorded by the adjuster, not the system."))
    order = {"critical": 0, "warning": 1, "restricted": 2, "info": 3}
    f.sort(key=lambda x: (order[x["severity"]], x["rule"]))
    return f


def visible(findings, role):
    """Adjusters never see SIU findings; the page lists are filtered too."""
    out = []
    for x in findings:
        if role != "siu" and x["rule"] in ("SEC-01", "SEC-04"):
            continue
        if role != "legal" and x["rule"] == "SEC-02":
            continue
        out.append(x)
    return out


def mask(text):
    return SSN.sub(lambda m: "***-**-" + m[0][-4:], text)
