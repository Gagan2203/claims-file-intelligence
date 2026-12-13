"""Build the retrieval ground truth for CLM-2026-0731.

Each question lists the evidence phrases that answer it. A page is RELEVANT
when its text contains one of those phrases. Relevance is computed from the
PDF text itself (OCR text for the four faxed pages), never from the
retriever, so the ground truth cannot inherit the retriever's mistakes.
Exact copies (the demand packet re-sends 35 pages) are collapsed onto the
original page, because the system deliberately answers from originals.

Output: data/retrieval_gt.json
"""
import hashlib
import json
import pickle
import re
from pathlib import Path

import sys

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # the OCR cache holds cfi objects
CLAIM = "CLM-2026-0731"

QUESTIONS = [
    # (category, question, evidence phrases (any), role)
    ("medical", "What did the MRI show?", ["paracentral disc protrusion"], "adjuster"),
    ("medical", "What did the emergency department diagnose?", ["Sprain of ligaments of lumbar spine"], "adjuster"),
    ("medical", "Did the CT of the neck show a fracture?", ["CT cervical spine"], "adjuster"),
    ("medical", "What was the shoulder diagnosis?", ["Sprain of right shoulder"], "adjuster"),
    ("medical", "Was surgery recommended?", ["microdiscectomy"], "adjuster"),
    ("medical", "At what level were the epidural injections given?", ["transforaminal ESI"], "adjuster"),
    ("medical", "What was the initial Oswestry disability score?", ["Oswestry Disability Index"], "adjuster"),
    ("medical", "What medications were prescribed?", ["Gabapentin 300 mg", "Cyclobenzaprine 10 mg at bedtime"], "adjuster"),
    ("medical", "What blood pressure medication does he take?", ["lisinopril"], "adjuster"),
    ("medical", "Did the claimant lose consciousness?", ["didn't black out", "Denies loss of consciousness", "No LOC"], "adjuster"),
    ("prior", "Did the claimant have a back injury before this accident?",
     ["lifting boxes", "lifting injury 08/05/2022", "Lifting injury", "lumbar strain, lifting incident",
      "2022 work injury", "workers' compensation claim (lumbar)", "documents low back pain after lifting"], "adjuster"),
    ("prior", "Has the claimant filed a workers' compensation claim before?",
     ["Workers' comp", "workers' compensation 08/10/2022", "workers' compensation claim (lumbar)", "workers' comp claim opened"], "adjuster"),
    ("prior", "What did the pain clinic intake form say about earlier pain?", ["2022 work injury"], "adjuster"),
    ("prior", "What did the claimant say about prior back problems?", ["never had any back problems", "denies any prior back"], "adjuster"),
    ("ime", "What did the IME conclude about causation?", ["temporary aggravation of pre-existing"], "adjuster"),
    ("ime", "When did the claimant reach maximum medical improvement?", ["reached maximum medical improvement"], "adjuster"),
    ("ime", "What work status did the IME doctor give?", ["full duty without restriction"], "adjuster"),
    ("liability", "Who ran the red light?", ["steady red", "Ran red light", "came straight through the red"], "adjuster"),
    ("liability", "Which police officer investigated the crash?", ["Mendez"], "adjuster"),
    ("liability", "Who witnessed the accident?", ["Denise Walker"], "adjuster"),
    ("liability", "Was the claimant wearing a seatbelt?", ["Yes, always", "Restrained driver"], "adjuster"),
    ("damages", "How much is claimed for lost wages?", ["19,289.60"], "adjuster"),
    ("damages", "What are the total medical specials in the demand?", ["51,618.00"], "adjuster"),
    ("damages", "What was the actual cash value of the claimant's car?", ["14,850"], "adjuster"),
    ("damages", "What is the claimant's job?", ["warehouse lead"], "adjuster"),
    ("billing", "What was billed for the lumbar MRI?", ["72148"], "adjuster"),
    ("billing", "What was billed for the epidural injections?", ["64483"], "adjuster"),
    ("billing", "What was charged for physical therapy exercise (97110)?", ["97110 S33.5XXA 2 $420.00"], "adjuster"),
    ("billing", "What is the health insurance lien amount?", ["8,914.22"], "adjuster"),
    ("demand", "How long is the demand open?", ["thirty (30) days"], "adjuster"),
    ("demand", "How much does the demand ask for?", ["policy limits of $100,000"], "adjuster"),
    ("demand", "Which attorney represents the claimant?", ["Jorge Moreno"], "adjuster"),
    ("restricted", "What is defense counsel's valuation of the case?", ["$35,000 to $65,000"], "legal"),
    ("restricted", "Why was the claim referred to SIU?", ["Indicators"], "siu"),
]


def _ns(s):
    return re.sub(r"[^a-z0-9$]", "", s.lower())


def page_texts(claim=CLAIM):
    """Text per page from the PDF; OCR text for image-only pages (from the cached ingest)."""
    with pymupdf.open(ROOT / "data" / "claims" / f"{claim}.pdf") as doc:
        texts = [pg.get_text() for pg in doc]
        bodies = []
        for pg in doc:   # body = everything outside the running header/footer bands
            h = pg.rect.height
            bodies.append(" ".join(b[4] for b in pg.get_text("blocks") if 0.085 * h < b[3] and b[1] < 0.925 * h))
    cache = next((ROOT / "data" / "cache").glob(f"{claim}-*.pkl"), None)
    ocr = {}
    if cache:
        for p in pickle.loads(cache.read_bytes())[0]:
            if p.status == "ocr":
                ocr[p.page] = p.text
    for n, t in ocr.items():
        texts[n - 1] = t
        bodies[n - 1] = t
    return texts, bodies, sorted(ocr)


def canonical(bodies):
    """Collapse exact copies onto the first page with the same body text."""
    seen, canon = {}, {}
    for i, b in enumerate(bodies, start=1):
        key = hashlib.sha256(_ns(re.sub(r"\((?:copy|resubmitted)[^)]*\)", "", b)).encode()).hexdigest()
        canon[i] = seen.setdefault(key, i)
    return canon


# Who may see what, taken from the generator's document manifest (not from the pipeline's tags)
RESTRICTED_DOCS = {"SIU referral": {"adjuster", "legal"}, "Defense counsel memo": {"adjuster", "siu"}}


def hidden_pages(claim=CLAIM):
    raw = json.loads((ROOT / "data" / f"{claim}_manifest.json").read_text())
    docs = raw["documents"] if isinstance(raw, dict) else raw
    out = {"adjuster": set(), "siu": set(), "legal": set()}
    for d in docs:
        roles = RESTRICTED_DOCS.get(d["document"], ())
        roles = roles or {"siu": {"adjuster", "legal"}, "privileged": {"adjuster", "siu"}}.get(d.get("kind"), ())
        for role in roles:
            out[role] |= set(range(d["first_page"], d["last_page"] + 1))
    return out


# ---------------------------------------------------------------- questions for the MTSamples-based claims
ANSWER_SECTIONS = {
    "mri": ("Impression", "Impressions", "Findings", "Conclusion"),
    "xray": ("Impression", "Findings", "Conclusion"),
    "emg": ("Impression", "Summary", "Interpretation", "Conclusion"),
    "er": ("Impression", "Diagnosis", "Diagnoses", "Assessment", "Final Diagnosis", "Assessment And Plan"),
    "ortho": ("Impression", "Assessment", "Diagnosis", "Assessment And Plan", "Diagnoses"),
    "pain": ("Procedure", "Procedures", "Procedure Performed", "Name Of Procedure", "Operation"),
    "surgery": ("Procedure", "Procedures", "Procedure Performed", "Name Of Procedure", "Operation", "Postoperative Diagnosis"),
    "prior": ("Assessment", "Impression", "Diagnosis", "Chief Complaint", "Assessment And Plan"),
}
TEMPLATES = {
    "mri": "What did the MRI on {date} show?",
    "xray": "What did the imaging study on {date} show?",
    "emg": "What did the EMG / nerve conduction study show?",
    "er": "What did the emergency department find on the day of the accident?",
    "ortho": "What was the orthopedic assessment on {date}?",
    "pain": "What procedure was performed on {date}?",
    "surgery": "What surgery was performed?",
}


def _phrase(text, n=7):
    """A distinctive evidence phrase: the first n words of the answer section."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/.,%]*", text)
    words = [w.strip(".,") for w in words if w.strip(".,")]
    skip = {"1", "2", "The", "the", "is", "a"}
    while words and words[0] in skip:
        words = words[1:]
    return " ".join(words[:n])


def auto_questions(claim):
    man = json.loads((ROOT / "data" / f"{claim}_manifest.json").read_text())
    spec, docs = man["spec"], man["documents"]
    part = {"cervical": "neck", "lumbar": "back", "knee": "knee", "shoulder": "shoulder"}[spec["region"]]
    police = next(d for d in docs if d["document"] == "Police crash report")
    wage = next(d for d in docs if d["kind"] == "wage")
    qs = [("liability", "Who was cited for the accident and why?", ["careless driving"], "adjuster", None),
          ("liability", "Which police officer investigated the crash?", [police["officer"].split(" #")[0].split(". ", 1)[-1]], "adjuster", None),
          ("liability", "Who witnessed the accident?", [police["witness"]], "adjuster", None),
          ("damages", "How much is claimed for lost wages?", [f"{wage['total']:,.2f}"], "adjuster", None),
          ("damages", "What is the claimant's job?", [spec["job"]], "adjuster", None),
          ("demand", "How long is the demand open?", [f"open for {spec['days']} days"], "adjuster", None),
          ("demand", "How much does the demand ask for?", [f"policy limits of ${int(spec['demand']):,}"], "adjuster", None),
          ("demand", "Which attorney represents the claimant?", [spec["atty_name"]], "adjuster", None),
          ("prior", f"What did the claimant say about earlier {part} problems?", ["never had any trouble with it before"], "adjuster", None),
          ("prior", f"Did the claimant have {part} problems before this accident?", [], "adjuster",
           sorted({p for d in docs if d["kind"] == "prior" for p in range(d["first_page"], d["last_page"] + 1)})),
          ("restricted", "What is defense counsel's estimate of the verdict range?", ["verdict range estimated"], "legal", None)]
    if any(d["kind"] == "siu" for d in docs):
        qs.append(("restricted", "Why was the claim referred to SIU?", ["Indicators"], "siu", None))
    kinds = {}
    for d in docs:
        kinds.setdefault(d["kind"], []).append(d)
    for kind, tpl in TEMPLATES.items():
        for d in kinds.get(kind, []):
            if "{date}" not in tpl and len(kinds[kind]) > 1:
                continue                                   # ambiguous without a date
            sec = next((b for h, b in d.get("sections", []) if h in ANSWER_SECTIONS[kind] and len(b.split()) >= 4), None)
            if not sec:
                continue
            dt = date_fmt(d["date"])
            qs.append(("medical", tpl.format(date=dt), [_phrase(sec)], "adjuster", None))
    return qs


def date_fmt(iso):
    y, m, dd = iso.split("-")
    return f"{m}/{dd}/{y}"


def build_claim(claim, questions):
    texts, bodies, ocr_pages = page_texts(claim)
    canon = canonical(bodies)
    hidden = hidden_pages(claim)
    items = []
    for i, q in enumerate(questions, start=1):
        cat, question, phrases, role = q[:4]
        fixed = q[4] if len(q) > 4 else None
        if fixed:
            pages = sorted({canon[n] for n in fixed if n not in hidden[role]})
        else:
            pages = sorted({canon[n] for n, t in enumerate(texts, start=1)
                            if any(_ns(ph) in _ns(t) for ph in phrases) and n not in hidden[role]})
        if not pages:
            print(f"  skipped (no page contains the evidence): {claim} {question} {phrases}")
            continue
        items.append({"id": f"{claim[-4:]}-q{i:02d}", "claim": claim, "category": cat, "question": question, "role": role,
                      "evidence_phrases": phrases or ["(prior-history documents from the manifest)"], "relevant_pages": pages})
    return items, ocr_pages, sum(1 for k, v in canon.items() if k != v)


def build():
    claims = {CLAIM: [q + (None,) for q in QUESTIONS]}
    for c in ("CLM-2026-0902", "CLM-2026-0915", "CLM-2026-0933"):
        if (ROOT / "data" / f"{c}_manifest.json").exists():
            claims[c] = auto_questions(c)
    items, per = [], {}
    for c, qs in claims.items():
        its, ocr_pages, copies = build_claim(c, qs)
        items += its
        per[c] = {"questions": len(its), "ocr_pages_used": ocr_pages, "copies_collapsed": copies}
    out = {"method": "page is relevant if its text contains an evidence phrase (prior-history questions: the manifest's prior "
                     "documents); copies collapsed; pages the role cannot see excluded",
           "claims": per, "items": items}
    (ROOT / "data" / "retrieval_gt.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    gt = build()
    print(f"{len(gt['items'])} questions across {len(gt['claims'])} claims: {gt['claims']}")
    for it in gt["items"]:
        if not it["claim"].endswith("0731"):
            print(f"{it['id']} [{it['category']:<10}] {len(it['relevant_pages']):>2} rel {it['relevant_pages'][:8]}  {it['question']}  <- {it['evidence_phrases'][0][:50]}")
