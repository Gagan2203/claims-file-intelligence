"""Build claim files whose clinical records are REAL medical transcriptions.

Source: MTSamples (4,999 de-identified medical transcription samples, CC0,
via the Kaggle "Medical Transcriptions" dataset; local copy in
data/external/mtsamples/mtsamples.csv). Each claim gets real ER, radiology,
orthopedic, neurology, pain-management, rehab, surgery and discharge reports
matched to the claimant's sex and injured body region; ages are rewritten
to the claimant's age and every report gets a provider letterhead and date
of service on the claim's timeline. The insurance paperwork around them
(FNOL, police report, statement, bills, demand, letters) is generated.

Output per claim: data/claims/<claim>.pdf and data/<claim>_manifest.json
(document list with page ranges, source sample and answer sections, used
to build the retrieval ground truth).
"""
import io
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
SRC = OUT / "external" / "mtsamples" / "mtsamples.csv"

SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=SS["Heading1"], fontSize=15, leading=19, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=3)
BODY = ParagraphStyle("b", parent=SS["BodyText"], fontSize=10.5, leading=14.5)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=9, leading=12, textColor=colors.HexColor("#333333"))

CLAIMS = [
    {"claim": "CLM-2026-0902", "claimant": "Angela Ruiz", "sex": "F", "age": 38, "dob": "02/14/1988", "insured": "Mark Delaney",
     "policy": "PA-AUTO-311852", "state": "PA", "dol": date(2026, 4, 9), "region": "cervical", "secondary": "shoulder",
     "location": "Route 22 and Colonial Rd, Harrisburg, PA", "mechanism": "rear-ended while stopped in traffic",
     "attorney": "Carver & Lutz, P.C.", "atty_name": "Dana Lutz, Esq.", "limit": 50000, "demand": 50000, "days": 30,
     "received": date(2026, 11, 30), "job": "dental hygienist", "weekly": 1240.00, "weeks": 9, "surgery": False,
     "siu": False, "prior_year": 2023},
    {"claim": "CLM-2026-0915", "claimant": "Robert Haines", "sex": "M", "age": 52, "dob": "07/03/1974", "insured": "Susan Patel",
     "policy": "PA-AUTO-402219", "state": "PA", "dol": date(2026, 2, 21), "region": "lumbar", "secondary": None,
     "location": "I-83 northbound near Exit 41, York, PA", "mechanism": "struck broadside when the insured failed to yield",
     "attorney": "Moreno Law Group", "atty_name": "Jorge Moreno, Esq.", "limit": 250000, "demand": 250000, "days": 45,
     "received": date(2026, 11, 16), "job": "electrician", "weekly": 1610.00, "weeks": 22, "surgery": True,
     "siu": True, "prior_year": 2021},
    {"claim": "CLM-2026-0933", "claimant": "Patricia Owens", "sex": "F", "age": 64, "dob": "11/22/1961", "insured": "Kevin Tran",
     "policy": "PA-AUTO-118755", "state": "PA", "dol": date(2026, 6, 3), "region": "knee", "secondary": None,
     "location": "Market St crosswalk at 3rd St, Lemoyne, PA", "mechanism": "struck as a pedestrian in a crosswalk",
     "attorney": "Halpern Injury Law", "atty_name": "Ruth Halpern, Esq.", "limit": 100000, "demand": 100000, "days": 30,
     "received": date(2026, 12, 2), "job": "school librarian", "weekly": 1050.00, "weeks": 14, "surgery": True,
     "siu": False, "prior_year": 2022},
]

REGION_RX = {"lumbar": r"lumbar|low(?:er)? back|L-?spine|L\d-(?:L|S)?\d|sciatica|HNP|lumbosacral|radiculopathy",
             "cervical": r"cervical|neck|C-?spine|whiplash|C\d-C?\d",
             "knee": r"\bknee|tibia|patell|menisc|\bACL\b",
             "shoulder": r"shoulder|rotator|AC joint|acromio"}
# serious unrelated conditions: excluded wherever they appear in the text
TEXT_EXCLUDE_RX = (r"cancer|carcinoma|tumor|glioma|lymphoma|pregnan|infant|pediatric|neonat|metasta|HIV|dialysis|"
                   r"\b(?:girl|boy|toddler|child|son|daughter)\b|brought in by (?:his|her) (?:mother|father|parents)|months? old")
# reports whose TOPIC (title/description) has nothing to do with a traffic injury
EXCLUDE_RX = (r"cancer|carcinoma|tumor|glioma|lymphoma|pregnan|infant|child|pediatric|neonat|metasta|HIV|dialysis|myocardial|"
              r"kidney|renal|cardi|pulmonary|embol|bacteremia|ecstasy|ingestion|stroke|thalamic|dementia|depression|migraine|"
              r"\bAVM\b|COPD|pneumonia|atrial|sleep|lymphedema|CHF|hematoma|seizure|foot|ankle|hip|wrist|hand|brain|sinus|template|"
              r"spider|sepsis|cauda equina|TIA")

# kind, mtsamples filter, provider letterhead, how many
PLAN = [
    ("er", lambda d: d.spec.eq("Emergency Room Reports") | d.name.str.contains("ER Visit|Emergency|MVA|Motor Vehicle", case=False), "Pinnacle Health Emergency Department", 1),
    ("consult", lambda d: d.spec.isin(["Consult - History and Phy.", "General Medicine"]) & ~d.name.str.contains("Surg|Op", case=False), "West Shore Internal Medicine", 1),
    ("xray", lambda d: d.name.str.contains(r"X-?ray|Radiograph|\bCT\b", case=False, regex=True) & ~d.name.str.contains("MRI|EMG"), "Capital Region Imaging", 2),
    ("mri", lambda d: d.name.str.contains("MRI", case=False), "Capital Region Imaging", 2),
    ("ortho", lambda d: d.spec.isin(["Orthopedic", "Consult - History and Phy."]) & ~d.name.str.contains("MRI|Operative|Arthroscop|Fusion|Repair|Replacement|Fixation|Discogram|Post|Discharge|ORIF|Arthroplasty|Injection|EMG|X-?ray|CT", case=False), "Susquehanna Orthopedic Associates", 5),
    ("neuro", lambda d: d.spec.eq("Neurology") & ~d.name.str.contains("MRI|CT|Discogram|EMG|Nerve", case=False), "Keystone Neurology Consultants", 3),
    ("emg", lambda d: d.name.str.contains("EMG|Nerve Conduction|NCV", case=False), "Keystone Neurodiagnostic Lab", 1),
    ("pain", lambda d: d.spec.eq("Pain Management") | d.name.str.contains("Epidural|Facet|Discogram|Nerve Block", case=False), "Harbor Pain & Spine", 3),
    ("rehab", lambda d: d.spec.str.contains("Rehab|Physical Medicine|Chiropractic", case=False) & ~d.name.str.contains("EMG|Nerve|NCV", case=False), "Riverfront Rehabilitation", 3),
    ("soap", lambda d: d.spec.isin(["SOAP / Chart / Progress Notes", "Office Notes", "Orthopedic", "General Medicine", "Pain Management"])
     & ~d.name.str.contains("Post|Screw|Fusion|Operative|Discharge|MRI|EMG|Injection|Arthroplasty|ORIF", case=False), "Susquehanna Orthopedic Associates", 6),
    ("surgery", lambda d: (d.spec.isin(["Orthopedic", "Neurosurgery", "Surgery"])) & d.name.str.contains(
        "Discectomy|Diskectomy|Laminectomy|Fusion|Arthroscop|ORIF|Fixation|Replacement|Arthroplasty", case=False), "Mid-State Surgical Center", 1),
    ("postop", lambda d: d.name.str.contains("Post-op|Postop|Postoperative|Post Op|Followup", case=False), "Susquehanna Orthopedic Associates", 2),
    ("discharge", lambda d: d.spec.eq("Discharge Summary"), "Mid-State Medical Center", 1),
    ("ime", lambda d: d.name.str.contains("IME|Independent Medical", case=False), "Independent Medical Evaluations, LLC", 1),
]
TITLES = {"consult": "HISTORY AND PHYSICAL CONSULTATION", "postop": "POSTOPERATIVE FOLLOW-UP", "pt": "PHYSICAL THERAPY DAILY NOTE",
          "er": "EMERGENCY DEPARTMENT REPORT", "xray": "RADIOLOGY REPORT", "mri": "MRI REPORT", "ortho": "ORTHOPEDIC CONSULTATION",
          "neuro": "NEUROLOGY CONSULTATION", "emg": "ELECTRODIAGNOSTIC STUDY REPORT", "pain": "PAIN MANAGEMENT PROCEDURE NOTE",
          "rehab": "REHABILITATION EVALUATION", "soap": "PROGRESS NOTE", "surgery": "OPERATIVE REPORT",
          "discharge": "DISCHARGE SUMMARY", "ime": "INDEPENDENT MEDICAL EXAMINATION REPORT", "prior": "OFFICE VISIT"}


# ---------------------------------------------------------------- MTSamples
def load_samples():
    d = pd.read_csv(SRC).fillna("")
    d["spec"] = d.medical_specialty.str.strip()
    d["name"] = d.sample_name.str.strip()
    d["text"] = (d.transcription.str.replace(r":,", ":", regex=True)
                 .str.replace(r",\s*([A-Z][A-Z /&]{3,}:)", r"\n\1", regex=True)
                 .str.replace(r"\.,\s*", ". ", regex=True)            # source formatting: "sentence.,Next sentence"
                 .str.replace(r"\s+,", ",", regex=True))
    he = d.text.str.count(r"\b(?:he|his|him|Mr\.)\b")
    she = d.text.str.count(r"\b(?:she|her|Mrs\.|Ms\.)\b")
    d["sex"] = np.where(he > she, "M", np.where(she > he, "F", "?"))
    d["words"] = d.text.str.split().str.len()
    d = d.drop_duplicates("text")                       # the dataset lists some reports under several specialties
    return d[~d.text.str.contains(TEXT_EXCLUDE_RX, case=False) & d.words.between(120, 1600)]


def pick(d, kind, cond, region, sex, n, used, rng):
    """Reports of this kind whose title or description is about the injured region (not a passing 'neck: supple')."""
    rx = REGION_RX[region]
    about = d.description.str.contains(rx, case=False) | d.name.str.contains(rx, case=False)
    clean = ~(d.name.str.contains(EXCLUDE_RX, case=False) | d.description.str.contains(EXCLUDE_RX, case=False))
    if kind in ("er", "consult", "ortho"):
        about |= d.description.str.contains(r"motor vehicle|MVA|MVC|car accident|rear-ended|struck by", case=False)
    others = [r for r in REGION_RX if r != region]
    other_rx = "|".join(REGION_RX[r] for r in others)
    wrong_region = d.name.str.contains(other_rx, case=False) & ~d.name.str.contains(rx, case=False)
    pool = d[cond(d) & about & clean & ~wrong_region & ~d["Unnamed: 0"].isin(used)]
    rows = pool.sample(min(n, len(pool)), random_state=int(rng.integers(1e9))) if len(pool) else pool
    used.update(rows["Unnamed: 0"])
    return rows.to_dict("records")


TO_F = [(r"\bhe\b", "she"), (r"\bHe\b", "She"), (r"\bhis\b", "her"), (r"\bHis\b", "Her"), (r"\bhim\b", "her"),
        (r"\bhimself\b", "herself"), (r"\bMr\.", "Ms."), (r"\bmale\b", "female"), (r"\bman\b", "woman"), (r"\bgentleman\b", "woman")]
TO_M = [(r"\bshe\b", "he"), (r"\bShe\b", "He"), (r"\bher\b", "his"), (r"\bHer\b", "His"), (r"\bherself\b", "himself"),
        (r"\bMrs?\.", "Mr."), (r"\bMs\.", "Mr."), (r"\bfemale\b", "male"), (r"\bwoman\b", "man"), (r"\blady\b", "man")]


def adapt(text, c, sample_sex="?", dos=None):
    """Fit a real report to this claimant: age, sex (pronouns) and dates (the source reports carry their own)."""
    t = text
    if dos:
        t = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2})\b", dos.strftime("%m/%d/%Y"), t)
    if sample_sex != "?" and sample_sex != c["sex"]:
        for a, b in (TO_F if c["sex"] == "F" else TO_M):
            t = re.sub(a, b, t)
    t = re.sub(r"\b\d{1,2}[- ]year[- ]old\b", f"{c['age']}-year-old", t)
    t = re.sub(r"\b\d{1,2} years? old\b", f"{c['age']} years old", t)
    t = re.sub(r"\bage (of )?\d{1,2}\b", lambda m: f"age {m[1] or ''}{c['age']}", t)
    t = re.sub(r"\b\d{1,2}-year-old\b", f"{c['age']}-year-old", t)
    return t


SECTION = re.compile(r"^([A-Z][A-Z0-9 ,/&()'\-]{2,60}):\s*(.*)$")


def sections(text):
    """Split a transcription into (heading, body) pairs on ALL-CAPS headings."""
    out, head, buf = [], "", []
    for ln in re.split(r"\n+", text):
        ln = ln.strip().strip(",").strip()
        if not ln:
            continue
        m = SECTION.match(ln)
        if m and len(m[1].split()) <= 7:
            if buf or head:
                out.append((head, " ".join(buf)))
            rest = m[2].lstrip(", ").strip()
            head, buf = m[1].title(), [rest] if rest else []
        else:
            buf.append(ln.lstrip(", "))
    if buf or head:
        out.append((head, " ".join(buf)))
    return [(h, b.strip()) for h, b in out if b.strip()]


# ---------------------------------------------------------------- PDF helpers
def P(t, st=BODY):
    return Paragraph(t, st)


def grid(rows, widths=None, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 9.5), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e6e6"))]
    t.setStyle(TableStyle(st))
    return t


def form(pairs, cols=2):
    rows, row = [], []
    for k, v in pairs:
        row += [P(f"<b>{k}</b>", SMALL), P(escape(str(v)))]
        if len(row) == cols * 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row + [""] * (cols * 2 - len(row)))
    w = 7.0 * inch / cols
    return grid(rows, [w * 0.36, w * 0.64] * cols, header=False)


def build(story, header, claim, footer="Confidential claim record"):
    class NumberedCanvas(rl_canvas.Canvas):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            n = len(self._saved)
            for i, state in enumerate(self._saved, 1):
                self.__dict__.update(state)
                self.setFont("Helvetica", 8)
                self.setFillColor(colors.HexColor("#444444"))
                self.drawString(0.75 * inch, 10.5 * inch, header)
                self.drawRightString(7.75 * inch, 10.5 * inch, claim)
                self.drawString(0.75 * inch, 0.5 * inch, footer)
                self.drawRightString(7.75 * inch, 0.5 * inch, f"Page {i} of {n}")
                super().showPage()
            super().save()
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=letter, topMargin=0.95 * inch, bottomMargin=0.85 * inch,
                      leftMargin=0.75 * inch, rightMargin=0.75 * inch).build(story, canvasmaker=NumberedCanvas)
    return pymupdf.open("pdf", buf.getvalue())


def fax(doc, sender, when, seed):
    """Faxed copy: image only, slight skew and noise, but legible (200 dpi)."""
    out = pymupdf.open()
    rng = np.random.default_rng(seed)
    for i, pg in enumerate(doc):
        pix = pg.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.w, pix.h), pix.samples).convert("L")
        ImageDraw.Draw(img).text((50, 16), f"FROM: {sender}   {when}   FAX 717-555-0130   P.{i + 1:02d}", fill=50)
        arr = np.asarray(img, dtype=np.int16) + rng.normal(0, 6, (pix.h, pix.w)).astype(np.int16)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).rotate(float(rng.uniform(-0.6, 0.6)), fillcolor=240)
        img = img.filter(ImageFilter.GaussianBlur(0.3))
        b = io.BytesIO()
        img.save(b, "JPEG", quality=70)
        p = out.new_page(width=612, height=792)
        p.insert_image(p.rect, stream=b.getvalue())
    return out


def d(dt, fmt="us"):
    return {"us": dt.strftime("%m/%d/%Y"), "long": dt.strftime("%B %-d, %Y")}[fmt]


# ---------------------------------------------------------------- documents
def clinical(c, kind, s, dos, provider, copy_note=""):
    """A real MTSamples report on a provider letterhead with this claim's patient block."""
    secs = sections(adapt(s["text"], c, s.get("sex", "?"), dos))
    story = [P(TITLES.get(kind, kind.upper()), H1), P(escape(f"{provider}{copy_note}"), SMALL),
             form([("Patient", c["claimant"]), ("DOB", c["dob"]), ("Date of service", d(dos)),
                   ("Account", f"{c['claim'][-4:]}-{abs(hash(s['name'])) % 99999:05d}")]), Spacer(1, 6)]
    for h, b in secs:
        if h:
            story.append(P(escape(h), H2))
        for para in re.split(r"(?<=\.)\s+(?=\d+\.\s)", b):
            story.append(P(escape(para)))
    story += [Spacer(1, 10), P(f"Electronically signed. Source: MTSamples “{escape(s['name'])}” ({escape(s['spec'])}).", SMALL)]
    return build(story, provider, c["claim"]), secs


def fnol(c):
    s = [P("FIRST NOTICE OF LOSS - AUTO", H1), P("Northgate Mutual Insurance Company - Claims Intake", SMALL), Spacer(1, 6),
         form([("Claim number", c["claim"]), ("Policy number", c["policy"]), ("Named insured", c["insured"]),
               ("Date of loss", d(c["dol"])), ("Location", c["location"]), ("Reported", d(c["dol"] + timedelta(days=1)))]),
         P("Loss description", H2),
         P(f"Insured reports the claimant was {c['mechanism']}. Claimant {c['claimant']} complained of pain at the scene "
           f"and was transported by ambulance. Police responded and a report was taken."),
         P("Coverages", H2),
         grid([["Coverage", "Limit"], ["Bodily injury liability", f"${c['limit']:,} per person"],
               ["Property damage liability", "$50,000"], ["First party medical benefits", "$5,000"]], [3.5 * inch, 3.5 * inch])]
    return build(s, "Northgate Mutual - First Notice of Loss", c["claim"])


def police(c, rng):
    officer = rng.choice(["Ofc. L. Brandt #2231", "Ofc. M. Okoye #1180", "Cpl. D. Fairfax #3307"])
    witness = rng.choice(["Theresa Gunn", "Marcus Bell", "Ivy Chen", "Omar Haddad"])
    s = [P("POLICE CRASH REPORTING FORM", H1), P("Pennsylvania State Police / Municipal Traffic Unit", SMALL),
         form([("Incident no.", f"PSP-26-{rng.integers(100000, 999999)}"), ("Crash date", d(c["dol"])), ("Location", c["location"]),
               ("Investigating officer", officer), ("Weather", rng.choice(["Clear", "Rain", "Overcast"])), ("Lighting", "Daylight")]),
         P("Narrative", H2),
         P(f"Unit 1 (operator {c['insured']}) was at fault. The claimant, {c['claimant']}, was {c['mechanism']}. "
           f"Unit 1 operator was cited for careless driving (75 Pa.C.S. 3714). Claimant complained of "
           f"{c['region']} pain and was transported by EMS."),
         P("Witness", H2), P(f"{witness} stated the claimant had done nothing wrong and was not moving at the time of impact."),
         P("Citations", H2), grid([["Unit", "Statute", "Description"], ["1", "75 Pa.C.S. 3714", "Careless driving"]],
                                  [1 * inch, 2.4 * inch, 3.6 * inch])]
    return build(s, "Police Crash Report", c["claim"]), officer, witness


def statement(c):
    qa = [("Tell me what happened.", f"I was {c['mechanism']}. It came out of nowhere."),
          ("Were you hurt?", f"Yes, my {'neck' if c['region'] == 'cervical' else 'back' if c['region'] == 'lumbar' else 'knee'} right away."),
          (f"Have you ever had problems with your {'neck' if c['region'] == 'cervical' else 'back' if c['region'] == 'lumbar' else 'knee'} before?",
           "No. Never. I never had any trouble with it before this accident."),
          ("Any prior accidents or claims?", "No."),
          ("What do you do for work?", f"I work as a {c['job']}."),
          ("Are you treating?", "Yes, with an orthopedic doctor and therapy.")]
    s = [P("RECORDED STATEMENT - TRANSCRIPT", H1),
         form([("Claim", c["claim"]), ("Statement of", f"{c['claimant']} (claimant)"), ("Date", d(c["dol"] + timedelta(days=4)))])]
    for i, (q, a) in enumerate(qa, 1):
        s += [P(f"<b>Q{i} (Adjuster):</b> {escape(q)}"), P(f"<b>A{i} ({c['claimant'].split()[-1]}):</b> {escape(a)}"), Spacer(1, 4)]
    return build(s, "Northgate Mutual - Recorded Statement", c["claim"])


def bills(c, visits):
    rows = [["Date of service", "Provider", "CPT", "Charge"]]
    total = 0
    for dos, kind, prov in visits:
        cpt, amt = {"er": ("99284", 2980.0), "xray": ("72040", 410.0), "mri": ("72148" if c["region"] == "lumbar" else "72141" if c["region"] == "cervical" else "73721", 2450.0),
                    "ortho": ("99214", 380.0), "neuro": ("99244", 520.0), "emg": ("95886", 1450.0), "pain": ("64483", 4200.0),
                    "rehab": ("97110", 420.0), "soap": ("99213", 240.0), "surgery": ("63030" if c["region"] == "lumbar" else "27447", 38500.0),
                    "discharge": ("99238", 310.0), "ime": ("", 0), "consult": ("99245", 640.0), "postop": ("99024", 0.0)}.get(kind, ("99213", 200.0))
        if not cpt:
            continue
        rows.append([d(dos), prov, cpt, f"${amt:,.2f}"])
        total += amt
    s = [P("ITEMIZED MEDICAL BILLING SUMMARY (CMS-1500 LINES)", H1), P("Compiled from provider claim forms", SMALL), Spacer(1, 6),
         grid(rows, [1.3 * inch, 3.2 * inch, 1 * inch, 1.5 * inch]), Spacer(1, 6), P(f"<b>Total charges: ${total:,.2f}</b>")]
    return build(s, "Medical Billing Summary", c["claim"]), total


def demand(c, total, wages):
    s = [P(escape(c["attorney"]), H1), P(d(c["received"] - timedelta(days=4), "long")),
         P(f"Re: {escape(c['claimant'])} v. {escape(c['insured'])} - Claim {c['claim']}"), P("<b>TIME-LIMITED POLICY LIMITS DEMAND</b>"),
         P(f"Liability is clear: your insured was cited. Our client was {escape(c['mechanism'])} and has had extensive treatment for "
           f"{c['region']} injuries. {escape(c['claimant'])} had no prior history of {c['region']} problems before this collision."),
         grid([["Item", "Amount"], ["Medical specials", f"${total:,.2f}"], ["Lost wages", f"${wages:,.2f}"]], [4 * inch, 3 * inch]),
         P(f"We demand the bodily injury policy limits of ${c['demand']:,}. <b>This offer will remain open for {c['days']} days "
           f"from your receipt of this letter.</b> Failure to accept will expose your insured to a verdict in excess of limits."),
         P(f"Very truly yours,<br/>{escape(c['atty_name'])}"), Spacer(1, 8),
         P(f"RECEIVED {c['received'].strftime('%b').upper()} {c['received'].day} {c['received'].year} - NORTHGATE MUTUAL MAIL CENTER", SMALL)]
    return build(s, f"{c['attorney']} - Demand", c["claim"])


def wage(c):
    total = c["weekly"] * c["weeks"]
    s = [P("EMPLOYER WAGE AND SALARY VERIFICATION", H1),
         form([("Employee", c["claimant"]), ("Position", c["job"]), ("Average weekly wage", f"${c['weekly']:,.2f}"),
               ("Weeks missed", c["weeks"]), ("SSN", f"{random.randint(100, 899)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}")]),
         P(f"Lost wages claimed: {c['weeks']} weeks x ${c['weekly']:,.2f} = ${total:,.2f}.")]
    return build(s, "Employer Verification", c["claim"]), total


def diary(c, entries):
    s = [P("CLAIM DIARY / ADJUSTER NOTES", H1), grid([["Date", "Note"]] + [[d(a), P(escape(b))] for a, b in entries], [1.1 * inch, 5.9 * inch])]
    return build(s, "Northgate Mutual - Claim Diary", c["claim"])


def siu(c):
    s = [P("SIU REFERRAL - RESTRICTED", H1), P("Special Investigations Unit - do not disclose", SMALL),
         P(f"Claim {c['claim']}. Indicators: claimant denied prior {c['region']} problems; prior office notes from {c['prior_year']} "
           f"document {c['region']} complaints. Counsel {escape(c['attorney'])} appears on closed claims under ring review.")]
    return build(s, "Northgate Mutual - SIU", c["claim"])


def privileged(c):
    s = [P("PRIVILEGED AND CONFIDENTIAL - ATTORNEY-CLIENT COMMUNICATION", H1),
         P(f"Defense counsel evaluation of {c['claim']}: verdict range estimated at ${int(c['limit'] * 0.35):,} to ${int(c['limit'] * 0.8):,}; "
           "recommend a written response before the demand deadline.")]
    return build(s, "Defense Counsel", c["claim"])


def letters(c):
    s = []
    for dt, to, body in [(c["dol"] + timedelta(days=2), c["insured"], "We acknowledge your claim and have assigned an adjuster."),
                         (c["dol"] + timedelta(days=30), c["attorney"], "We acknowledge your representation. Enclosed is the declarations page."),
                         (c["dol"] + timedelta(days=60), "Medical providers", "Please send complete records and itemized bills."),
                         (c["received"] + timedelta(days=1), c["attorney"], "We acknowledge receipt of your time-limited demand.")]:
        s += [P("Northgate Mutual Insurance Company", H1), P(d(dt, "long")), P(f"To: {escape(to)}"),
              P(f"<b>Re: Claim {c['claim']}</b>"), P(escape(body)), P("Sincerely,<br/>Casualty Unit 3"), PageBreak()]
    return build(s, "Northgate Mutual - Correspondence", c["claim"])


PT_LINES = ["Patient reports {part} pain {p}/10 on arrival.", "Therapeutic exercise: {ex} for 25 minutes.",
            "Manual therapy to the {part} region, 12 minutes; soft tissue mobilization.",
            "Range of motion improved by {r} degrees since last visit.", "Patient tolerated treatment well with no adverse response.",
            "Home exercise program reviewed and progressed.", "Reports {act} remains difficult.",
            "Missed previous appointment; reports schedule conflict.", "Pain increased after {act} over the weekend."]
EX = {"cervical": "chin tucks, scapular retraction, isometric neck strengthening", "lumbar": "core stabilization, McKenzie extension, bridging",
      "knee": "quad sets, straight leg raise, mini squats, stationary bike", "shoulder": "pendulums, wand exercises, rotator cuff bands"}
ACT = {"cervical": "driving and looking over the shoulder", "lumbar": "sitting at work and lifting", "knee": "stairs and kneeling",
       "shoulder": "reaching overhead"}


def pt_days(start, rng):
    days, dd = [], start
    for _ in range(int(rng.integers(18, 26))):
        dd += timedelta(days=int(rng.choice([2, 3, 4, 5])))
        days.append(dd)
    return days


def pt_note(c, n, dos, rng):
    part = {"cervical": "neck", "lumbar": "low back", "knee": "knee", "shoulder": "shoulder"}[c["region"]]
    lines = [x.format(part=part, p=int(rng.integers(3, 8)), ex=EX[c["region"]], r=int(rng.integers(2, 9)), act=ACT[c["region"]])
             for x in rng.choice(PT_LINES, 5, replace=False)]
    s = [P("PHYSICAL THERAPY DAILY NOTE", H1), P("Riverfront Rehabilitation", SMALL),
         form([("Patient", c["claimant"]), ("Date of service", d(dos)), ("Visit", f"{n}"), ("Therapist", "J. Alvarez, PT, DPT")]),
         P("Subjective / Objective", H2)] + [P(escape(x)) for x in lines] + [
         P("Plan", H2), P("Continue plan of care 2-3x per week. CPT 97110 x2, 97140 x1.")]
    return build(s, "Riverfront Rehabilitation", c["claim"])


# ---------------------------------------------------------------- assemble one claim
def make_claim(c, samples, rng):
    used = set()
    docs, manifest = [], []

    def add(name, doc, kind="paper", meta=None):
        start = sum(len(x) for x in docs) + 1
        docs.append(doc)
        manifest.append({"document": name, "kind": kind, "first_page": start, "last_page": start + len(doc) - 1, **(meta or {})})

    add("First notice of loss", fnol(c))
    pol, officer, witness = police(c, rng)
    add("Police crash report", pol, meta={"officer": officer, "witness": witness})
    add("Recorded statement", statement(c))

    prior_cond = lambda d: (d.spec.str.startswith("SOAP") | d.spec.isin(["General Medicine", "Office Notes", "Orthopedic", "Chiropractic"])
                            | d.spec.str.startswith("Consult")) & ~d.name.str.contains("Operative|Surgery|Discharge", case=False)
    prior_picks = pick(samples, "prior", prior_cond, c["region"], c["sex"], 2, used, rng)   # reserved first: the pool is small
    timeline, visits, day = [], [], c["dol"]
    for kind, cond, prov, n in PLAN:
        if kind in ("surgery", "postop") and not c["surgery"]:
            continue
        regions = [c["region"]] + ([c["secondary"]] if c["secondary"] and kind in ("xray", "mri", "ortho") else [])
        for reg in regions:
            for s in pick(samples, kind, cond, reg, c["sex"], n if reg == c["region"] else 1, used, rng):
                timeline.append((kind, s))
    order = {k: i for i, (k, *_) in enumerate(PLAN)}
    timeline.sort(key=lambda x: order[x[0]])
    span_days = (c["received"] - timedelta(days=25) - c["dol"]).days - 70      # leave room for therapy and a gap
    step = max(3, span_days // max(1, len(timeline)))
    gap_done = False
    for kind, s in timeline:
        day = day + timedelta(days=0 if kind == "er" else int(rng.integers(max(2, step - 4), step + 5)))
        if kind == "soap" and not gap_done:
            day += timedelta(days=48)            # a treatment gap the MED-02 rule should catch
            gap_done = True
        prov = dict((k, p) for k, _, p, _ in PLAN)[kind]
        doc, secs = clinical(c, kind, s, day, prov)
        faxed = kind in ("rehab",) and rng.random() < 0.6
        if faxed:
            doc = fax(doc, prov.upper()[:18], d(day + timedelta(days=3)), int(rng.integers(1e6)))
        add(f"{TITLES[kind].title()} ({s['name']})", doc, kind,
            {"sample": s["name"], "specialty": s["spec"], "date": day.isoformat(), "faxed": faxed,
             "sections": [[h, b[:400]] for h, b in secs if h]})
        visits.append((day, kind, prov))
        if kind in ("ortho", "rehab") and not any(m["kind"] == "pt" for m in manifest):
            for i, pday in enumerate(pt_days(day, rng)):
                add(f"Physical therapy daily note {i + 1}", pt_note(c, i + 1, pday, rng), "pt", {"date": pday.isoformat()})
                visits.append((pday, "rehab", "Riverfront Rehabilitation"))

    # prior history. Real office notes about the same region before the loss (the claimant denies these);
    # one arrives as a fax. Plus years of unrelated primary-care visits, as a real certified record would have.
    for j, s in enumerate(prior_picks):
        pd_ = date(c["prior_year"], int(rng.integers(1, 12)), int(rng.integers(1, 28)))
        doc, secs = clinical(c, "prior", s, pd_, "West Shore Family Medicine")
        if j == 1:
            doc = fax(doc, "WEST SHORE FAM MED", d(c["received"] - timedelta(days=40)), int(rng.integers(1e6)))
        add(f"Prior office visit ({s['name']})", doc, "prior", {"sample": s["name"], "date": pd_.isoformat(), "faxed": j == 1,
                                                                  "sections": [[h, b[:400]] for h, b in secs if h]})
    other = samples[(samples.spec.str.startswith("SOAP") | samples.spec.isin(["General Medicine", "Office Notes"]))
                    & ~samples.text.str.contains(REGION_RX[c["region"]], case=False)
                    & samples.sex.isin([c["sex"], "?"]) & ~samples["Unnamed: 0"].isin(used)]
    for s in other.sample(8, random_state=int(rng.integers(1e9))).to_dict("records"):
        used.add(s["Unnamed: 0"])
        pd_ = date(int(rng.integers(c["prior_year"] - 4, c["dol"].year)), int(rng.integers(1, 12)), int(rng.integers(1, 28)))
        pd_ = min(pd_, c["dol"] - timedelta(days=30))
        doc, secs = clinical(c, "prior", s, pd_, "West Shore Family Medicine")
        add(f"Primary care visit ({s['name']})", doc, "history", {"sample": s["name"], "date": pd_.isoformat(),
                                                                  "sections": [[h, b[:400]] for h, b in secs if h]})

    bill_doc, total = bills(c, visits)
    add("Medical billing summary", bill_doc, "bills", {"total": total})
    wdoc, wages = wage(c)
    add("Employer wage verification", wdoc, "wage", {"total": wages})
    add("Correspondence", letters(c))
    add("Time-limited demand", demand(c, total, wages), "demand")
    # the attorney's packet re-sends the ER and imaging reports
    for m in [m for m in manifest if m["kind"] in ("er", "mri", "xray", "ortho", "surgery", "discharge") and not m.get("faxed")]:
        s = samples[samples.name == m["sample"]].iloc[0].to_dict()
        doc, _ = clinical(c, m["kind"], s, date.fromisoformat(m["date"]), dict((k, p) for k, _, p, _ in PLAN)[m["kind"]],
                          copy_note=" (copy produced by counsel)")
        add(f"Demand enclosure - {m['document']} (copy)", doc, "copy")
    entries = [(c["dol"] + timedelta(days=1), "Claim set up. Liability investigation opened."),
               (c["dol"] + timedelta(days=4), f"Recorded statement: claimant denies any prior {c['region']} problems."),
               (c["dol"] + timedelta(days=10), "Police report received. Insured cited. Liability accepted."),
               (c["received"], f"Time-limited demand received for ${c['demand']:,}. Diary the deadline.")]
    if c["siu"]:
        entries.append((c["received"] + timedelta(days=2), "SIU referral sent. Do not discuss with counsel."))
    add("Claim diary", diary(c, entries))
    if c["siu"]:
        add("SIU referral", siu(c), "siu")
    add("Defense counsel memo", privileged(c), "privileged")

    out = pymupdf.open()
    for doc in docs:
        out.insert_pdf(doc)
    out.save(OUT / "claims" / f"{c['claim']}.pdf", garbage=3, deflate=True)
    (OUT / f"{c['claim']}_manifest.json").write_text(json.dumps({"claim": c["claim"], "spec": {k: str(v) for k, v in c.items()},
                                                                   "documents": manifest}, indent=1))
    return len(out), manifest


def register_policies():
    p = OUT / "policies.json"
    lib = json.loads(p.read_text())
    for c in CLAIMS:
        if not any(x["policy"] == c["policy"] for x in lib["policies"]):
            lib["policies"].append({"policy": c["policy"], "state": c["state"], "form": "NG-AUTO",
                                    "term_start": (c["dol"] - timedelta(days=120)).isoformat(),
                                    "term_end": (c["dol"] + timedelta(days=245)).isoformat(), "endorsements": ["NG-PA-AE"],
                                    "limits": {"bodily injury": f"${c['limit']:,} per person / ${c['limit'] * 2:,} per accident"}})
        if not any(x["claim"] == c["claim"] for x in lib["claims"]):
            lib["claims"].append({"claim": c["claim"], "policy": c["policy"], "date_of_loss": c["dol"].isoformat()})
    lib.setdefault("fee_schedule", {}).update({"72141": 1150.00, "73721": 1100.00, "99244": 290.00, "95886": 620.00,
                                               "63030": 14200.00, "27447": 15800.00, "99238": 140.00, "99213": 110.00,
                                               "72040": 140.00, "99284": 980.00})
    p.write_text(json.dumps(lib, indent=2))


if __name__ == "__main__":
    random.seed(5)
    samples = load_samples()
    register_policies()
    for i, c in enumerate(CLAIMS):
        n, man = make_claim(c, samples, np.random.default_rng(100 + i))
        kinds = {}
        for m in man:
            kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
        print(f"{c['claim']}: {n} pages, {len(man)} documents, {kinds}")
