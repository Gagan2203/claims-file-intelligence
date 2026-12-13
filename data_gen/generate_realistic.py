"""Generate a realistic, heavy bodily-injury claim file: CLM-2026-0731.

~300 pages, ~25 document types, each typeset as its own document (headers,
footers, "Page x of y", tables, forms), then merged in the order an insurer
receives them. Some pages are faxed scans (image only, skewed, noisy) so
the pipeline must OCR them. All people, providers and numbers are fictional.

Planted facts (what the demo must find):
  - Claimant tells the adjuster he never had back problems (recorded statement).
  - 2022 primary-care visit: lumbar strain after lifting at work (PCP records).
  - 2022 Keystone PT records arrive as a FAX (scanned): only OCR can read them.
  - ISO report shows a 2022 workers' comp claim for the lower back.
  - Time-limited policy-limits demand: 30 days from receipt (received 11/24/2026).
  - MRI bill submitted twice (once in the attorney's packet).
  - PT charges billed far above the fee schedule.
  - 57-day gap in treatment, resumed shortly before the demand.
  - SIU referral (restricted) and defense counsel memo (privileged).
  - IME: degenerative disc disease predates the accident.
"""
import io
import json
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

random.seed(11)
OUT = Path(__file__).resolve().parent.parent / "data"
CLAIM = "CLM-2026-0731"
DOL = date(2026, 5, 18)

SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=SS["Heading1"], fontSize=15, leading=19, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=3)
BODY = ParagraphStyle("b", parent=SS["BodyText"], fontSize=10.5, leading=14.5)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=9, leading=12, textColor=colors.HexColor("#333333"))


def d(dt, fmt="us"):
    return {"us": dt.strftime("%m/%d/%Y"), "iso": dt.isoformat(), "short": dt.strftime("%m/%d/%y"),
            "long": dt.strftime("%B %-d, %Y")}[fmt]


def P(text, style=BODY):
    return Paragraph(text, style)


def grid(rows, widths=None, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 9.5), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e6e6"))]
    t.setStyle(TableStyle(st))
    return t


def form(pairs, cols=2):
    """Key/value form boxes, like an intake or police form."""
    rows, row = [], []
    for k, v in pairs:
        row += [P(f"<b>{k}</b>", SMALL), P(str(v), BODY)]
        if len(row) == cols * 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row + [""] * (cols * 2 - len(row)))
    w = 7.0 * inch / cols
    return grid(rows, [w * 0.38, w * 0.62] * cols, header=False)


# ---------------------------------------------------------------- page chrome
def make_canvas(header, footer):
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
                self.setFont("Helvetica", 7.5)
                self.setFillColor(colors.HexColor("#555555"))
                self.drawString(0.75 * inch, 10.5 * inch, header)
                self.drawRightString(7.75 * inch, 10.5 * inch, f"{CLAIM}")
                self.drawString(0.75 * inch, 0.5 * inch, footer)
                self.drawRightString(7.75 * inch, 0.5 * inch, f"Page {i} of {n}")
                super().showPage()
            super().save()
    return NumberedCanvas


def build(story, header, footer="Confidential claim record"):
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=letter, topMargin=0.9 * inch, bottomMargin=0.8 * inch,
                      leftMargin=0.75 * inch, rightMargin=0.75 * inch).build(story, canvasmaker=make_canvas(header, footer))
    return pymupdf.open("pdf", buf.getvalue())


def fax(doc, sender, when):
    """Turn a typeset document into faxed scans: image only, skewed, noisy, grey."""
    out = pymupdf.open()
    for i, pg in enumerate(doc):
        pix = pg.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.w, pix.h), pix.samples).convert("L")
        dr = ImageDraw.Draw(img)
        dr.text((40, 12), f"FROM: {sender}   {when}   FAX 717-555-0130   P.{i + 1:02d}", fill=60)
        arr = np.asarray(img, dtype=np.int16)
        arr = arr + np.random.default_rng(i).normal(0, 6, arr.shape).astype(np.int16)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).rotate(random.uniform(-0.7, 0.7), fillcolor=235)
        img = img.filter(ImageFilter.GaussianBlur(0.35))
        b = io.BytesIO()
        img.save(b, "JPEG", quality=70)
        np_ = out.new_page(width=612, height=792)
        np_.insert_image(np_.rect, stream=b.getvalue())
    return out


# ---------------------------------------------------------------- documents
def fnol():
    s = [P("FIRST NOTICE OF LOSS - AUTO", H1), P("Northgate Mutual Insurance Company - Claims Intake", SMALL), Spacer(1, 6),
         form([("Claim number", CLAIM), ("Report date", d(DOL + timedelta(days=1))), ("Policy number", "PA-AUTO-204417"),
               ("Line", "Personal auto"), ("Named insured", "Linda Carver"), ("Insured vehicle", "2022 Ford Explorer, VIN ...4471"),
               ("Date of loss", d(DOL)), ("Time of loss", "08:12"),
               ("Location", "N. 2nd St and Forster St, Harrisburg, PA"), ("Police agency", "Harrisburg Bureau of Police"),
               ("Police report no.", "HBG-26-118204"), ("Reported by", "Linda Carver (insured)")]),
         P("Loss description", H2),
         P("Insured states she was travelling east on Forster St and entered the intersection on what she believed was a "
           "yellow light. Her vehicle struck the passenger side of a 2017 Honda Civic travelling north on N. 2nd St. "
           "The other driver complained of neck and back pain and left by ambulance. Insured was not injured. "
           "Insured vehicle drivable with front-end damage."),
         P("Third parties", H2),
         grid([["Role", "Name", "Phone", "Vehicle", "Injury reported"],
               ["Claimant driver", "James Thompson", "717-555-0148", "2017 Honda Civic", "Neck, low back, right shoulder"],
               ["Passenger (claimant veh.)", "None", "", "", ""],
               ["Witness", "Denise Walker", "717-555-0177", "Pedestrian", "None"]], [1.3 * inch, 1.3 * inch, 1 * inch, 1.3 * inch, 2.1 * inch]),
         P("Coverages", H2),
         grid([["Coverage", "Limit", "Deductible"], ["Bodily injury liability", "$100,000 / $300,000", "-"],
               ["Property damage liability", "$50,000", "-"], ["Collision", "ACV", "$500"],
               ["First party medical benefits", "$5,000", "-"]], [2.6 * inch, 2.4 * inch, 2 * inch]),
         Spacer(1, 10), P("Intake representative: M. Ortiz, ext. 4410. Assigned to: K. Brennan, Casualty Unit 3.", SMALL)]
    return build(s, "Northgate Mutual - First Notice of Loss")


def police():
    narr = ("Unit 1 (Ford Explorer, operator Linda Carver) was eastbound on Forster St. Unit 2 (Honda Civic, operator "
            "James Thompson) was northbound on N. 2nd St on a green signal. Unit 1 entered the intersection against a "
            "steady red signal per witness Walker and the intersection camera (HBG cam 2-14). Unit 1 front struck Unit 2 "
            "right side at the B-pillar. Unit 2 rotated and came to rest against the curb. Unit 2 operator complained of "
            "neck and low back pain and was transported by Harrisburg EMS Medic 3 to UPMC Harrisburg. Airbags deployed in "
            "Unit 2 (side curtain). No impairment suspected for either operator.")
    s = [P("POLICE CRASH REPORTING FORM", H1), P("Harrisburg Bureau of Police - Traffic Division", SMALL),
         form([("Incident no.", "HBG-26-118204"), ("Crash date", d(DOL)), ("Arrival time", "08:19"), ("Weather", "Clear"),
               ("Road surface", "Dry"), ("Lighting", "Daylight"), ("Intersection type", "Four-way, signalized"),
               ("Speed limit", "25 mph"), ("Investigating officer", "Ofc. T. Mendez #4471"), ("Reviewed by", "Sgt. A. Fuller")]),
         P("Unit information", H2),
         grid([["Unit", "Operator", "DOB", "Vehicle", "Insurer", "Damage area", "Towed"],
               ["1", "Linda Carver", "02/11/1968", "2022 Ford Explorer", "Northgate Mutual", "Front", "No"],
               ["2", "James Thompson", "04/22/1979", "2017 Honda Civic", "Penn National", "Right side", "Yes"]],
              [0.4 * inch, 1.1 * inch, 0.8 * inch, 1.2 * inch, 1.1 * inch, 1 * inch, 0.6 * inch]),
         P("Narrative", H2), P(narr), P("Contributing factors", H2),
         grid([["Unit", "Factor code", "Description"], ["1", "07", "Ran red light"], ["2", "00", "None"]], [1 * inch, 1.2 * inch, 4.8 * inch]),
         PageBreak(), P("Citations issued", H2),
         grid([["Unit", "Statute", "Description", "Citation no."], ["1", "75 Pa.C.S. 3112(a)(3)(i)", "Steady red indication", "T-0938817"]],
              [0.6 * inch, 2 * inch, 2.6 * inch, 1.8 * inch]),
         P("Injuries", H2),
         grid([["Person", "Unit", "Severity", "Transported to", "By"], ["James Thompson", "2", "Possible injury (C)", "UPMC Harrisburg", "Medic 3"]],
              [1.5 * inch, 0.6 * inch, 1.4 * inch, 1.8 * inch, 1.7 * inch]),
         P("Witness statements", H2),
         P("Denise Walker, pedestrian at NE corner: \"The SUV came straight through the red. The little car already had the green "
           "and was halfway across.\""),
         P("Diagram", H2), P("Unit 2 northbound in right lane; Unit 1 eastbound; point of impact center of intersection; final rest "
                             "Unit 2 at NE curb facing northeast. (Diagram on file, not reproduced.)", SMALL)]
    return build(s, "Harrisburg Bureau of Police - Crash Report")


def recorded_statement():
    qa = [("Can you state your name and date of birth for the recording?", "James Thompson, April 22nd, 1979."),
          ("Do you understand this call is being recorded, and do I have your permission?", "Yes."),
          ("Tell me in your own words what happened on May 18th.", "I was driving to work up Second Street. I had the green light. "
           "I was in the middle of the intersection and this SUV just came out of nowhere and hit my side. The car spun around and hit the curb."),
          ("Were you wearing your seatbelt?", "Yes, always."),
          ("Did you lose consciousness?", "No. My head hit the window but I didn't black out."),
          ("Where were you hurt?", "My neck, my lower back mostly, and my right shoulder."),
          ("Did you go to the hospital?", "Yes, the ambulance took me to UPMC downtown. They did X-rays and a CT of my neck."),
          ("Have you ever injured your back or neck before this accident?", "No, never. I never had any back problems before this."),
          ("Any prior car accidents or workers' compensation claims?", "No. Nothing like that."),
          ("Have you ever seen a chiropractor or physical therapist before?", "No."),
          ("Who is your family doctor?", "Dr. Rao at Susquehanna Family Practice, but I don't really go much."),
          ("What do you do for work?", "I'm a warehouse lead at Keystone Distribution in Middletown. Forklift and loading."),
          ("Have you missed work?", "I've been out since the accident. My doctor has me off."),
          ("Are you treating now?", "Physical therapy at Capital Orthopedics twice a week, and they're talking about shots."),
          ("Has anyone suggested a lawyer to you?", "I talked to a lawyer, Moreno, but I haven't signed anything yet."),
          ("Is there anything else you want to add?", "Just that the other lady ran the light. Everybody saw it.")]
    s = [P("RECORDED STATEMENT - TRANSCRIPT", H1),
         form([("Claim", CLAIM), ("Statement of", "James Thompson (claimant)"), ("Taken by", "K. Brennan, Northgate Mutual"),
               ("Date", d(DOL + timedelta(days=3))), ("Method", "Telephone, recorded with consent"), ("Duration", "14 min 32 sec")]),
         Spacer(1, 8)]
    for i, (q, a) in enumerate(qa, 1):
        s += [P(f"<b>Q{i} (Brennan):</b> {q}"), P(f"<b>A{i} (Thompson):</b> {a}"), Spacer(1, 4)]
    s += [Spacer(1, 10), P("End of statement. Transcribed by Northgate transcription services; reviewed for accuracy.", SMALL)]
    return build(s, "Northgate Mutual - Recorded Statement")


def diary():
    entries = [
        (DOL + timedelta(days=1), "Claim set up. Liability investigation opened. Police report ordered."),
        (DOL + timedelta(days=3), "Recorded statement taken from claimant. Claimant denies any prior back or neck injury. Treating at Capital Orthopedics."),
        (DOL + timedelta(days=6), "Police report received: insured cited for red light. Witness supports claimant. Liability accepted 100%."),
        (DOL + timedelta(days=9), "PD: claimant vehicle total loss, ACV $14,850 paid to Penn National subrogation."),
        (DOL + timedelta(days=24), "Letter of representation received from Moreno Law Group. All contact through counsel."),
        (DOL + timedelta(days=45), "BI reserve set at $35,000 pending records."),
        (DOL + timedelta(days=70), "Records request sent to Capital Orthopedics, UPMC, Harbor Pain & Spine. HIPAA authorization on file."),
        (date(2026, 8, 20), "ISO ClaimSearch returned a 2022 workers' compensation claim (lumbar). Requested prior PCP records."),
        (date(2026, 9, 2), "IME scheduled with Dr. R. Kline for 09/29/2026."),
        (date(2026, 9, 18), "Claimant resumed PT after 8-week gap. Noted."),
        (date(2026, 10, 14), "IME report received. Degenerative changes predate accident; aggravation only. Reserve to $60,000."),
        (date(2026, 11, 24), "Policy-limits demand received ($100,000), time limited. Diary deadline. Referred to litigation unit for review."),
        (date(2026, 11, 26), "SIU referral sent (see SIU file). Do not discuss with counsel."),
    ]
    s = [P("CLAIM DIARY / ADJUSTER NOTES", H1), P("Casualty Unit 3 - K. Brennan", SMALL), Spacer(1, 6),
         grid([["Date", "Author", "Note"]] + [[d(e), "KB", P(t)] for e, t in entries], [0.9 * inch, 0.5 * inch, 5.6 * inch])]
    return build(s, "Northgate Mutual - Claim Diary")


def photos():
    s = [P("VEHICLE DAMAGE PHOTOGRAPHS", H1), P("Taken by appraiser J. Kowalski, " + d(DOL + timedelta(days=4)), SMALL)]
    for i, cap in enumerate(["Unit 2 right side, B-pillar intrusion approx. 9 inches", "Unit 2 interior, deployed side curtain airbag",
                             "Unit 1 front bumper and hood damage", "Unit 2 right rear wheel, suspension damage"]):
        img = Image.new("RGB", (640, 380), (90 + i * 10, 100, 110))
        dr = ImageDraw.Draw(img)
        dr.rectangle([60, 120, 580, 300], fill=(150, 150, 160))
        dr.polygon([(300, 120), (360, 210), (300, 300)], fill=(60, 60, 70))
        b = io.BytesIO()
        img.save(b, "JPEG", quality=70)
        s += [Spacer(1, 6), RLImage(io.BytesIO(b.getvalue()), 4.6 * inch, 2.7 * inch), P(f"Photo {i + 1}: {cap}", SMALL)]
        if i == 1:
            s.append(PageBreak())
    return build(s, "Northgate Mutual - Appraisal Photos")


def estimate():
    lines = [("Front door R", "Replace", 1240.00, 3.5), ("Rear door R", "Replace", 1110.00, 3.0), ("B-pillar R", "Section repair", 0, 9.5),
             ("Rocker panel R", "Replace", 385.00, 4.0), ("Side curtain airbag", "Replace", 1420.00, 1.2),
             ("Front seat belt R", "Replace", 310.00, 0.6), ("Lower control arm R rear", "Replace", 265.00, 1.4),
             ("Wheel R rear alloy", "Replace", 410.00, 0.3), ("Refinish R side", "Refinish", 0, 7.8), ("Paint materials", "", 612.00, 0)]
    rows = [["Line", "Operation", "Part $", "Labor hrs"]] + [[a, b, f"${c:,.2f}", f"{h:.1f}"] for a, b, c, h in lines]
    parts = sum(x[2] for x in lines)
    labor = sum(x[3] for x in lines) * 68
    s = [P("COLLISION ESTIMATE", H1), form([("Shop", "Apex Collision Center, Harrisburg"), ("Vehicle", "2017 Honda Civic LX"),
                                            ("Mileage", "71,204"), ("Estimator", "J. Kowalski")]),
         Spacer(1, 6), grid(rows, [2.4 * inch, 1.6 * inch, 1.4 * inch, 1.6 * inch]), Spacer(1, 6),
         grid([["Parts", f"${parts:,.2f}"], ["Labor (31.3 hrs @ $68)", f"${labor:,.2f}"], ["Tax", f"${(parts) * 0.06:,.2f}"],
               ["Estimate total", f"${parts + labor + parts * 0.06:,.2f}"], ["ACV (CCC valuation)", "$14,850.00"],
               ["Disposition", "Total loss - repair exceeds 75% of ACV"]], [3.5 * inch, 3.5 * inch], header=False)]
    return build(s, "Apex Collision Center - Estimate")


def ems():
    s = [P("EMS PATIENT CARE REPORT", H1), P("Harrisburg EMS - Medic 3", SMALL),
         form([("Patient", "James Thompson"), ("DOB", "04/22/1979"), ("Incident", "MVC, side impact"), ("Date", d(DOL)),
               ("Dispatched", "08:14"), ("On scene", "08:21"), ("Transport", "UPMC Harrisburg ED"), ("Arrived", "08:47")]),
         P("Assessment", H2),
         P("Restrained driver, side impact passenger side. Ambulatory at scene. C/o neck pain 6/10 and low back pain 7/10, "
           "right shoulder pain. GCS 15. No LOC per patient. C-collar applied per protocol. Vitals BP 142/88, HR 96, RR 18, SpO2 98%."),
         P("Treatment", H2), P("Spinal motion restriction, cold pack right shoulder. Transported non-emergent.")]
    return build(s, "Harrisburg EMS - Patient Care Report")


def er(copy=False):
    hdr = "UPMC Harrisburg - Emergency Department" + (" (copy produced by Moreno Law Group)" if copy else "")
    s = [P("EMERGENCY DEPARTMENT PHYSICIAN RECORD", H1), P(hdr, SMALL),
         form([("Patient", "Thompson, James"), ("MRN", "UPMC-88120477"), ("DOB", "04/22/1979"), ("SSN", "***-**-4417"),
               ("Date of service", d(DOL)), ("Arrival", "08:47"), ("Attending", "Dr. Helen Yoon, MD"), ("Disposition", "Discharged 13:20")]),
         P("History of present illness", H2),
         P("47-year-old male, restrained driver in a side-impact motor vehicle collision this morning, passenger side struck at "
           "moderate speed. Reports neck pain, low back pain radiating to the right buttock, and right shoulder pain. Denies "
           "loss of consciousness, numbness or weakness. Patient denies prior history of back problems."),
         P("Review of systems", H2), P("Negative except as in HPI."),
         P("Past medical history", H2), P("Hypertension (lisinopril). No surgeries."),
         P("Physical examination", H2),
         P("Cervical: midline tenderness C5-C6, paraspinal spasm. Lumbar: paraspinal tenderness L4-S1 bilaterally, no step-off. "
           "Straight leg raise negative bilaterally. Right shoulder: tenderness AC joint, full passive range of motion. "
           "Neuro: strength 5/5 all extremities, sensation intact, reflexes 2+ symmetric."),
         PageBreak(), P("Imaging", H2),
         grid([["Study", "Result"], ["CT cervical spine w/o contrast", "No acute fracture. Mild degenerative changes C5-C6."],
               ["X-ray lumbar spine 3 views", "No fracture. Mild disc space narrowing L4-L5 and L5-S1."],
               ["X-ray right shoulder", "No fracture or dislocation."]], [2.5 * inch, 4.5 * inch]),
         P("Medical decision making", H2),
         P("Mechanism and exam consistent with soft tissue injury. Imaging negative for acute injury. Degenerative findings noted "
           "and discussed with patient."),
         P("Diagnoses", H2),
         grid([["ICD-10", "Description"], ["S13.4XXA", "Sprain of ligaments of cervical spine, initial"],
               ["S33.5XXA", "Sprain of ligaments of lumbar spine, initial"], ["S43.401A", "Sprain of right shoulder joint, initial"],
               ["V43.52XA", "Car driver injured in collision with other motor vehicle in traffic accident"]], [1.4 * inch, 5.6 * inch]),
         P("Discharge", H2),
         P("Cyclobenzaprine 10 mg at bedtime, naproxen 500 mg twice daily. Follow up with orthopedics within 1 week. Return "
           "precautions given. Off work 3 days.")]
    return build(s, "UPMC Harrisburg - Emergency Department")


def ortho_consult(n, dt, text, plan):
    s = [P(f"ORTHOPEDIC {'CONSULTATION' if n == 1 else 'FOLLOW-UP VISIT'}", H1), P("Capital Orthopedics &amp; Spine, Harrisburg PA", SMALL),
         form([("Patient", "James Thompson"), ("DOB", "04/22/1979"), ("Visit date", d(dt, "iso")), ("Provider", "Dr. Samuel Ofori, MD")]),
         P("Subjective", H2), P(text), P("Assessment and plan", H2), P(plan)]
    return build(s, "Capital Orthopedics & Spine")


def mri(dt, region, findings, impression):
    s = [P(f"MRI {region.upper()} WITHOUT CONTRAST", H1), P("Capital Orthopedics &amp; Spine - Imaging Center", SMALL),
         form([("Patient", "James Thompson"), ("DOB", "04/22/1979"), ("Exam date", d(dt)), ("Radiologist", "Dr. Priya Nair, MD"),
               ("Indication", "MVC 05/18/2026, persistent pain"), ("Comparison", "None available")]),
         P("Findings", H2)] + [P(f) for f in findings] + [P("Impression", H2)] + [P(f"{i}. {x}") for i, x in enumerate(impression, 1)]
    return build(s, "Capital Orthopedics & Spine - Imaging")


def pt_eval():
    s = [P("PHYSICAL THERAPY INITIAL EVALUATION", H1), P("Capital Orthopedics &amp; Spine - Rehabilitation", SMALL),
         form([("Patient", "James Thompson"), ("Date of service", d(date(2026, 5, 29))), ("Referring", "Dr. S. Ofori"),
               ("Therapist", "Megan Shultz, DPT")]),
         P("History", H2), P("Patient reports onset of neck and low back pain following MVC on 05/18/2026. Pain worse with sitting "
                             ">20 min, lifting, and bending. Patient reports no previous episodes of low back pain."),
         P("Objective", H2),
         grid([["Measure", "Result", "Norm"], ["Lumbar flexion", "45 deg", "60 deg"], ["Lumbar extension", "10 deg", "25 deg"],
               ["Cervical rotation R/L", "50 / 60 deg", "80 deg"], ["Oswestry Disability Index", "48% (severe)", "<20%"],
               ["Neck Disability Index", "36%", "<10%"], ["Lift floor to waist", "15 lb", "50 lb job demand"]],
              [2.6 * inch, 2.2 * inch, 2.2 * inch]),
         P("Goals", H2), P("1. Oswestry under 20% in 12 weeks. 2. Return to full-duty warehouse work. 3. Sit 60 minutes without pain."),
         P("Plan", H2), P("PT 2x per week for 12 weeks: therapeutic exercise (97110), manual therapy (97140), neuromuscular re-education (97112).")]
    return build(s, "Capital Orthopedics & Spine - Physical Therapy")


def pt_daily(visit, dt, pain, odi, note):
    s = [P("PHYSICAL THERAPY DAILY NOTE", H1), P("Capital Orthopedics &amp; Spine - Rehabilitation", SMALL),
         form([("Patient", "James Thompson"), ("Date of service", d(dt)), ("Visit", f"{visit} of 24 authorized"), ("Therapist", "M. Shultz, DPT")]),
         P("S:", H2), P(f"Patient reports low back pain {pain}/10 and neck pain {max(1, pain - 2)}/10. {note}"),
         P("O:", H2), P(f"Lumbar flexion {45 + visit}. Oswestry {odi}%. Performed core stabilization, McKenzie extension series, "
                        f"cervical retraction, scapular strengthening. Manual therapy to lumbar paraspinals 12 min."),
         P("A:", H2), P("Tolerated treatment well. " + ("Progressing toward goals." if pain > 3 else "Near goals; consider discharge.")),
         P("P:", H2), P("Continue plan of care. Billing: 97110 x2, 97140 x1, 97112 x1.")]
    return build(s, "Capital Orthopedics & Spine - Physical Therapy")


def esi(n, dt, level):
    s = [P("PROCEDURE NOTE - EPIDURAL STEROID INJECTION", H1), P("Harbor Pain &amp; Spine, Harrisburg PA", SMALL),
         form([("Patient", "James Thompson"), ("DOS", d(dt, "short")), ("Physician", "Dr. Victor Lang, MD"), ("Procedure", f"Lumbar transforaminal ESI #{n}"),
               ("Level", level), ("CPT", "64483")]),
         P("Pre-procedure diagnosis", H2), P("Lumbar radiculopathy (M54.16), disc protrusion L4-L5 (M51.26)."),
         P("Procedure", H2), P("Under fluoroscopic guidance, 22-gauge needle advanced to the right L4-L5 foramen. Contrast confirmed "
                               "epidural spread. Injected 80 mg triamcinolone with 2 mL 1% lidocaine. No complications."),
         P("Post-procedure", H2), P(f"Pain before {7 - n}/10, after {3 - min(n, 2)}/10. Follow up 3 weeks.")]
    return build(s, "Harbor Pain & Spine - Procedure Note")


def cms1500(provider, npi, items, copy_note=""):
    rows = [["Date of service", "CPT", "ICD-10", "Units", "Charge"]] + [[d(a), b, c, str(u), f"${amt:,.2f}"] for a, b, c, u, amt in items]
    total = sum(x[4] for x in items)
    s = [P("HEALTH INSURANCE CLAIM FORM (CMS-1500)", H1), P(provider + copy_note, SMALL),
         form([("Patient", "James Thompson"), ("Insured ID", "Third-party liability"), ("Billing provider", provider), ("NPI", npi),
               ("Tax ID", "23-48" + str(abs(hash(provider)) % 10000).zfill(4)), ("Accident related", "Yes - auto, PA, " + d(DOL))]),
         Spacer(1, 6), grid(rows, [1.4 * inch, 1 * inch, 1.2 * inch, 0.8 * inch, 1.6 * inch]), Spacer(1, 4),
         P(f"<b>Total charge: ${total:,.2f}</b>  Amount paid: $0.00  Balance due: ${total:,.2f}")]
    return build(s, provider + " - Billing")


def ub04():
    rows = [["Rev code", "Description", "HCPCS", "Charge"], ["0450", "Emergency room level 4", "99284", "$3,180.00"],
            ["0350", "CT scan cervical spine", "72125", "$2,640.00"], ["0320", "X-ray lumbar spine 3 views", "72110", "$610.00"],
            ["0320", "X-ray shoulder", "73030", "$420.00"], ["0250", "Pharmacy", "", "$86.00"]]
    s = [P("UB-04 INSTITUTIONAL CLAIM", H1), P("UPMC Harrisburg", SMALL),
         form([("Patient", "James Thompson"), ("Statement period", d(DOL) + " - " + d(DOL)), ("Type of bill", "0131"), ("Admit type", "Emergency")]),
         Spacer(1, 6), grid(rows, [1 * inch, 3 * inch, 1.2 * inch, 1.8 * inch]), Spacer(1, 4), P("<b>Total charges: $6,936.00</b>")]
    return build(s, "UPMC Harrisburg - Patient Accounts")


def pharmacy():
    rows = [["Fill date", "Drug", "Qty", "Prescriber", "Amount"]]
    for i in range(10):
        dt = DOL + timedelta(days=1 + i * 12)
        rows.append([d(dt), random.choice(["Naproxen 500 mg", "Cyclobenzaprine 10 mg", "Gabapentin 300 mg", "Lidocaine 5% patch"]),
                     random.choice(["30", "60", "90"]), random.choice(["Yoon", "Ofori", "Lang"]), f"${random.randint(14, 96)}.00"])
    s = [P("PHARMACY PRESCRIPTION HISTORY", H1), P("Rite Aid #11804, Harrisburg PA", SMALL), Spacer(1, 6),
         grid(rows, [1.1 * inch, 2.3 * inch, 0.6 * inch, 1.3 * inch, 1.2 * inch])]
    return build(s, "Rite Aid Pharmacy - Prescription History")


def wage():
    s = [P("EMPLOYER WAGE AND SALARY VERIFICATION", H1), P("Keystone Distribution LLC, Middletown PA - Human Resources", SMALL),
         form([("Employee", "James Thompson"), ("SSN", "123-45-4417"), ("Position", "Warehouse lead"), ("Hire date", "03/02/2015"),
               ("Hourly rate", "$27.40"), ("Avg hours / week", "44"), ("Last day worked", d(DOL - timedelta(days=1))),
               ("Returned", "Light duty 09/08/2026")]),
         P("Prior absences related to injury", H2),
         P("Employee was out on workers' compensation 08/10/2022 - 10/03/2022 (lumbar strain, lifting incident). Returned full duty."),
         P("Lost wages claimed", H2), P("16 weeks x 44 hours x $27.40 = $19,289.60 (overtime not included).")]
    return build(s, "Keystone Distribution - HR")


def lor():
    s = [P("Moreno Law Group, P.C.", H1), P("200 Market St, Suite 400, Harrisburg PA 17101 - 717-555-0199", SMALL), Spacer(1, 8),
         P(d(DOL + timedelta(days=22), "long")), P("Northgate Mutual Insurance Company<br/>Attn: K. Brennan, Casualty Unit 3"),
         P(f"Re: Our client James Thompson - Your insured Linda Carver - Claim {CLAIM}"),
         P("Please be advised that this office represents James Thompson for injuries sustained in the collision of May 18, 2026. "
           "Direct all further communication to the undersigned. Do not contact our client. Please forward the declarations page "
           "showing all bodily injury limits available to your insured."),
         P("Very truly yours,<br/>Jorge Moreno, Esq.")]
    return build(s, "Moreno Law Group - Correspondence")


def demand():
    specials = [["Provider", "Dates", "Billed"], ["Harrisburg EMS", d(DOL), "$1,150.00"], ["UPMC Harrisburg ED", d(DOL), "$6,936.00"],
                ["Capital Orthopedics (office visits)", "05/2026 - 10/2026", "$2,780.00"],
                ["Capital Orthopedics (MRI lumbar)", "07/02/2026", "$2,450.00"],
                ["Capital Orthopedics (MRI lumbar) - resubmitted", "07/02/2026", "$2,450.00"],
                ["Capital Orthopedics (physical therapy)", "05/29/2026 - 11/12/2026", "$21,840.00"],
                ["Harbor Pain & Spine (3 ESIs)", "08/2026 - 11/2026", "$13,500.00"], ["Rite Aid", "05/2026 - 09/2026", "$512.00"],
                ["Total medical specials", "", "$51,618.00"], ["Lost wages", "16 weeks", "$19,289.60"]]
    s = [P("Moreno Law Group, P.C.", H1), P("200 Market St, Suite 400, Harrisburg PA 17101", SMALL), Spacer(1, 6),
         P("November 20, 2026 - VIA CERTIFIED MAIL AND EMAIL"), P("<b>TIME-LIMITED POLICY LIMITS DEMAND</b>"),
         P(f"Re: James Thompson v. Linda Carver - Claim {CLAIM}"),
         P("Liability is clear. Your insured ran a steady red light, was cited, and an independent witness confirms the facts. Our "
           "client, a 47-year-old warehouse lead, suffered a lumbar disc protrusion at L4-L5 with radiculopathy, a cervical sprain "
           "and a right shoulder sprain. He has undergone six months of physical therapy and three epidural steroid injections."),
         P("Mr. Thompson had no history of back problems before this collision. He was an active, healthy man who worked long "
           "physical shifts without complaint."),
         P("Medical specials", H2), grid(specials, [3.2 * inch, 2 * inch, 1.8 * inch]),
         PageBreak(), P("Future care", H2),
         P("Dr. Ofori anticipates further injections and possible L4-L5 microdiscectomy, estimated at $48,000."),
         P("Pain and suffering", H2),
         P("Mr. Thompson cannot lift his children, cannot sit through a movie, and lost his overtime and his standing at work."),
         P("Demand", H2),
         P("We hereby demand the full bodily injury policy limits of $100,000 in exchange for a full release of your insured. "
           "<b>This offer will remain open for thirty (30) days from your receipt of this letter</b>, after which it is withdrawn "
           "and we will file suit and pursue all available remedies, including bad faith, for any judgment in excess of limits."),
         P("Enclosures: medical records and bills (182 pages)."), P("Very truly yours,<br/>Jorge Moreno, Esq."),
         Spacer(1, 8), P("RECEIVED NOV 24 2026 - NORTHGATE MUTUAL MAIL CENTER", SMALL)]
    return build(s, "Moreno Law Group - Demand")


def ime():
    paras = [
        ("Introduction", "At the request of Northgate Mutual I examined James Thompson on September 29, 2026 for an independent "
         "medical examination. I reviewed 412 pages of records including UPMC ED records, Capital Orthopedics records, Harbor Pain "
         "&amp; Spine records, MRI images and reports, and Susquehanna Family Practice records from 2019 to 2025."),
        ("History given by examinee", "Mr. Thompson reports that before May 18, 2026 he never had neck or back pain. When asked "
         "about the 2022 workers' compensation claim he stated it was \"a pulled muscle, it went away in a couple of weeks.\""),
        ("Prior records", "Susquehanna Family Practice note of 08/09/2022 documents low back pain after lifting at work, diagnosis "
         "lumbar strain, with referral to physical therapy. Keystone Physical Therapy records show six visits from August to "
         "September 2022 with residual intermittent low back pain at discharge. A 2024 annual physical notes \"occasional low back "
         "stiffness.\""),
        ("Examination", "Height 5'11\", weight 214 lb. Lumbar flexion 70 degrees with mild discomfort at end range. Straight leg "
         "raise negative bilaterally. Strength, sensation and reflexes normal and symmetric. Waddell signs 2 of 5. Cervical range "
         "of motion full. Right shoulder full range, negative impingement signs."),
        ("Imaging review", "The 07/02/2026 lumbar MRI shows an L4-L5 disc protrusion with disc desiccation and endplate "
         "changes at L4-L5 and L5-S1. Desiccation and endplate (Modic type 2) changes take years to develop and predate the "
         "May 18, 2026 collision. No acute findings such as edema or annular fissure enhancement are described."),
        ("Diagnoses", "1. Cervical sprain, resolved. 2. Right shoulder sprain, resolved. 3. Lumbar sprain superimposed on "
         "pre-existing degenerative disc disease at L4-L5 and L5-S1, temporary aggravation."),
        ("Causation", "Within a reasonable degree of medical certainty, the collision caused a temporary aggravation of "
         "pre-existing lumbar degenerative disc disease. The disc protrusion is degenerative and not caused by the collision."),
        ("Reasonableness of treatment", "Emergency care, orthopedic follow-up and twelve weeks of physical therapy were "
         "reasonable. Treatment after 08/31/2026, including the second and third epidural injections and physical therapy resumed "
         "after an eight-week gap, is not causally related to the collision."),
        ("Maximum medical improvement", "Mr. Thompson reached maximum medical improvement for collision-related injuries on "
         "09/01/2026. No permanent impairment is attributable to the collision. Surgery, if performed, would address degenerative disease."),
        ("Work status", "He can return to full duty without restriction as of the date of this examination."),
    ]
    s = [P("INDEPENDENT MEDICAL EXAMINATION REPORT", H1), P("Robert Kline, MD - Board Certified Orthopaedic Surgery", SMALL),
         form([("Examinee", "James Thompson"), ("DOB", "04/22/1979"), ("Exam date", d(date(2026, 9, 29))), ("Report date", d(date(2026, 10, 12))),
               ("Requested by", "Northgate Mutual"), ("Claim", CLAIM)])]
    for h, t in paras:
        s += [P(h, H2), P(t)]
    s += [Spacer(1, 10), P("I certify the above is true and correct to the best of my knowledge. Robert Kline, MD")]
    return build(s, "Robert Kline, MD - Independent Medical Examination")


def pcp_records():
    """Susquehanna Family Practice 2019-2025: routine visits, one 2022 back visit buried among them."""
    visits = []
    dt = date(2019, 2, 11)
    while dt < date(2025, 12, 1):
        visits.append(dt)
        dt += timedelta(days=random.randint(55, 120))
    s = [P("MEDICAL RECORDS - CERTIFIED COPY", H1), P("Susquehanna Family Practice, Camp Hill PA - Anita Rao, MD", SMALL),
         P("Records produced pursuant to HIPAA authorization dated 08/22/2026. 41 visits, 2019-2025.", SMALL), PageBreak()]
    for v in visits:
        if v.year == 2022 and v.month in (7, 8, 9) and not any(x == "back" for x in s if isinstance(x, str)):
            v = date(2022, 8, 9)
            s.append("back")
            body = [("Chief complaint", "Low back pain after lifting boxes at work 08/05/2022."),
                    ("HPI", "Warehouse lead felt a pull in the low back while lifting a 60 lb carton. Pain 6/10, radiates to right "
                     "buttock, worse with bending. Has had intermittent low back stiffness for about a year."),
                    ("Exam", "Lumbar paraspinal spasm L4-S1, flexion limited to 50 degrees, SLR negative, neuro intact."),
                    ("Assessment", "Lumbar strain (S39.012A). Work-related, workers' comp claim opened by employer."),
                    ("Plan", "Off work 2 weeks, naproxen, refer Keystone Physical Therapy 2x/week x 3 weeks. Return in 4 weeks.")]
        else:
            reason = random.choice(["Hypertension follow-up", "Annual physical", "Upper respiratory infection", "Medication refill",
                                    "Hypertension follow-up", "Seasonal allergies", "Right ankle sprain playing basketball"])
            bp = f"{random.randint(128, 146)}/{random.randint(80, 94)}"
            extra = (" Occasional low back stiffness in the morning, no treatment wanted." if v.year == 2024 and reason == "Annual physical" else "")
            body = [("Chief complaint", reason), ("Vitals", f"BP {bp}, HR {random.randint(66, 88)}, weight {random.randint(205, 219)} lb"),
                    ("Assessment", {"Hypertension follow-up": "Essential hypertension (I10), stable on lisinopril 10 mg.",
                                    "Annual physical": "Routine adult exam (Z00.00). Hypertension controlled." + extra,
                                    "Upper respiratory infection": "Acute URI (J06.9). Supportive care.",
                                    "Medication refill": "Hypertension (I10). Refilled lisinopril 90 days.",
                                    "Seasonal allergies": "Allergic rhinitis (J30.2). Start loratadine.",
                                    "Right ankle sprain playing basketball": "Sprain right ankle (S93.401A). RICE, brace."}[reason]),
                    ("Plan", "Return as scheduled.")]
        s += [P("OFFICE VISIT", H2), form([("Patient", "Thompson, James"), ("Visit date", d(v, "iso")), ("Provider", "Anita Rao, MD")], cols=3)]
        s += [P(f"<b>{h}:</b> {t}") for h, t in body]
        s.append(PageBreak())
    s = [x for x in s if x != "back"]
    return build(s, "Susquehanna Family Practice - Medical Records")


def keystone_pt_fax():
    """2022 PT records - typeset, then turned into a faxed scan."""
    notes = [(date(2022, 8, 16), "Initial evaluation. Low back pain 6/10 after lifting injury 08/05/2022. Lumbar flexion 40 deg. Oswestry 38%."),
             (date(2022, 8, 19), "Pain 5/10. Core stabilization, manual therapy lumbar. Tolerated well."),
             (date(2022, 8, 26), "Pain 5/10. Patient reports pain with prolonged standing at work."),
             (date(2022, 9, 2), "Pain 4/10. Flexion 55 deg."),
             (date(2022, 9, 9), "Pain 3/10. Home program progressed."),
             (date(2022, 9, 16), "Discharge. Residual intermittent low back pain 2-3/10 with heavy lifting. Oswestry 18%. Return PRN.")]
    s = [P("KEYSTONE PHYSICAL THERAPY", H1), P("Treatment records - Thompson, James - DOB 04/22/1979", SMALL), Spacer(1, 6)]
    for i, (dt, t) in enumerate(notes):
        s += [P(f"Date of service: {d(dt)}", H2), P(t), Spacer(1, 6)]
        if i % 2 == 1:
            s.append(PageBreak())
    doc = build(s, "Keystone Physical Therapy - Records")
    return fax(doc, "KEYSTONE PT", "08/29/2026 10:42")


def iso_report():
    s = [P("ISO CLAIMSEARCH - CLAIM HISTORY REPORT", H1), P("Search date " + d(date(2026, 8, 20)) + " - Requested by Northgate Mutual", SMALL),
         form([("Subject", "James Thompson"), ("DOB", "04/22/1979"), ("Address", "118 Walnut St, Harrisburg PA"), ("Match score", "High")]),
         Spacer(1, 6),
         grid([["Loss date", "Line", "Carrier", "Loss type", "Body part", "Status"],
               ["08/05/2022", "Workers' comp", "PMA Insurance", "Lifting injury", "Lower back", "Closed - paid $6,420"],
               ["11/14/2018", "Auto PD", "Penn National", "Parking lot", "N/A", "Closed - paid $2,110"]],
              [0.9 * inch, 1 * inch, 1.1 * inch, 1.2 * inch, 1 * inch, 1.8 * inch])]
    return build(s, "Verisk ISO ClaimSearch")


def siu():
    s = [P("SIU REFERRAL - RESTRICTED", H1), P("Special Investigations Unit - do not disclose to claimant, counsel or providers", SMALL),
         form([("Claim", CLAIM), ("Referred by", "K. Brennan"), ("Date", d(date(2026, 11, 26))), ("Investigator", "R. Lindqvist")]),
         P("Indicators", H2),
         P("1. Claimant denied prior back injury in recorded statement; ISO and PCP records show 2022 lumbar workers' comp claim. "
           "2. Treatment resumed after 57-day gap, shortly before demand. 3. ESI provider Harbor Pain &amp; Spine and counsel Moreno "
           "Law Group appear together on several closed claims under review. 4. Repair at Apex Collision Center (same group)."),
         P("Requested action", H2), P("Background review of provider billing; compare with ring analysis. Recorded statement under oath to be considered.")]
    return build(s, "Northgate Mutual - SIU")


def privileged():
    s = [P("PRIVILEGED AND CONFIDENTIAL - ATTORNEY-CLIENT COMMUNICATION / ATTORNEY WORK PRODUCT", H1),
         P("Halvorsen &amp; Pike LLP - defense counsel to Northgate Mutual", SMALL),
         form([("To", "Northgate Litigation Unit"), ("Date", d(date(2026, 12, 1))), ("Re", f"{CLAIM} - response to time-limited demand")]),
         P("Assessment", H2),
         P("Liability is clear. Damages are disputed: the IME supports a temporary aggravation only, and the prior 2022 lumbar claim "
           "undermines the demand letter's statement of no prior history. We value the case at $35,000 to $65,000 at verdict, "
           "with outlier risk to $110,000 if a jury accepts the surgical recommendation."),
         P("Recommendation", H2),
         P("Respond in writing before the demand deadline. Request the 2022 records from counsel to show good faith, and make a "
           "documented counter-offer. Do not let the deadline lapse without a written response, given excess exposure.")]
    return build(s, "Halvorsen & Pike LLP")


def hipaa():
    s = [P("AUTHORIZATION FOR RELEASE OF PROTECTED HEALTH INFORMATION", H1),
         form([("Patient", "James Thompson"), ("DOB", "04/22/1979"), ("SSN", "123-45-4417"), ("Address", "118 Walnut St, Harrisburg PA 17102"),
               ("Release to", "Northgate Mutual Insurance Co."), ("Purpose", "Evaluation of bodily injury claim"),
               ("Records", "All records 01/01/2019 to present"), ("Expires", "One year from signature")]),
         Spacer(1, 10), P("Signed: James Thompson    Date: 08/22/2026"), P("Witness: J. Moreno, Esq.")]
    return build(s, "HIPAA Authorization")



def nursing_notes():
    times = ["08:47", "09:05", "09:40", "10:15", "11:02", "11:45", "12:30", "13:15"]
    rows = [["Time", "Note", "RN"]]
    for t, n in zip(times, ["Triage: ESI level 3. C-collar in place. Pain neck 6/10, low back 7/10.",
                             "IV not indicated. Ice to right shoulder. Patient anxious, wife at bedside.",
                             "To CT for cervical spine. Collar maintained.", "Returned from CT. Pain 6/10. Ketorolac 15 mg IM given.",
                             "X-ray lumbar and shoulder completed.", "Collar cleared by Dr. Yoon after CT read. Ambulating with steady gait.",
                             "Pain reassessed 4/10. Tolerating PO fluids.", "Discharge instructions reviewed. Patient verbalized understanding."]):
        rows.append([t, P(n), "JM"])
    s = [P("EMERGENCY DEPARTMENT NURSING NOTES", H1), P("UPMC Harrisburg", SMALL),
         form([("Patient", "Thompson, James"), ("MRN", "UPMC-88120477"), ("Date of service", d(DOL))]), Spacer(1, 6),
         grid(rows, [0.8 * inch, 5.4 * inch, 0.8 * inch]),
         P("Home medications reconciled", H2), P("Lisinopril 10 mg daily. No other medications. Allergies: NKDA.")]
    return build(s, "UPMC Harrisburg - Nursing")


def harbor_intake_fax():
    s = [P("NEW PATIENT INTAKE QUESTIONNAIRE", H1), P("Harbor Pain &amp; Spine - completed by patient", SMALL),
         form([("Name", "James Thompson"), ("Date", "07/28/2026"), ("Referred by", "Dr. Ofori / Moreno Law Group"), ("Injury date", "05/18/2026")]),
         P("Pain history", H2),
         grid([["Question", "Answer"], ["Where is your pain?", "Low back, right leg, neck"], ["Pain now (0-10)", "7"],
               ["Have you had this pain before?", "[X] Yes  [ ] No  - 2022 work injury, lifting, PT, got better"],
               ["Prior injections or surgery?", "No"], ["Is this injury work related or auto?", "Auto accident"],
               ["Are you represented by an attorney?", "Yes - Moreno Law Group"]], [3 * inch, 4 * inch])]
    return fax(build(s, "Harbor Pain & Spine - Intake"), "HARBOR PAIN", "08/02/2026 15:10")


def letters():
    items = [(DOL + timedelta(days=2), "Linda Carver", "Acknowledgment of claim", "We acknowledge receipt of your claim and have assigned it to K. Brennan."),
             (DOL + timedelta(days=4), "James Thompson", "Third-party contact letter", "We are investigating the loss of 05/18/2026 and will contact you to discuss your injuries."),
             (DOL + timedelta(days=26), "Moreno Law Group", "Acknowledgment of representation", "We acknowledge your representation of James Thompson. Enclosed is the declarations page showing bodily injury limits of $100,000 per person."),
             (DOL + timedelta(days=70), "Capital Orthopedics & Spine", "Records request", "Please provide complete records and itemized bills for James Thompson from 05/18/2026 to present."),
             (date(2026, 8, 21), "Susquehanna Family Practice", "Records request", "Please provide records for James Thompson from 01/01/2019 to present, per the enclosed authorization."),
             (date(2026, 8, 21), "Keystone Physical Therapy", "Records request", "Please provide all treatment records for James Thompson, any dates."),
             (date(2026, 9, 2), "Moreno Law Group", "IME notice", "Your client is scheduled for an independent medical examination with Dr. Robert Kline on 09/29/2026 at 10:00."),
             (date(2026, 11, 25), "Moreno Law Group", "Acknowledgment of demand", "We acknowledge receipt on 11/24/2026 of your time-limited demand and are evaluating it.")]
    s = []
    for dt, to, subj, body in items:
        s += [P("Northgate Mutual Insurance Company", H1), P("Casualty Unit 3, PO Box 6100, Harrisburg PA 17106", SMALL), Spacer(1, 6),
              P(d(dt, "long")), P(f"To: {to}"), P(f"<b>Re: {subj} - Claim {CLAIM}</b>"), P(body),
              P("Sincerely,<br/>K. Brennan, Senior Casualty Adjuster"), PageBreak()]
    return build(s, "Northgate Mutual - Correspondence")


def lien():
    s = [P("NOTICE OF SUBROGATION LIEN", H1), P("Highmark Blue Shield - Recovery Services", SMALL),
         form([("Member", "James Thompson"), ("Group", "Keystone Distribution LLC"), ("Date of injury", d(DOL)), ("Lien amount", "$8,914.22")]),
         P("Highmark has paid benefits for treatment related to the injury above and asserts a lien on any third-party recovery."),
         grid([["Paid date", "Provider", "Paid"], ["06/30/2026", "Capital Orthopedics & Spine", "$3,410.10"],
               ["08/29/2026", "Harbor Pain & Spine", "$2,890.00"], ["10/31/2026", "Capital Orthopedics & Spine", "$2,614.12"]],
              [1.5 * inch, 3.5 * inch, 2 * inch])]
    return build(s, "Highmark - Recovery Services")


def labs(dt):
    rows = [["Test", "Result", "Reference"], ["Glucose", f"{random.randint(88, 112)} mg/dL", "70-99"],
            ["Creatinine", f"{random.uniform(0.8, 1.2):.2f} mg/dL", "0.7-1.3"], ["Potassium", f"{random.uniform(3.8, 4.9):.1f} mmol/L", "3.5-5.1"],
            ["Total cholesterol", f"{random.randint(180, 236)} mg/dL", "<200"], ["LDL", f"{random.randint(105, 152)} mg/dL", "<100"],
            ["HbA1c", f"{random.uniform(5.3, 5.9):.1f} %", "<5.7"]]
    s = [P("LABORATORY REPORT", H1), P("Quest Diagnostics for Susquehanna Family Practice", SMALL),
         form([("Patient", "Thompson, James"), ("Collected", d(dt)), ("Ordering", "Anita Rao, MD")]), Spacer(1, 6),
         grid(rows, [2.6 * inch, 2.2 * inch, 2.2 * inch])]
    return build(s, "Quest Diagnostics")

# ---------------------------------------------------------------- assemble
def assemble():
    docs, manifest = [], []

    def add(name, doc):
        start = sum(len(x) for x in docs) + 1
        docs.append(doc)
        manifest.append({"document": name, "first_page": start, "last_page": start + len(doc) - 1})

    add("First notice of loss", fnol())
    add("Police crash report", police())
    add("Appraisal photos", photos())
    add("Collision estimate", estimate())
    add("Recorded statement", recorded_statement())
    add("EMS report", ems())
    add("ED physician record", er())
    add("ED nursing notes", nursing_notes())
    add("UB-04 hospital bill", ub04())
    add("Ortho consult", ortho_consult(1, date(2026, 5, 26),
        "Neck pain 5/10, low back pain 7/10 radiating to the right buttock and posterior thigh since MVC 05/18/2026. Denies prior back problems.",
        "Lumbar sprain with possible radiculopathy. Start PT. MRI lumbar if not improved in 4 weeks. Off work."))
    add("Physical therapy evaluation", pt_eval())
    add("Letter of representation", lor())
    pt_visits, visit = [], 0
    dt = date(2026, 6, 1)
    while dt <= date(2026, 7, 20):            # first block, 2x/week
        visit += 1
        pt_visits.append((visit, dt))
        dt += timedelta(days=3 if visit % 2 else 4)
    dt = date(2026, 9, 15)                      # 57-day gap, then resumed
    while dt <= date(2026, 11, 12):
        visit += 1
        pt_visits.append((visit, dt))
        dt += timedelta(days=3 if visit % 2 else 4)
    pt_params = {}
    for i, (v, dt) in enumerate(pt_visits):
        pain = max(2, 7 - v // 3) if dt < date(2026, 8, 1) else random.choice([5, 6, 6, 5, 4])
        note = random.choice(["Sitting at home tolerated longer.", "Increased pain after helping a friend move furniture.",
                              "Sleeping better.", "Reports stiffness in the morning.", "Doing home exercises daily.",
                              "Missed last visit due to childcare."])
        pt_params[v] = (pain, max(16, 48 - v * 2), note)
        add(f"PT daily note {v}", pt_daily(v, dt, *pt_params[v]))
        if i == 8:
            add("MRI lumbar", mri(date(2026, 7, 2), "lumbar spine",
                ["L3-L4: normal disc height and signal.",
                 "L4-L5: disc desiccation with mild loss of height. Broad-based disc protrusion with right paracentral component "
                 "contacting the traversing right L5 nerve root. Modic type 2 endplate changes.",
                 "L5-S1: disc desiccation, mild bulge, no stenosis.", "Facets: mild hypertrophy L4-L5 and L5-S1."],
                ["L4-L5 right paracentral disc protrusion contacting the right L5 nerve root.",
                 "Multilevel degenerative disc disease L4-L5 and L5-S1 with Modic type 2 endplate changes."]))
            add("Ortho follow-up (MRI review)", ortho_consult(2, date(2026, 7, 8),
                "Low back pain 6/10 with right leg symptoms. MRI reviewed with patient.",
                "L4-L5 disc protrusion with right L5 radiculopathy. Refer Harbor Pain &amp; Spine for transforaminal ESI. Continue PT."))
        if i == 13:
            add("Pain clinic intake (faxed)", harbor_intake_fax())
        if i == 14:
            add("Epidural injection 1", esi(1, date(2026, 8, 4), "Right L4-L5"))
            add("Ortho follow-up 3", ortho_consult(3, date(2026, 8, 19), "Back pain 5/10 after first injection, leg symptoms improved.",
                "Improving. Continue home exercise; PT plan of care ending 07/20 not renewed. Return in 4 weeks."))
        if i == 16:
            add("Ortho follow-up 4", ortho_consult(4, date(2026, 9, 16), "Pain returned to 6/10 over last 3 weeks. No new injury reported.",
                "Restart PT 2x/week. Repeat ESI. Discussed microdiscectomy if no lasting relief."))
        if i == 24:
            add("Ortho follow-up 5", ortho_consult(5, date(2026, 10, 21), "Back pain 5/10, right leg intermittent. Light duty at work.",
                "Surgical candidate if third ESI fails. Estimated cost of L4-L5 microdiscectomy discussed."))
    add("Primary care records 2019-2025", pcp_records())
    for yr in (2020, 2021, 2022, 2023, 2024, 2025):
        add(f"Lab report {yr}", labs(date(yr, 3, 14)))
    add("Keystone PT records 2022 (faxed)", keystone_pt_fax())
    add("ISO ClaimSearch report", iso_report())
    add("HIPAA authorization", hipaa())
    add("Employer wage verification", wage())
    add("Epidural injection 2", esi(2, date(2026, 9, 22), "Right L4-L5"))
    add("IME report", ime())
    add("Epidural injection 3", esi(3, date(2026, 11, 3), "Right L4-L5"))
    add("Pharmacy history", pharmacy())
    add("Bill - Harrisburg EMS", cms1500("Harrisburg EMS", "1427055110", [(DOL, "A0427", "S33.5XXA", 1, 1150.00)]))
    add("Bill - Capital Ortho office visits", cms1500("Capital Orthopedics & Spine", "1689923044",
        [(date(2026, 5, 26), "99204", "S33.5XXA", 1, 610.00), (date(2026, 7, 8), "99214", "M51.26", 1, 390.00),
         (date(2026, 8, 19), "99214", "M51.26", 1, 390.00), (date(2026, 9, 16), "99214", "M51.26", 1, 390.00),
         (date(2026, 10, 21), "99215", "M51.26", 1, 1000.00)]))
    add("Bill - MRI lumbar", cms1500("Capital Orthopedics & Spine", "1689923044", [(date(2026, 7, 2), "72148", "M51.26", 1, 2450.00)]))
    pt_items = []
    for v, dt in pt_visits:
        pt_items += [(dt, "97110", "S33.5XXA", 2, 420.00), (dt, "97140", "S33.5XXA", 1, 230.00), (dt, "97112", "S33.5XXA", 1, 260.00)]
    for k in range(0, len(pt_items), 24):
        add(f"Bill - physical therapy {k // 24 + 1}", cms1500("Capital Orthopedics & Spine", "1689923044", pt_items[k:k + 24]))
    add("Bill - Harbor Pain & Spine", cms1500("Harbor Pain & Spine", "1902218876",
        [(date(2026, 8, 4), "64483", "M54.16", 1, 4500.00), (date(2026, 9, 22), "64483", "M54.16", 1, 4500.00),
         (date(2026, 11, 3), "64483", "M54.16", 1, 4500.00)]))
    add("Time-limited demand", demand())
    add("Demand enclosure - ED record (copy)", er(copy=True))
    for v, dt in pt_visits:
        add(f"Demand enclosure - PT note {v} (copy)", pt_daily(v, dt, *pt_params[v]))
    add("Correspondence", letters())
    add("Health insurer lien", lien())
    add("Demand enclosure - MRI bill (copy)", cms1500("Capital Orthopedics & Spine", "1689923044",
        [(date(2026, 7, 2), "72148", "M51.26", 1, 2450.00)], copy_note=" (resubmitted with demand)"))
    add("Claim diary", diary())
    add("SIU referral", siu())
    add("Defense counsel memo", privileged())

    out = pymupdf.open()
    for doc in docs:
        out.insert_pdf(doc)
    path = OUT / "claims" / f"{CLAIM}.pdf"
    out.save(path, garbage=3, deflate=True)
    (OUT / f"{CLAIM}_manifest.json").write_text(json.dumps(manifest, indent=1))
    return path, len(out), manifest


def add_policy_and_fee_schedule():
    p = OUT / "policies.json"
    lib = json.loads(p.read_text())
    if not any(x["policy"] == "PA-AUTO-204417" for x in lib["policies"]):
        lib["policies"].append({"policy": "PA-AUTO-204417", "state": "PA", "form": "NG-AUTO", "term_start": "2025-11-01",
                                "term_end": "2026-10-31", "endorsements": ["NG-PA-AE"],
                                "limits": {"bodily injury": "$100,000 per person / $300,000 per accident"}})
        lib["claims"].append({"claim": CLAIM, "policy": "PA-AUTO-204417", "date_of_loss": DOL.isoformat()})
    # Reference allowed amounts (fictional, PA auto fee schedule style)
    lib["fee_schedule"] = {"97110": 48.00, "97140": 44.00, "97112": 50.00, "72148": 1150.00, "64483": 1900.00,
                           "99204": 260.00, "99214": 170.00, "99215": 230.00, "A0427": 900.00}
    p.write_text(json.dumps(lib, indent=2))


if __name__ == "__main__":
    add_policy_and_fee_schedule()
    path, n, manifest = assemble()
    print(f"{path.name}: {n} pages, {len(manifest)} documents")
    for m in manifest:
        if not m["document"].startswith(("PT daily", "Bill - physical")):
            print(f"  p{m['first_page']:>4}-{m['last_page']:<4} {m['document']}")
