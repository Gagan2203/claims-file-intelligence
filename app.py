"""Demo web app.  Run:  python3 -m uvicorn app:app --port 8765 --no-access-log

  /            adjuster workspace (end user)
  /dev         developer view: pipeline inspector, chunks, rules, query debugger
  /components  component walkthrough from the first prototype
  /healthz     liveness;  /readyz  readiness (claims loaded, models available)
"""
import io
import json
import re
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from cfi import config, evaluate, llm, logs, observability, rules, retrieval_eval
from cfi.chunking import SIU_LINE
from cfi.pipeline import DATA, ClaimNotFound, System
from cfi.search import allowed, cross_encoder, embedder

logs.setup()
log = logs.get("cfi.api")
HERE = Path(__file__).parent
UPLOADS = DATA / "uploads"
UPLOADS.mkdir(exist_ok=True)
Role = Literal["adjuster", "siu", "legal"]


@asynccontextmanager
async def lifespan(_app):
    t = time.perf_counter()
    embedder(), cross_encoder("bge")         # load models now, not on the first question
    log.info("models loaded", extra=logs.kv(seconds=round(time.perf_counter() - t, 1)))
    log.info("ready", extra=logs.kv(claims=len(sys_.pages), llm=llm.provider() or "none",
                                     tracing=observability.enabled()))
    yield
    observability.flush()                    # send buffered traces before the process exits
    log.info("shutdown")


t0 = time.perf_counter()
sys_ = System()
log.info("claims loaded", extra=logs.kv(claims=sorted(sys_.pages), seconds=round(time.perf_counter() - t0, 1)))
app = FastAPI(title="Claims File Intelligence - prototype", lifespan=lifespan)
app.mount("/photos", StaticFiles(directory=DATA / "photos"), name="photos")
if config.CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])


# ---------------------------------------------------------------- request id, access log, errors
@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = logs.request_id.set(rid)
    t = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        logs.request_id.reset(token)
    ms = round((time.perf_counter() - t) * 1000)
    response.headers["X-Request-ID"] = rid
    if not request.url.path.startswith(("/static", "/photos")):
        logs.request_id.set(rid)
        log.info("request", extra=logs.kv(method=request.method, path=request.url.path, status=response.status_code, ms=ms))
        logs.request_id.set("-")
    return response


def _error(status, message, request):
    rid = logs.request_id.get()
    return JSONResponse({"error": message, "request_id": rid}, status_code=status, headers={"X-Request-ID": rid})


@app.exception_handler(ClaimNotFound)
async def _claim_missing(request: Request, exc: ClaimNotFound):
    return _error(404, f"Unknown claim: {exc.claim}", request)


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException):
    return _error(exc.status_code, exc.detail, request)


@app.exception_handler(RequestValidationError)
async def _bad_request(request: Request, exc: RequestValidationError):
    problems = "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
    return _error(422, f"Invalid request - {problems}", request)


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception):
    log.exception("unhandled error", extra=logs.kv(path=request.url.path))
    return _error(500, "Something went wrong on our side. Quote the request id if you report it.", request)


# ---------------------------------------------------------------- request bodies
class Ask(BaseModel):
    claim: str = Field(min_length=1, max_length=64)
    q: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    role: Role = "adjuster"
    debug: bool = False


class Check(BaseModel):
    claim: str = Field(min_length=1, max_length=64)
    sentence: str = Field(min_length=1, max_length=config.MAX_SENTENCE_CHARS)
    page: int = Field(ge=1)
    role: Role = "adjuster"


class Pol(BaseModel):
    claim: str = Field(min_length=1, max_length=64)
    topic: str = Field(min_length=1, max_length=200)
    role: Role = "adjuster"


class Decision(BaseModel):
    claim: str = Field(min_length=1, max_length=64)
    action: str = Field(min_length=1, max_length=40)
    note: str = Field(max_length=4000)
    role: Role = "adjuster"


def _page(claim, n, role):
    sys_.require(claim)
    p = next((p for p in sys_.pages.get(claim, []) if p.page == n), None)
    if p is None:
        raise HTTPException(404)
    if not allowed(p, role):
        sys_.log("demo", role, "page_denied", f"{claim} p{n}", [n])
        raise HTTPException(403, "Not visible to this role")
    return p


def _redact_block(p, b, role):
    return role != "siu" and p.doc_type != "siu_note" and bool(SIU_LINE.search(b["text"]))


# ---------------------------------------------------------------- health
@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    checks = {"claims_loaded": len(sys_.pages), "embedding_model": bool(embedder()), "reranker": bool(cross_encoder("bge")),
              "llm_provider": llm.provider(), "tracing": observability.enabled()}
    ok = checks["claims_loaded"] > 0
    return JSONResponse({"status": "ready" if ok else "not ready", **checks}, status_code=200 if ok else 503)


# ---------------------------------------------------------------- pages
@app.get("/")
def home():
    return FileResponse(HERE / "static" / "app.html")


@app.get("/dev")
def dev():
    return FileResponse(HERE / "static" / "dev.html")


@app.get("/components")
def components():
    return FileResponse(HERE / "static" / "index.html")


# ---------------------------------------------------------------- claim data
@app.get("/api/claims")
def claims():
    out = []
    for c in sys_.pages:
        meta = next((x for x in sys_.lib["claims"] if x["claim"] == c), {})
        out.append({"claim": c, "pages": len(sys_.pages[c]), "date_of_loss": meta.get("date_of_loss"),
                    "policy": meta.get("policy")})
    return {"claims": out, "ingest": sys_.ingest_reports}


@app.get("/api/claim/{claim}")
def claim_header(claim: str, role: Role = "adjuster"):
    sys_.require(claim)
    meta = next((x for x in sys_.lib["claims"] if x["claim"] == claim), {})
    pol = next((p for p in sys_.lib["policies"] if p["policy"] == meta.get("policy")), {})
    text = "\n".join(p.text for p in sys_.pages[claim][:3])
    def grab(rx):
        m = re.search(rx, text)
        return m[1].strip() if m else None
    return {"claim": claim, "date_of_loss": meta.get("date_of_loss"), "policy": meta.get("policy"),
            "state": pol.get("state"), "limits": pol.get("limits", {}),
            "insured": grab(r"(?:Named insured|Insured)\n?:?\s*([A-Z][a-z]+ [A-Z][a-z]+)"),
            "claimant": grab(r"Claimant(?: driver)?\s*\|?:?\s*([A-Z][a-z]+ [A-Z][a-z]+)") or grab(r"Claimant driver\n([A-Z][a-z]+ [A-Z][a-z]+)"),
            "location": grab(r"(?:Location|Loss location)\n?:?\s*(.+)"),
            "pages": len(sys_.pages[claim]), "documents": len({p.doc_id for p in sys_.pages[claim]}),
            "findings": rules.visible(sys_.findings.get(claim, []), role)}


@app.get("/api/documents/{claim}")
def documents(claim: str, role: Role = "adjuster"):
    sys_.require(claim)
    docs = {}
    for p in sys_.pages[claim]:
        d = docs.setdefault(p.doc_id, {"doc_id": p.doc_id, "title": p.title, "type": p.doc_type, "pages": [],
                                       "date": p.date.isoformat() if p.date else None, "restricted": False,
                                       "duplicate": True, "ocr": False})
        d["pages"].append(p.page)
        d["restricted"] |= not allowed(p, role)
        d["duplicate"] &= bool(p.duplicate_of)
        d["ocr"] |= p.status == "ocr"
    out = list(docs.values())
    for d in out:
        if d["restricted"]:
            d["title"] = "Restricted document"
    return out


@app.get("/api/page/{claim}/{n}")
def page(claim: str, n: int, role: Role = "adjuster"):
    p = _page(claim, n, role)
    sys_.log("demo", role, "open_page", f"{claim} p{n}", [n])
    blocks = []
    for b in p.blocks:
        red = _redact_block(p, b, role)
        blocks.append({"bbox": b["bbox"], "chrome": b.get("chrome", False), "redacted": red,
                       "text": "[restricted line]" if red else rules.mask(b["text"]),
                       "raw": None if red else (rules.mask(b["raw"]) if "raw" in b else None), "conf": b.get("conf")})
    chunks = [{"id": c.id, "section": c.section, "words": c.words, "text": rules.mask(c.text), "bboxes": c.bboxes,
               "tags": sorted(c.tags), "duplicate_of": c.duplicate_of}
              for c in sys_.index[claim].chunks if c.page == n and allowed(c, role)]
    return {"page": n, "doc_type": p.doc_type, "doc_id": p.doc_id, "title": p.title, "status": p.status,
            "confidence": p.confidence, "date": p.date.isoformat() if p.date else None, "tags": sorted(p.tags),
            "duplicate_of": p.duplicate_of, "width": p.width, "height": p.height, "blocks": blocks, "chunks": chunks,
            "text": "\n".join(b["text"] for b in blocks)}


@app.get("/api/page_image/{claim}/{n}")
def page_image(claim: str, n: int, role: Role = "adjuster", dpi: int = Query(110, ge=50, le=200)):
    p = _page(claim, n, role)
    src = next((f for f in list((DATA / "claims").glob(f"{claim}.pdf")) + list(UPLOADS.glob(f"{claim}.pdf"))), None)
    if src is None:
        raise HTTPException(404, "Source PDF for this claim is no longer available")
    with pymupdf.open(src) as doc:
        pg = doc[n - 1]
        pix = pg.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", (pix.w, pix.h), pix.samples)
        k = dpi / 72
        dr = ImageDraw.Draw(img)
        for m in set(rules.SSN.findall(p.text)):          # SEC-03: mask identifiers on the image too
            for r in pg.search_for(m):
                dr.rectangle([r.x0 * k, r.y0 * k, r.x1 * k, r.y1 * k], fill="black")
        for b in p.blocks:                                 # SEC-04: redact SIU lines in shared notes
            if _redact_block(p, b, role):
                x0, y0, x1, y1 = b["bbox"]
                dr.rectangle([x0 * k, y0 * k, x1 * k, y1 * k], fill="black")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/api/trace/{claim}")
def trace(claim: str):
    from cfi.chunking import stats
    sys_.require(claim)
    return {"trace": sys_.traces.get(claim, []), "chunk_stats": stats(sys_.index[claim].chunks),
            "doc_types": Counter(p.doc_type for p in sys_.pages[claim])}


@app.get("/api/highlights/{claim}")
def highlights(claim: str):
    """Pages worth inspecting in the developer view, found from the parsed file (not hard-coded)."""
    sys_.require(claim)
    pages, out = sys_.pages[claim], []
    dol = sys_.dol.get(claim)

    def first(label, test):
        p = next((p for p in pages if test(p)), None)
        if p and p.page not in [x["page"] for x in out]:
            out.append({"page": p.page, "label": label})
    first("faxed scan (OCR)", lambda p: p.status == "ocr")
    first("MRI report", lambda p: "MRI" in p.title.upper())
    first("bill", lambda p: p.doc_type == "medical_bill")
    first("recorded statement", lambda p: p.doc_type == "recorded_statement")
    first("prior history", lambda p: dol and p.date and p.date < dol and p.doc_type == "medical_record")
    first("claim diary (SIU line)", lambda p: p.doc_type == "adjuster_notes" and "SIU" in p.text)
    first("demand letter", lambda p: p.doc_type == "demand_letter")
    first("copy in demand packet", lambda p: bool(p.duplicate_of))
    return out


@app.get("/api/rules")
def rule_catalog():
    return [{"id": r[0], "category": r[1], "name": r[2], "description": r[3]} for r in rules.RULES]


@app.get("/api/findings/{claim}")
def findings(claim: str, role: Role = "adjuster"):
    sys_.require(claim)
    return rules.visible(sys_.findings.get(claim, []), role)


# ---------------------------------------------------------------- uploads and jobs
@app.post("/api/upload")
async def upload(file: UploadFile = File(...), claim: str = Form(..., max_length=64), date_of_loss: str = Form(""),
                 policy: str = Form("", max_length=64)):
    claim = re.sub(r"[^A-Za-z0-9\-]", "", claim) or "CLM-UPLOAD"
    if date_of_loss and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_of_loss):
        raise HTTPException(422, "date_of_loss must be YYYY-MM-DD")
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    head = await file.read(5)
    if head != b"%PDF-":
        raise HTTPException(415, "Only PDF files are accepted")
    dest = UPLOADS / f"{claim}.pdf"
    tmp = dest.with_suffix(".part")
    size = len(head)
    try:
        with open(tmp, "wb") as f:
            f.write(head)
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB")
                f.write(chunk)
        tmp.replace(dest)                     # only a complete file ever appears under the real name
    finally:
        tmp.unlink(missing_ok=True)
    log.info("upload received", extra=logs.kv(claim=claim, bytes=size))
    return sys_.submit(dest, claim, {"date_of_loss": date_of_loss, "policy": policy})


@app.post("/api/run_sample/{claim}")
def run_sample(claim: str):
    src = DATA / "claims" / f"{claim}.pdf"
    if not src.exists():
        raise HTTPException(404)
    return sys_.submit(src, claim)


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in sys_.jobs:
        raise HTTPException(404, "Unknown job")
    return sys_.jobs[job_id]


@app.get("/api/source/{claim}")
def source(claim: str):
    sys_.require(claim)
    src = next((f for f in (DATA / "claims" / f"{claim}.pdf", UPLOADS / f"{claim}.pdf") if f.exists()), None)
    if src is None:
        raise HTTPException(404, "Source PDF not found")
    return FileResponse(src, filename=src.name)


# ---------------------------------------------------------------- services
@app.post("/api/ask")
def ask(a: Ask):
    res = sys_.ask(a.claim, a.q, a.role, debug=a.debug)
    for e in res["evidence"]:
        e["text"] = rules.mask(e["text"])
    for c in res.get("retrieval", {}).get("fused", []):
        c["text"], c["full_text"] = rules.mask(c["text"]), rules.mask(c["full_text"])
    return res


@app.post("/api/factcheck")
def factcheck(c: Check):
    return sys_.fact_check(c.claim, c.sentence, c.page, c.role)


@app.get("/api/summary/{claim}")
def summary(claim: str, role: Role = "adjuster"):
    return sys_.summary(claim, role)


@app.post("/api/policy")
def policy(p: Pol):
    return sys_.policy(p.claim, p.topic, p.role)


@app.post("/api/decision")
def decision(d: Decision):
    if not d.note.strip():
        raise HTTPException(400, "A decision needs the adjuster's reason.")
    sys_.log("K. Brennan", d.role, f"decision:{d.action}", d.note, [])
    return {"recorded": True}


@app.get("/api/fraud")
def fraud(role: Role = "adjuster"):
    return sys_.fraud(role)


@app.get("/api/eval")
def run_eval():
    return evaluate.run(sys_)


@app.get("/api/retrieval_eval")
def retrieval_eval_results():
    f = DATA / "retrieval_eval.json"
    out = json.loads(f.read_text()) if f.exists() else retrieval_eval.evaluate(sys_)
    links = DATA / "langfuse_runs.json"
    out["langfuse"] = json.loads(links.read_text()) if links.exists() else {}
    out["ground_truth"] = json.loads((DATA / "retrieval_gt.json").read_text())["items"]
    return out


@app.post("/api/retrieval_eval/run")
def retrieval_eval_run():
    retrieval_eval.evaluate(sys_)
    return retrieval_eval_results()


@app.get("/api/observability")
def obs_status():
    return observability.status()


@app.get("/api/audit")
def audit():
    return list(reversed(sys_.audit[-80:]))
