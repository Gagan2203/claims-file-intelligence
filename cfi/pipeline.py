"""Wires the components together, runs uploads as traced jobs, keeps the audit trail."""
import hashlib
import json
import pickle
import re
import threading
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

from . import chunking, forgery, fraud, ingest, logs, policy, qa, rules, summary
from .observability import span, trace, trace_url
from .search import Index, embedder

DATA = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA / "cache"

log = logs.get("cfi.pipeline")
audit_log = logs.get("cfi.audit")
DEADLINE_Q = re.compile(r"deadline|respond by|expire|time.limited", re.I)


class ClaimNotFound(KeyError):
    def __init__(self, claim):
        super().__init__(claim)
        self.claim = claim


STEPS = [("extract", "Extract text + OCR"), ("classify", "Classify + split into documents"), ("dedupe", "Find duplicates"),
         ("tag", "Tag sensitive content"), ("chunk", "Chunk"), ("index", "Embed + index"), ("rules", "Apply business rules")]


class System:
    def __init__(self, data=DATA, use_cache=True):
        self.data = data
        self.lib = json.loads((data / "policies.json").read_text())
        self.pages, self.index, self.ingest_reports, self.findings, self.traces = {}, {}, {}, {}, {}
        self.jobs, self.audit = {}, []
        CACHE.mkdir(exist_ok=True)
        for pdf in sorted((data / "claims").glob("*.pdf")):
            try:
                self.load(pdf, pdf.stem, use_cache=use_cache)
            except Exception:                      # one bad file must not take the other claims down
                log.exception("claim failed to load", extra=logs.kv(claim=pdf.stem))
        self.closed = fraud.load(data / "closed_claims.csv")

    def require(self, claim):
        if claim not in self.index:
            raise ClaimNotFound(claim)

    @property
    def dol(self):
        return {c["claim"]: date.fromisoformat(c["date_of_loss"]) for c in self.lib["claims"]}

    # ---------------------------------------------------------------- processing
    def process(self, pdf, claim, on_step=None):
        """Run every pipeline step on one PDF and return (pages, index, findings, trace)."""
        log = []

        def step(name, seconds, summary_):
            label = dict(STEPS)[name]
            log.append({"step": name, "label": label, "seconds": seconds, "summary": summary_})
            if on_step:
                on_step(log)

        with trace("ingest", input={"claim": claim, "file": Path(pdf).name}, session_id=claim, tags=["ingest"]) as t:
            result = self._process(pdf, claim, step, trace_list=log)
            t.update(output={s["step"]: s["seconds"] for s in log})
        return result

    def _process(self, pdf, claim, record, trace_list):
        def step(name, seconds, summary_):
            with span(f"step.{name}", input={"step": name}, output=summary_, metadata={"seconds": seconds}):
                pass
            record(name, seconds, summary_)
        trace = trace_list
        pages = ingest.ingest(pdf, claim, trace=step)
        t = time.perf_counter()
        chunks = chunking.chunk_pages(pages)
        step("chunk", round(time.perf_counter() - t, 2), chunking.stats(chunks))
        t = time.perf_counter()
        idx = Index(pages, chunks)
        step("index", round(time.perf_counter() - t, 2),
             {"chunks_indexed": len(chunks), "vocabulary": len(idx.idf),
              "embedding_model": "all-MiniLM-L6-v2 (384 dims)" if idx.vectors is not None else "unavailable - keyword only",
              "rankers": ["bm25", "tfidf"] + (["vector"] if idx.vectors is not None else [])})
        t = time.perf_counter()
        found = rules.run(pages, claim, self.lib)
        step("rules", round(time.perf_counter() - t, 2),
             {"rules_checked": len(rules.RULES), "findings": len(found),
              "by_severity": {s: sum(1 for x in found if x["severity"] == s) for s in ("critical", "warning", "restricted", "info")}})
        return pages, idx, found, trace

    def register(self, claim, pages, idx, found, trace):
        self.pages[claim], self.index[claim], self.findings[claim], self.traces[claim] = pages, idx, found, trace
        rep = ingest.report(pages)
        rep["seconds"] = round(sum(s["seconds"] for s in trace), 2)
        self.ingest_reports[claim] = rep

    def load(self, pdf, claim, use_cache=True):
        sha = hashlib.sha256(Path(pdf).read_bytes()).hexdigest()[:16]
        cp = CACHE / f"{claim}-{sha}.pkl"
        if use_cache and cp.exists():
            try:
                pages, chunks, vectors, found, trace = pickle.loads(cp.read_bytes())
                found = rules.run(pages, claim, self.lib)        # deadlines depend on today's date
                self.register(claim, pages, Index(pages, chunks, vectors=vectors), found, trace)
                log.debug("claim loaded from cache", extra=logs.kv(claim=claim, pages=len(pages)))
                return
            except Exception:
                log.warning("cache unreadable, re-processing", extra=logs.kv(claim=claim, cache=cp.name), exc_info=True)
        t = time.perf_counter()
        pages, idx, found, trace = self.process(pdf, claim)
        self._save_cache(cp, pages, idx, found, trace)
        self.register(claim, pages, idx, found, trace)
        log.info("claim processed", extra=logs.kv(claim=claim, pages=len(pages), seconds=round(time.perf_counter() - t, 1)))

    @staticmethod
    def _save_cache(cp, pages, idx, found, trace):
        try:
            tmp = cp.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps((pages, idx.chunks, idx.vectors, found, trace)))
            tmp.replace(cp)                                   # never leave a half-written cache file
        except OSError:
            log.warning("could not write cache", extra=logs.kv(cache=cp.name), exc_info=True)

    def submit(self, pdf, claim, meta=None):
        """Upload: register claim metadata, then process in the background with a live step trace."""
        if meta and meta.get("date_of_loss") and not any(c["claim"] == claim for c in self.lib["claims"]):
            self.lib["claims"].append({"claim": claim, "policy": meta.get("policy") or "", "date_of_loss": meta["date_of_loss"]})
        job = {"id": uuid.uuid4().hex[:8], "claim": claim, "file": Path(pdf).name, "status": "running",
               "started": time.time(), "steps": [], "total_steps": len(STEPS)}
        self.jobs[job["id"]] = job

        rid = logs.request_id.get()

        def work():
            logs.request_id.set(rid)
            log.info("job started", extra=logs.kv(job=job["id"], claim=claim))
            try:
                pages, idx, found, trace = self.process(pdf, claim, on_step=lambda tr: job.update(steps=list(tr)))
                self.register(claim, pages, idx, found, trace)
                sha = hashlib.sha256(Path(pdf).read_bytes()).hexdigest()[:16]
                self._save_cache(CACHE / f"{claim}-{sha}.pkl", pages, idx, found, trace)
                job.update(status="done", seconds=round(time.time() - job["started"], 1))
                log.info("job done", extra=logs.kv(job=job["id"], claim=claim, pages=len(pages), seconds=job["seconds"]))
            except Exception as e:      # surface the error in the UI; full trace goes to the log
                job.update(status="error", error=f"{type(e).__name__}: {e}")
                log.exception("job failed", extra=logs.kv(job=job["id"], claim=claim))
        threading.Thread(target=work, daemon=True, name=f"ingest-{job['id']}").start()
        self.log("system", "pipeline", "upload", f"{claim} {job['file']}", [])
        return job

    def log(self, user, role, action, detail, pages):
        """Audit trail: who did what, on which pages. Kept in memory for the UI and written to the audit logger."""
        entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "user": user,
                 "role": role, "action": action, "detail": detail, "pages_used": pages,
                 "engine": "cfi-prototype 0.3"}
        self.audit.append(entry)
        del self.audit[:-5000]                                # bounded: the logger is the durable record
        audit_log.info(action, extra=logs.kv(user=user, role=role, pages=len(pages)))

    # ---------------------------------------------------------------- services
    def ask(self, claim, q, role, user="demo", debug=False):
        self.require(claim)
        with trace("ask", input={"claim": claim, "question": q, "role": role}, user_id=f"{user}:{role}",
                   session_id=claim, tags=["ask", role], metadata={"claim": claim}) as t:
            res = self._ask(claim, q, role, debug)
            t.update(output={"headline": res["headline"], "mode": res["mode"],
                             "evidence": [{"page": e["page"], "text": e["text"][:160]} for e in res["evidence"]],
                             "conflicts": len(res.get("conflicts", []))},
                     metadata={"latency_ms": res["latency_ms"], "pages_searched": res.get("pages_searched")})
            ver = [e["verified"] for e in res["evidence"]]
            t.score_trace(name="citations_verified", value=(sum(ver) / len(ver)) if ver else 0.0)
            t.score_trace(name="answer_found", value=1.0 if res["evidence"] else 0.0)
            res["trace_url"] = trace_url()
        log.info("answered", extra=logs.kv(claim=claim, role=role, mode=res["mode"], evidence=len(res["evidence"]),
                                           ms=res.get("latency_ms")))
        return res

    def _ask(self, claim, q, role, debug=False):
        user = "demo"
        res = qa.answer(self.index[claim], q, role, self.dol.get(claim), debug=debug)
        if DEADLINE_Q.search(q):
            # a computed business-rule fact answers better than any single line
            for f in self.findings.get(claim, []):
                if f["rule"] == "CLM-01":
                    res["headline"] = f["message"]
                    res["evidence"].insert(0, {"page": f["pages"][0], "doc_type": "demand_letter", "verified": True,
                                               "date": None, "text": f"Rule CLM-01: received {f['detail']['received']} + "
                                               f"{f['detail']['days']} days = {f['detail']['deadline']}"})
                    res["rule"] = "CLM-01"
        self.log(user, role, "ask", q, sorted({e["page"] for e in res["evidence"]}))
        return res

    def fact_check(self, claim, sentence, page, role, user="demo"):
        self.require(claim)
        res = qa.fact_check(self.index[claim], sentence, page, role, self.dol.get(claim))
        self.log(user, role, "fact_check", sentence, [page])
        return res

    def summary(self, claim, role, user="demo"):
        self.require(claim)
        res = summary.summarize(self.pages[claim], self.index[claim], role, self.dol[claim])
        self.log(user, role, "summary", claim, [])
        return res

    def policy(self, claim, topic, role, user="demo"):
        res = policy.resolve(self.lib, claim, topic)
        self.log(user, role, "policy", topic, [])
        return res

    def fraud(self, role, user="demo"):
        if role != "siu":
            self.log(user, role, "fraud_denied", "", [])
            return {"error": "Fraud analytics is visible to the SIU role only."}
        current = {"claim": "CLM-2026-0731 (open)", "year": "2026", "claimant": "James Thompson",
                   "phone": "717-555-0199", "repair_shop": "Apex Collision Center",
                   "clinic": "Harbor Pain & Spine", "attorney": "Moreno Law Group", "paid": "0"}
        rings, _ = fraud.detect(self.closed, extra=current)
        photos = [forgery.check(p) for p in sorted((self.data / "photos").iterdir())]
        self.log(user, role, "fraud", "batch run", [])
        flagged = [r for r in rings if r["flagged"]]
        return {"rings": flagged, "clusters_below_threshold": len(rings) - len(flagged),
                "photos": photos, "claims_scanned": len(self.closed) + 1}


def warm():
    """Load the embedding model once (first call downloads/loads it)."""
    return bool(embedder())
