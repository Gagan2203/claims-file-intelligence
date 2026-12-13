"""Components 4 + 6 - Cited answers and verification.

Answers are extractive: every sentence shown is a line from a chunk, with
[page] attached. An LLM can replace the line picker later; the verifier and
the exhaustive "was there ever" scan stay in front of it either way.
"""
import re
import time

from .ingest import MEDICAL_TYPES, body_text
from . import query_layer as ql
from .observability import span
from .search import BODY, STOP, SYNONYMS, allowed, expand, tokens

EXISTENCE_RX = re.compile(r"\b(any|ever|prior|previous|history|pre-existing|before)\b", re.I)
NEGATION_RX = re.compile(r"\b(no|not|never|none|denies|denied|without)\b", re.I)
NUM_RX = re.compile(r"\$?\d[\d,]*(?:\.\d+)?|\d{2}/\d{2}/\d{4}|[A-Z]\d{1,2}-[A-Z]\d")
INJURY_RX = re.compile(r"injur|accident|collision|strain|sprain|pain|\bdisc\b|fractur|lumbar|cervical|\bback\b|\bneck\b|stiffness|radicul", re.I)
DENIAL_RX = re.compile(r"(prior|previous|before|history|never had|no history).{0,40}(injur|back|neck|accident|problem|pain|episode)"
                       r"|(injur|back|neck|accident|problem|pain).{0,30}(before this|prior)", re.I)
RESULT_Q = re.compile(r"\b(show|showed|find|found|conclude|concluded|diagnos\w*|result|say|said|opinion)\b", re.I)
RESULT_SECTIONS = re.compile(r"^(Impression|Assessment|Diagnos[ei]s|Causation|Findings|Conclusion|Assessment and plan|Opinion)", re.I)
BOILER_RX = re.compile(r"^(Patient|Claim number|Policy number|MRN|Visit number|Therapist|Physician)", re.I)
CLAIM_DOCS = {"demand_letter", "attorney_letter"}          # advocacy, not evidence
# documents where "2022 ... lifting injury" reports history (an FNOL's "2017 Honda" is a vehicle, not history)
YEAR_EVIDENCE_DOCS = {"wage_loss", "ime_report", "adjuster_notes", "medical_record", "imaging", "other"}


def _line_score(line, base, terms, idf, wants_amount):
    lt = set(tokens(line))
    s = sum(idf.get(t, 1.0) * (1.0 if t in base else 0.5) for t in set(terms) if t in lt)
    label = line.split(":", 1)[0].lower() if ":" in line else ""
    if label and any(t in label for t in terms):
        s *= 2                                   # "Diagnosis: ..." answers a diagnosis question
    if line.strip().isupper():
        s *= 0.3                                 # titles name the document, they do not answer
    elif len(line.split()) <= 6 and not re.search(r"\d", line):
        s *= 0.35                                # provider names and labels rarely answer either
    if wants_amount and "$" in line:
        s *= 2
    return s


def _coverage(text, base, idf=None):
    """Share of the question's own words (or their synonyms) found in the text, weighted by rarity:
    'lien' matters more than 'health'."""
    pt = set(tokens(text))
    w = {t: (idf or {}).get(t, 3.0) for t in base}
    hit = sum(w[t] for t in base if t in pt or pt & set(SYNONYMS.get(t, [])))
    return hit / max(1e-9, sum(w.values()))


def _evidence(page_no, doc_type, line, verified=True, when=None):
    return {"page": page_no, "doc_type": doc_type, "text": line.strip(), "verified": verified,
            "date": when.isoformat() if when else None}


# ---------------------------------------------------------------- verification
def verify(sentence, page_text):
    """Is `sentence` supported by `page_text`? Numbers/dates must match exactly;
    most content words must appear on the page."""
    nums = NUM_RX.findall(sentence)
    missing_nums = [n for n in nums if n not in page_text]
    words = [t for t in tokens(sentence) if t not in STOP and len(t) > 2]
    page_tokens = set(tokens(page_text))
    overlap = sum(1 for w in words if w in page_tokens) / max(1, len(words))
    ok = not missing_nums and overlap >= 0.6
    return {"supported": ok, "word_overlap": round(overlap, 2), "missing_numbers": missing_nums}


# ---------------------------------------------------------------- answering
RERANK = "auto"            # NVIDIA hosted reranker with a key, else BAAI/bge-reranker-base on this machine


def answer(index, query, role, date_of_loss=None, debug=False, rerank=RERANK, query_layer=True):
    t0 = time.perf_counter()
    base, terms = expand(query)
    out = {"query": query, "role": role, "mode": "search", "evidence": [], "conflicts": [],
           "unreadable_pages": [p.page for p in index.pages_all if p.status == "needs_review"]}
    page_of = {p.page: p for p in index.pages_all}
    pre = ql.prepare(query, index, role) if query_layer else None
    out["query_layer"] = pre
    if pre and pre["blocked"]:
        out.update(mode="blocked", headline=f"Not searched: {pre['block_reason']}", pages_searched=0,
                   latency_ms=round((time.perf_counter() - t0) * 1000))
        return out
    exp = pre["expansion"] if pre else None
    alt = [t for x in (exp or {}).get("rewrites", []) + (exp or {}).get("keywords", []) for t in expand(x)[0]] if exp and exp["needed"] else []
    terms = terms + [t for t in alt if t not in terms]      # expansion words can also select the answer line

    if EXISTENCE_RX.search(query) and date_of_loss and {"prior", "previous", "history", "pre-existing", "before"} & set(base):
        with span("exhaustive_prior_scan", input={"date_of_loss": str(date_of_loss), "focus": base}) as sp:
            out.update(exhaustive_prior(index, role, date_of_loss, focus=base))
            sp.update(output={"pages_searched": out["pages_searched"], "evidence_pages": out["evidence_pages"],
                              "conflicts": len(out["conflicts"])})
    else:
        res = index.search(query, role, k=12, debug=debug, expansion=exp, rerank=rerank)
        hits, searched = res[0], res[1]
        if debug:
            out["retrieval"] = res[2]
        out["pages_searched"] = len({c.page for c in index.chunks if allowed(c, role) and not c.duplicate_of})
        with span("relevance_threshold", input={"min_coverage": 0.4, "hits": len(hits)}) as sp:
            cov = lambda c: max(_coverage(body_text(page_of[c.page]), base, index.idf),
                                _coverage(body_text(page_of[c.page]), alt, index.idf) if alt else 0)
            kept = [(c, s) for c, s in hits if cov(c) >= 0.4]
            sp.update(output={"kept_pages": [c.page for c, _ in kept],
                              "dropped_pages": [c.page for c, s in hits if (c, s) not in kept]})
        # widen each kept hit to its whole page: the answer often sits in the next section ("Impression")
        seen_ids, widened = set(), []
        for c, s in kept:
            for sib in [c] + [x for x in index.chunks if x.page == c.page and x is not c and allowed(x, role)]:
                if sib.id not in seen_ids:
                    seen_ids.add(sib.id)
                    widened.append((sib, s))
        kept = widened
        if debug:
            out["retrieval"]["threshold"] = [{"chunk": c.id, "page": c.page, "kept": c.id in seen_ids,
                                              "coverage": round(cov(c), 2)} for c, s in hits]
        wants_amount = bool(re.search(r"how much|total|cost|amount|\bvalue\b|worth|price|paid", query, re.I))
        lines = []
        letterhead = {ln for c in index.chunks if c.page in {x.page for x, _ in kept}
                      and c.id.endswith(":0") for ln in c.text.split("\n")[:2]}
        page_rank = {}
        for c, _ in kept:
            page_rank.setdefault(c.page, len(page_rank))    # a page's rank = its best hit's, shared by its sibling chunks
        for c, s in kept:
            rank = page_rank[c.page]
            # the question names this document ("MRI", "ER", "IME") - judged on the page title, word by word
            tt = set(tokens(page_of[c.page].title))
            named = [t for t in base if not RESULT_Q.match(t)]
            exact = any(t in tt for t in named)
            on_topic = exact or any(tt & set(tokens(" ".join(SYNONYMS.get(t, [])))) for t in named)
            # the question's own word in the title ("MRI") outranks a synonym match (an "Imaging" section heading)
            topic_boost = 2.5 if exact else 1.6 if on_topic else 1
            for ln in c.text.split("\n"):
                if BOILER_RX.match(ln.strip()) and not set(base) & set(tokens(ln)):
                    continue
                if len(ln.split()) <= 3 and not re.search(r"[\d$]", ln):
                    continue                             # a heading names the topic; the line under it answers
                sc = _line_score(ln, base, terms, index.idf, wants_amount)
                if sc == 0 and c.section != page_of[c.page].title:
                    sc = 0.8 * _line_score(c.section, base, terms, index.idf, False)   # a line under "Impression" answers "what did the MRI show"
                if wants_amount and "$" not in ln:
                    sc *= 0.4
                if on_topic and RESULT_Q.search(query) and RESULT_SECTIONS.match(c.section) and ln != c.section:
                    # "what did the MRI show" -> the MRI's Impression section (the conclusion beats raw findings)
                    sc = max(sc, 3.0) * (1.2 if c.section.lower().startswith("finding") else 2)
                if ln in letterhead:
                    sc *= 0.3                            # page title and provider line name the page, not the answer
                if sc > 0:
                    lines.append((sc * (1 + 0.1 * max(0, 12 - rank)) * topic_boost, c, ln))
        lines.sort(key=lambda x: -x[0])
        seen = set()
        for sc, c, ln in lines:
            key = ln.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            if re.match(r"^Q\d+", ln.strip()):                 # a transcript question: show the answer with it
                nxt = c.text.split("\n")
                i = nxt.index(ln) if ln in nxt else -1
                if 0 <= i < len(nxt) - 1:
                    ln = f"{ln} {nxt[i + 1]}"
            v = verify(ln, page_of[c.page].text)
            out["evidence"].append(_evidence(c.page, c.doc_type, ln, v["supported"], page_of[c.page].date))
            if len(out["evidence"]) == 3:
                break
        out["headline"] = (out["evidence"][0]["text"] if out["evidence"] else
                           f"Not found in the {out['pages_searched']} pages searched.")
        with span("answer_selection_and_verification", input={"candidate_lines": len(lines)},
                  output=[{"page": e["page"], "verified": e["verified"], "text": e["text"][:160]} for e in out["evidence"]]):
            pass
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def page_sentences(p):
    """Readable units of a page: table/form rows stay whole, wrapped paragraphs are re-joined and split into sentences."""
    out = []
    for b in p.blocks:
        if b.get("chrome"):
            continue
        lines = [x.strip() for x in b["text"].split("\n") if x.strip()]
        if len(lines) >= 2 and all(len(x.split()) <= 9 for x in lines):
            out.append(" | ".join(lines))
            continue
        if len(lines) > 1 and all(len(x.split()) > 6 for x in lines[:-1]):
            lines = [" ".join(lines)]                    # one wrapped paragraph
        for ln in lines:
            ln = re.sub(r"\b(Mr|Mrs|Ms|Dr|St|No)\.", r"\1<dot>", ln)      # titles are not sentence ends
            out += [x.strip().replace("<dot>", ".") for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", ln) if x.strip()]
    return out


def _relevance(line, focus):
    """How well an evidence line matches the body part asked about ('back' also matches 'lumbar')."""
    low = line.lower()
    want = [t for t in focus if t in BODY]
    if not want:
        return 1
    return sum(1 for t in want for w in [t] + BODY[t] if w in low)


def exhaustive_prior(index, role, dol, focus=()):
    """Scan EVERY readable page the role may see. Two kinds of evidence:
    medical records dated before the loss, and any page that reports an earlier
    injury or claim (prior-claims report, employer, intake form). No top-k cut-off."""
    evidence, statements, searched = [], [], 0
    for p in index.pages_all:
        if not p.text or not allowed(p, role) or p.duplicate_of:
            continue
        searched += 1
        text = body_text(p)
        lines = page_sentences(p) if p.blocks else [ln.strip() for ln in text.split("\n") if ln.strip()]
        if p.date and p.date < dol and p.doc_type in MEDICAL_TYPES:
            hits = [ln for ln in lines if INJURY_RX.search(ln) and not BOILER_RX.match(ln) and not ln.isupper()]
            hits.sort(key=lambda ln: not re.match(r"(Assessment|Diagnos|Impression|History|Chief complaint)", ln, re.I))
            for ln in hits[:2]:
                evidence.append(_evidence(p.page, p.doc_type, ln, True, p.date))
        elif p.doc_type == "prior_claims_report" and INJURY_RX.search(text):
            for blk in p.blocks:
                row = " | ".join(x for x in blk["text"].split("\n") if x.strip())
                yrs = [int(y) for y in re.findall(r"\b(20[0-2]\d)\b", row)]
                if yrs and min(yrs) < dol.year and INJURY_RX.search(row):
                    evidence.append(_evidence(p.page, p.doc_type, row, True))
        elif p.doc_type in YEAR_EVIDENCE_DOCS:
            for ln in lines:
                yrs = [int(y) for y in re.findall(r"\b(20[0-2]\d)\b", ln)]
                if yrs and min(yrs) < dol.year and INJURY_RX.search(ln) and not NEGATION_RX.search(ln) \
                        and re.search(r"injur|claim|compensation|strain|lifting|pain before|work", ln, re.I):
                    evidence.append(_evidence(p.page, p.doc_type, ln, True))
        for ln in lines:
            if DENIAL_RX.search(ln) and NEGATION_RX.search(ln):
                statements.append(_evidence(p.page, p.doc_type, ln, True, p.date))
    for e in evidence:
        e["relevance"] = _relevance(e["text"], focus)
    evidence.sort(key=lambda e: (-min(e["relevance"], 1), e["page"]))
    if any(e["relevance"] for e in evidence):
        evidence = [e for e in evidence if e["relevance"]] + [e for e in evidence if not e["relevance"]][:3]
    pages = sorted({e["page"] for e in evidence if e["relevance"]})
    res = {"mode": "exhaustive", "pages_searched": searched, "evidence": evidence[:16], "evidence_pages": pages,
           "other_prior_pages": sorted({e["page"] for e in evidence if not e["relevance"]})}
    want = [t for t in focus if t in BODY]
    part = f" to the {' or '.join(want)}" if want else ""
    if pages:
        res["headline"] = (f"Yes. {len(pages)} page(s) show an injury{part} or claim before the date of loss "
                           f"({dol:%m/%d/%Y}).")
        res["conflicts"] = [{"statement": s, "contradicted_by": pages[:8]} for s in statements]
    else:
        others = res["other_prior_pages"]
        res["headline"] = (f"No earlier injury{part} found in the {searched} pages searched."
                           + (f" Other earlier conditions appear on {len(others)} page(s)." if others else ""))
        res["conflicts"] = []
    return res


# kept for older imports
_exhaustive_prior = exhaustive_prior


def fact_check(index, sentence, cited_page, role, date_of_loss=None):
    """Check a summary sentence: is it supported by its cited page, and does
    anything else in the file contradict it?"""
    page = next((p for p in index.pages_all if p.page == cited_page), None)
    res = {"sentence": sentence, "cited_page": cited_page}
    if page is None or not allowed(page, role):
        res.update(verdict="cited page not available", support=None)
        return res
    res["support"] = verify(sentence, page.text)
    res["contradictions"] = []
    if NEGATION_RX.search(sentence) and re.search(r"prior|previous|history|before", sentence, re.I):
        res["contradictions"] = exhaustive_prior(index, role, date_of_loss)["evidence"]
    if res["contradictions"]:
        res["verdict"] = "contradicted elsewhere in the file"
    elif res["support"]["supported"]:
        res["verdict"] = "supported"
    else:
        res["verdict"] = "not supported by the cited page"
    return res
