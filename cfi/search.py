"""Components 2 + 3 - Access control and hybrid retrieval over chunks.

Access rules are applied BEFORE ranking: a chunk a role may not see is never
scored, so it can never reach an answer. Three rankers are fused with
Reciprocal Rank Fusion (RRF): BM25 (exact words), TF-IDF (phrases) and
sentence embeddings (meaning).
"""
import math
import os
import re
import time
from contextlib import nullcontext
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import logs
from .chunking import chunk_pages
from .observability import span

log = logs.get("cfi.search")

# ---------------------------------------------------------------- access
ROLE_DENY = {
    "adjuster": {"siu", "privileged"},
    "siu": {"privileged"},
    "legal": {"siu"},
}


def allowed(item, role):
    return not (item.tags & ROLE_DENY[role])


# ---------------------------------------------------------------- query expansion
SYNONYMS = {
    "prior": ["previous", "pre-existing", "history", "earlier"],
    "injury": ["injuries", "sprain", "strain", "bulge", "protrusion", "pain", "diagnosis", "assessment"],
    "injuries": ["injury", "sprain", "strain", "bulge", "protrusion", "pain", "diagnosis", "assessment"],
    "accident": ["collision", "crash"],
    "diagnosis": ["assessment", "impression", "diagnosed"],
    "attorney": ["law", "esq", "representation", "represents", "counsel"],
    "represents": ["representation", "attorney", "law"],
    "billed": ["amount", "bill", "charge"],
    "cost": ["amount", "billed", "total", "charge"],
    "total": ["amount", "estimate"],
    "cited": ["citation", "following", "statute"],
    "mri": ["imaging", "findings", "impression"],
    "damage": ["hail", "dent", "loss"],
    "caused": ["description", "cause"],
    "demand": ["limits", "offer", "deadline"],
    "deadline": ["days", "receipt", "open"],
    "wages": ["wage", "salary", "lost"],
    "lost": ["wages", "missed"],
    "ime": ["independent", "examination", "kline"],
    "surgery": ["microdiscectomy", "surgical"],
    "epidural": ["esi", "64483", "injection"],
    "injections": ["esi", "64483", "epidural"],
    "therapy": ["97110", "97140", "97112", "pt"],
    "valuation": ["value", "verdict", "assessment"],
    "causation": ["caused", "aggravation"],
    "medications": ["medication", "drug", "prescription", "naproxen", "cyclobenzaprine", "gabapentin", "lidocaine"],
    "prescribed": ["prescriber", "prescription", "fill"],
    "lien": ["subrogation", "recovery", "paid"],
    "job": ["position", "work", "employer", "occupation"],
    "restriction": ["duty", "work", "status"],
    "seatbelt": ["belt", "restrained"],
    "er": ["emergency", "department", "ed"],
    "diagnose": ["diagnosis", "diagnoses", "assessment", "impression"],
}
BODY = {"back": ["lumbar", "low back", "spine", "l4", "l5", "lifting"], "neck": ["cervical", "c5", "c6"],
        "shoulder": ["shoulder", "ac joint"], "ankle": ["ankle"], "knee": ["knee"]}
STOP = set("""a an the of to and or is was were be been did does do what which who whom how
why when where any for in on at by from with this that these those claimant's claimants claimant
has have had there it its as are much many show shows claim he she his her him s""".split())


def _stem(w):
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") and w.isalpha() else w


def tokens(text):
    return [_stem(w) for w in re.findall(r"[a-z0-9][a-z0-9\-\.,$]*[a-z0-9]|[a-z0-9]", text.lower())]


def expand(query):
    base = [t for t in tokens(query) if t not in STOP]
    out = list(base)
    for t in base:
        out += [_stem(w) for w in SYNONYMS.get(t, [])]
    return base, out


# ---------------------------------------------------------------- embeddings
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the model is cached locally; never call out
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_model = None
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def embedder():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(EMBED_MODEL)
        except Exception:      # model not available: fall back to keyword rankers only
            log.warning("embedding model unavailable, keyword search only", extra=logs.kv(model=EMBED_MODEL), exc_info=True)
            _model = False
    return _model


_ce = {}
VARIANT_WEIGHT = 0.5         # weight of each LLM-expanded search relative to the question as asked
RERANK_DEPTH = 10            # re-score the top 10 fused chunks ...
RERANK_WEIGHT = 0.5          # ... and blend the reranker's order in at half weight (tested: replacing the order hurts)
RERANKERS = {"minilm": "cross-encoder/ms-marco-MiniLM-L12-v2", "bge": "BAAI/bge-reranker-base"}
RERANK_MODEL = RERANKERS["minilm"]


def cross_encoder(name="minilm"):
    if name not in _ce:
        try:
            from huggingface_hub import snapshot_download
            from sentence_transformers import CrossEncoder
            path = snapshot_download(RERANKERS[name], local_files_only=True)     # cached copy; never call out
            _ce[name] = CrossEncoder(path, max_length=512)
        except Exception:
            log.warning("reranker unavailable", extra=logs.kv(model=RERANKERS[name]), exc_info=True)
            _ce[name] = False
    return _ce[name]


def embed(texts):
    m = embedder()
    if not m or not texts:
        return None
    return m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


# ---------------------------------------------------------------- index
class Index:
    def __init__(self, pages, chunks=None, vectors=None, use_vectors=True):
        self.pages_all = pages
        self.pages = [p for p in pages if p.text]
        self.chunks = chunks if chunks is not None else chunk_pages(pages)
        self.docs = [Counter(tokens(c.text)) for c in self.chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.lens.mean() if len(self.lens) else 1.0
        df = Counter(t for d in self.docs for t in d)
        n = max(1, len(self.docs))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.tfidf.fit_transform([c.text for c in self.chunks])
        if vectors is None and use_vectors:
            vectors = embed([c.section + ". " + c.text for c in self.chunks])
        self.vectors = vectors

    def bm25(self, terms, mask, k1=1.4, b=0.75):
        s = np.zeros(len(self.chunks))
        for i, d in enumerate(self.docs):
            if not mask[i]:
                continue
            for t in terms:
                f = d.get(t)
                if f:
                    s[i] += self.idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.lens[i] / self.avg))
        return s

    def _scores(self, query, terms, mask, rankers, trace=False):
        scores = {}
        for name in rankers:
            with (span(f"retrieve.{name}", as_type="retriever", input=" ".join(terms) if name != "vector" else query)
                  if trace else nullcontext()) as sp:
                if name == "bm25":
                    scores[name] = self.bm25(terms, mask)
                elif name == "tfidf":
                    scores[name] = (self.matrix @ self.tfidf.transform([" ".join(terms)]).T).toarray().ravel() * mask
                elif name == "vector" and self.vectors is not None and embedder():
                    v = self.vectors @ embed([query])[0]
                    scores[name] = np.where(mask, np.maximum(v, 0), 0)
                else:
                    continue
                if sp is not None:
                    order = [i for i in np.argsort(-scores[name])[:5] if scores[name][i] > 0]
                    sp.update(output=[{"page": self.chunks[i].page, "score": round(float(scores[name][i]), 3),
                                       "text": self.chunks[i].text[:120]} for i in order])
        return scores

    def rank(self, query, role, rankers=("bm25", "tfidf", "vector"), use_expansion=True, rerank=False,
             include_duplicates=False, top=200, expansion=None):
        """Rank chunks for a query. Returns (ordered chunk indices, per-ranker scores, fused scores, info).
        expansion: output of query_layer.expand_query (LLM rewrites + keywords), used only when it was needed.
        rerank: False, "auto" (NVIDIA hosted with a key, else local bge), "nvidia", "bge" or True/"minilm".
        Every stage is a Langfuse span when tracing is on."""
        base, terms = expand(query)
        if not use_expansion:
            terms = list(base)
        # LLM expansion runs as extra searches (each rewrite, and the keywords together) whose rankings are
        # fused at a lower weight, so a poor rewrite can add pages but cannot push the question's own hits down
        variants = []
        if expansion and expansion.get("needed"):
            variants = [x for x in expansion.get("rewrites", []) if x.strip()]
            if expansion.get("keywords"):
                variants.append(" ".join(expansion["keywords"]))
        mask = np.array([allowed(c, role) and (include_duplicates or c.duplicate_of is None) for c in self.chunks])
        info = {"base_terms": base, "expanded_terms": terms, "variants": variants, "candidates": int(mask.sum()),
                "blocked_by_role": int(sum(1 for c in self.chunks if not allowed(c, role))),
                "duplicates_skipped": int(sum(1 for c in self.chunks if c.duplicate_of))}
        with span("access_filter", input={"role": role}, output={k: info[k] for k in ("candidates", "blocked_by_role", "duplicates_skipped")}):
            pass
        with span("query_expansion.terms", input=query, output={"base": base, "expanded": terms, "variants": variants}):
            pass
        scores = self._scores(query, terms, mask, rankers, trace=True)
        fused = np.zeros(len(self.chunks))
        ranks = {}
        with span("fusion.rrf", input={"rankers": list(scores), "k": 60, "variants": len(variants),
                                       "variant_weight": VARIANT_WEIGHT}) as sp:
            runs = [(1.0, scores, True)] + [(VARIANT_WEIGHT, self._scores(v, [t for t in expand(v)[1] if t not in STOP], mask, rankers), False)
                                            for v in variants]
            for w, sc_set, own in runs:
                for name, sc in sc_set.items():
                    order = [i for i in np.argsort(-sc)[:top] if sc[i] > 0]
                    if own:
                        ranks[name] = order
                    for r, i in enumerate(order):
                        fused[i] += w / (60 + r)
            ordered = [i for i in np.argsort(-fused)[:top] if fused[i] > 0]
            sp.update(output=[{"page": self.chunks[i].page, "rrf": round(float(fused[i]), 4)} for i in ordered[:8]])
        info["rerank"] = None
        if rerank and ordered:
            head = ordered[:RERANK_DEPTH]
            passages = [self.chunks[i].section + ". " + self.chunks[i].text for i in head]
            with span("rerank", as_type="retriever", input={"query": query, "candidates": len(head), "mode": rerank}) as sp:
                rr, meta = (None, {"model": None})
                if rerank in ("auto", "nvidia"):
                    from . import llm
                    if rerank == "nvidia" or llm.available():
                        rr, meta = llm.rerank(query, passages)
                local = "minilm" if rerank in (True, "minilm") else "bge"
                if rr is None and cross_encoder(local):
                    t0 = time.perf_counter()
                    rr = [float(x) for x in cross_encoder(local).predict([(query, p) for p in passages], batch_size=16)]
                    meta = {"model": RERANKERS[local], "ms": round((time.perf_counter() - t0) * 1000),
                            "fallback": rerank == "nvidia", "error": meta.get("error")}
                if rr is not None:
                    pre = {i: n for n, i in enumerate(head, 1)}
                    by_rr = {i: r for r, (_, i) in enumerate(sorted(zip(rr, head), key=lambda x: -x[0]))}
                    blended = {i: 1 / (60 + pre[i] - 1) + RERANK_WEIGHT / (60 + by_rr[i]) for i in head}
                    head = sorted(head, key=lambda i: -blended[i])
                    ordered = head + ordered[RERANK_DEPTH:]
                    info["rerank"] = {**meta, "depth": len(head), "weight": RERANK_WEIGHT, "scores": {i: s for s, i in zip(rr, [*pre])},
                                      "before": pre}
                sp.update(output={"model": meta.get("model"), "top": [self.chunks[i].page for i in ordered[:8]]})
        info["ranks"] = ranks
        return ordered, scores, fused, info

    def search(self, query, role, k=8, include_duplicates=False, debug=False, expansion=None, rerank=False):
        ordered, scores, fused, info = self.rank(query, role, include_duplicates=include_duplicates,
                                                 expansion=expansion, rerank=rerank)
        top = ordered[:k]
        hits = [(self.chunks[i], float(fused[i])) for i in top]
        if not debug:
            return hits, info["candidates"]
        ranks = info.pop("ranks")
        dbg = dict(info)
        dbg["rankers"] = {name: [{"chunk": self.chunks[i].id, "page": self.chunks[i].page,
                                  "score": round(float(scores[name][i]), 3),
                                  "text": self.chunks[i].text[:110]} for i in order[:5]] for name, order in ranks.items()}
        dbg["fused"] = [{"chunk": self.chunks[i].id, "page": self.chunks[i].page, "rrf": round(float(fused[i]), 4),
                         "in": [n for n, o in ranks.items() if i in o], "text": self.chunks[i].text[:110],
                         "section": self.chunks[i].section, "full_text": self.chunks[i].text,
                         "ranker_rank": {n: list(o).index(i) + 1 for n, o in ranks.items() if i in o},
                         "ranker_score": {n: round(float(sc[i]), 3) for n, sc in scores.items()},
                         "rerank_score": round(info["rerank"]["scores"][i], 3) if info["rerank"] and i in info["rerank"]["scores"] else None,
                         "rank_before_rerank": info["rerank"]["before"].get(i) if info["rerank"] else None} for i in top]
        if info["rerank"]:
            dbg["rerank"] = {k: v for k, v in info["rerank"].items() if k not in ("scores", "before")}
        return hits, info["candidates"], dbg
