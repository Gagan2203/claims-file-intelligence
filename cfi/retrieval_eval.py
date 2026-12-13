"""Retrieval evaluation against the page-level ground truth (data/retrieval_gt.json).

Compares retriever configurations and two chunking strategies on
Precision@k, Recall@k, Hit@k (k = 1, 3, 5, 10), MRR and nDCG@10.

Run:  python -m cfi.retrieval_eval            (local only)
      python -m cfi.retrieval_eval --langfuse (also push dataset + experiment runs to Langfuse)
"""
import json
import math
import statistics
import sys
import time

from . import observability as ob
from . import query_layer
from .chunking import Chunk
from .ingest import body_text
from .pipeline import DATA, System
from .search import Index

KS = (1, 3, 5, 10)
DATASET = "claims-retrieval-gt"

# name, chunking, rankers, synonym expansion, rerank (False / "minilm" / "bge" / "auto"), LLM expansion
# (with LLM expansion the full query layer runs, guardrails included: a wrongly blocked question scores 0)
PRODUCTION = "guardrails + LLM expansion + hybrid + rerank"
CONFIGS = [
    ("bm25",                   "layout", ("bm25",),                   False, False),
    ("bm25 + expansion",       "layout", ("bm25",),                   True,  False),
    ("tfidf",                  "layout", ("tfidf",),                  True,  False),
    ("vector",                 "layout", ("vector",),                 True,  False),
    ("bm25 + tfidf",           "layout", ("bm25", "tfidf"),           True,  False),
    ("bm25 + vector",          "layout", ("bm25", "vector"),          True,  False),
    ("hybrid",                 "layout", ("bm25", "tfidf", "vector"), True,  False),
    ("hybrid + rerank",        "layout", ("bm25", "tfidf", "vector"), True,  "minilm"),
    ("hybrid + bge rerank",    "layout", ("bm25", "tfidf", "vector"), True,  "bge"),
    ("hybrid + LLM expansion", "layout", ("bm25", "tfidf", "vector"), True,  False, True),
    (PRODUCTION,               "layout", ("bm25", "tfidf", "vector"), True,  "auto", True),
    ("page chunks: bm25",      "page",   ("bm25",),                   True,  False),
    ("page chunks: vector",    "page",   ("vector",),                 True,  False),
    ("page chunks: hybrid",    "page",   ("bm25", "tfidf", "vector"), True,  False),
]


# ---------------------------------------------------------------- metrics
def metrics(ranked, relevant):
    rel = set(relevant)
    out = {}
    for k in KS:
        top = ranked[:k]
        hits = sum(1 for p in top if p in rel)
        out[f"P@{k}"] = hits / k
        out[f"R@{k}"] = hits / len(rel)
        out[f"Hit@{k}"] = 1.0 if hits else 0.0
    first = next((i for i, p in enumerate(ranked, 1) if p in rel), None)
    out["MRR"] = 1 / first if first else 0.0
    dcg = sum(1 / math.log2(i + 1) for i, p in enumerate(ranked[:10], 1) if p in rel)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), 10) + 1))
    out["nDCG@10"] = dcg / idcg
    out["first_relevant_rank"] = first
    return out


def page_index(pages, base_index):
    """Alternative chunking: one chunk per page (whole page body)."""
    chunks = [Chunk(f"{p.claim}:{p.page}:page", p.claim, p.page, p.doc_id, p.doc_type, p.title, body_text(p), [],
                    set(p.tags), p.duplicate_of, len(body_text(p).split())) for p in pages if p.text]
    return Index(pages, chunks)


def ranked_pages(index, item, cfg):
    name, _, rankers, use_exp, rerank = cfg[:5]
    llm_exp = None
    if len(cfg) > 5 and cfg[5]:
        pre = query_layer.prepare(item["question"], index, item["role"])
        if pre["blocked"]:
            return []
        llm_exp = pre["expansion"]
    ordered, _, _, _ = index.rank(item["question"], item["role"], rankers=rankers, use_expansion=use_exp, rerank=rerank,
                                  expansion=llm_exp)
    out = []
    for i in ordered:
        c = index.chunks[i]
        p = c.duplicate_of or c.page
        if p not in out:
            out.append(p)
        if len(out) == 10:
            break
    return out


def indexes(s, claims):
    return {c: {"layout": s.index[c], "page": page_index(s.pages[c], s.index[c])} for c in claims}


def evaluate(system=None, configs=CONFIGS, write=True):
    s = system or System()
    gt = json.loads((DATA / "retrieval_gt.json").read_text())
    claims = sorted({i["claim"] for i in gt["items"]})
    idx = indexes(s, claims)
    results = []
    for cfg in configs:
        rows, t0 = [], time.perf_counter()
        for item in gt["items"]:
            ranked = ranked_pages(idx[item["claim"]][cfg[1]], item, cfg)
            m = metrics(ranked, item["relevant_pages"])
            rows.append({"id": item["id"], "claim": item["claim"], "category": item["category"], "question": item["question"],
                         "relevant": item["relevant_pages"], "retrieved": ranked, **m})
        ms = (time.perf_counter() - t0) * 1000 / len(rows)
        keys = [k for k in rows[0] if k[:2] in ("P@", "R@", "Hi", "MR", "nD")]
        agg = {k: round(statistics.mean(r[k] for r in rows), 3) for k in keys}
        group = lambda field: {g: {k: round(statistics.mean(r[k] for r in rows if r[field] == g), 3) for k in ("P@5", "R@5", "Hit@5", "MRR")}
                               for g in sorted({r[field] for r in rows})}
        results.append({"config": cfg[0], "chunking": cfg[1], "rankers": list(cfg[2]), "expansion": cfg[3],
                        "rerank": cfg[4], "llm_expansion": len(cfg) > 5 and cfg[5], "production": cfg[0] == PRODUCTION, "ms_per_query": round(ms, 1), "metrics": agg, "by_category": group("category"),
                        "by_claim": group("claim"), "per_question": rows})
    # the best precision any retriever could reach: a question with 1 relevant page caps P@5 at 0.2
    ceiling = {f"P@{k}": round(statistics.mean(min(k, len(i["relevant_pages"])) / k for i in gt["items"]), 3) for k in KS}
    from . import llm
    out = {"claims": claims, "questions": len(gt["items"]), "ks": KS, "ground_truth_method": gt["method"],
           "llm_provider": llm.provider(),
           "precision_ceiling": ceiling, "results": results, "generated": time.strftime("%Y-%m-%d %H:%M")}
    if write:
        (DATA / "retrieval_eval.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- end to end: does the answer cite a right page?
def answer_eval(system=None, write=True, **answer_kw):
    """Runs the full answer path (query layer, search, rerank, answer selection) for every question.
    cited_hit: any cited page is relevant; first_hit: the first cited line is from a relevant page."""
    from . import qa
    s = system or System()
    gt = json.loads((DATA / "retrieval_gt.json").read_text())
    rows, t0 = [], time.perf_counter()
    for item in gt["items"]:
        idx = s.index[item["claim"]]
        dup = {p.page: p.duplicate_of or p.page for p in idx.pages_all}
        res = qa.answer(idx, item["question"], item["role"], s.dol.get(item["claim"]), **answer_kw)
        cited = [dup.get(e["page"], e["page"]) for e in res["evidence"] if e.get("relevance") != 0][:3]
        rel = set(item["relevant_pages"])
        rows.append({"id": item["id"], "claim": item["claim"], "category": item["category"], "question": item["question"],
                     "mode": res["mode"], "cited": cited, "relevant": item["relevant_pages"],
                     "cited_hit": float(any(p in rel for p in cited)), "first_hit": float(bool(cited) and cited[0] in rel),
                     "answered": float(bool(cited)), "headline": res.get("headline", "")[:160]})
    agg = {k: round(statistics.mean(r[k] for r in rows), 3) for k in ("answered", "cited_hit", "first_hit")}
    from . import llm
    out = {"questions": len(rows), "metrics": agg, "llm_provider": llm.provider(), "blocked": sum(r["mode"] == "blocked" for r in rows),
           "ms_per_question": round((time.perf_counter() - t0) * 1000 / len(rows)), "settings": {k: str(v) for k, v in answer_kw.items()},
           "per_question": rows, "generated": time.strftime("%Y-%m-%d %H:%M")}
    if write:
        (DATA / "answer_eval.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- Langfuse experiment
def push_to_langfuse(system=None, configs=CONFIGS, run_suffix=""):
    c = ob.client()
    if not c:
        return {"pushed": False, "reason": "Langfuse keys not set"}
    from langfuse import Evaluation
    s = system or System()
    gt = json.loads((DATA / "retrieval_gt.json").read_text())
    try:
        ob.retry(c.get_dataset, DATASET)
    except Exception:                          # dataset does not exist yet
        ob.retry(c.create_dataset, name=DATASET,
                 description=f"Page-level retrieval ground truth, {len(gt['items'])} questions across {len(gt['claims'])} claim files")
    for item in gt["items"]:
        ob.retry(c.create_dataset_item, dataset_name=DATASET, id=f"{item['claim']}-{item['id']}",
                              input={"claim": item["claim"], "question": item["question"], "role": item["role"]},
                              expected_output={"relevant_pages": item["relevant_pages"]},
                              metadata={"claim": item["claim"], "category": item["category"], "evidence_phrases": item["evidence_phrases"]})
    dataset = ob.retry(c.get_dataset, DATASET)
    idx = indexes(s, sorted(gt["claims"]))
    runs = []
    for cfg in configs:
        def task(*, item, cfg=cfg, **_):
            inp = item.input if hasattr(item, "input") else item["input"]
            with ob.nested():
                return {"ranked_pages": ranked_pages(idx[inp["claim"]][cfg[1]], {"question": inp["question"], "role": inp["role"]}, cfg)}

        def make_eval(key):
            def ev(*, output, expected_output, **_):
                return Evaluation(name=key, value=metrics(output["ranked_pages"], expected_output["relevant_pages"])[key])
            return ev

        def run_avg(*, item_results, **_):
            vals = {}
            for r in item_results:
                for e in r.evaluations:
                    vals.setdefault(e.name, []).append(e.value)
            return [Evaluation(name=f"avg_{k}", value=round(statistics.mean(v), 3)) for k, v in vals.items()]

        res = ob.retry(c.run_experiment, name="retrieval-comparison", run_name=cfg[0] + run_suffix, data=dataset.items, task=task,
                               evaluators=[make_eval(k) for k in ("P@1", "P@5", "R@5", "R@10", "Hit@5", "MRR", "nDCG@10")],
                               run_evaluators=[run_avg], max_concurrency=4,
                               metadata={"chunking": cfg[1], "rankers": "+".join(cfg[2]), "expansion": str(cfg[3]),
                                         "rerank": str(cfg[4]), "llm_expansion": str(len(cfg) > 5 and cfg[5])})
        runs.append({"config": cfg[0], "url": getattr(res, "dataset_run_url", None)})
    c.flush()
    links = DATA / "langfuse_runs.json"
    saved = json.loads(links.read_text()) if links.exists() else {"runs": {}}
    for r in runs:
        saved["runs"][r["config"]] = r["url"]
        saved["dataset_url"] = r["url"].split("/runs/")[0] if r["url"] else saved.get("dataset_url")
    links.write_text(json.dumps(saved, indent=1))
    return {"pushed": True, "dataset": DATASET, "runs": runs}


def table(out):
    cols = ["P@1", "P@3", "P@5", "R@5", "R@10", "Hit@5", "MRR", "nDCG@10"]
    lines = [f"{'config':<52}" + "".join(f"{c:>9}" for c in cols) + f"{'ms/q':>8}"]
    for r in out["results"]:
        lines.append(f"{r['config']:<52}" + "".join(f"{r['metrics'][c]:>9.3f}" for c in cols) + f"{r['ms_per_query']:>8}")
    cap = out["precision_ceiling"]
    lines.append(f"{'(best possible)':<52}" + "".join(f"{cap.get(c, 1.0) if c.startswith('P@') else 1.0:>9.3f}" for c in cols))
    return "\n".join(lines)


if __name__ == "__main__":
    s = System()
    out = evaluate(s)
    print(table(out))
    if "--langfuse" in sys.argv:
        print("pushing to Langfuse...")
        print(json.dumps(push_to_langfuse(s), indent=1))
