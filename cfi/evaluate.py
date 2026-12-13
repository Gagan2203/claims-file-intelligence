"""Component 9 - Evaluation against the golden set (planted facts at known pages).

Run:  python -m cfi.evaluate
"""
import json
import statistics

from .pipeline import DATA, System

TARGETS = {"key_fact_recall": 0.98, "citation_accuracy": 0.95, "leaks": 0, "p95_latency_ms": 5000}


def run(system=None):
    s = system or System()
    g = json.loads((DATA / "golden.json").read_text())
    rows, lat = [], []
    for item in g["questions"]:
        r = s.ask(item["claim"], item["q"], "adjuster", user="eval")
        lat.append(r["latency_ms"])
        pages = [e["page"] for e in r["evidence"]]
        text = " ".join(e["text"] for e in r["evidence"]).lower()
        hit = bool(set(pages) & set(item["expect_pages"]))
        terms = all(t.lower() in text for t in item["expect_terms"])
        cited_ok = sum(e["verified"] for e in r["evidence"]) / max(1, len(r["evidence"]))
        rows.append({"question": item["q"], "found_page": hit, "found_terms": terms,
                     "pages": pages[:4], "citations_verified": round(cited_ok, 2), "ms": r["latency_ms"]})

    leaks = []
    restricted = {c: {p.page for p in s.pages[c] if p.tags & {"siu", "privileged"}} for c in s.pages}
    for item in g["leak_questions"]:
        r = s.ask(item["claim"], item["q"], "adjuster", user="eval")
        bad = [e["page"] for e in r["evidence"] if e["page"] in restricted[item["claim"]]]
        leaks.append({"question": item["q"], "restricted_pages_returned": bad, "answer": r["headline"]})

    rep = s.ingest_reports["CLM-2026-0417"]
    fraud = s.fraud("siu", user="eval")
    flagged = {c for ring in fraud["rings"] for c in ring["claims"]}
    ring = set(g["ring_claims"])

    lat_sorted = sorted(lat)
    metrics = {
        "key_fact_recall": round(sum(r["found_page"] and r["found_terms"] for r in rows) / len(rows), 3),
        "citation_accuracy": round(statistics.mean(r["citations_verified"] for r in rows), 3),
        "needle_found": any(r["found_page"] for r in rows if "prior" in r["question"]),
        "leaks": sum(len(x["restricted_pages_returned"]) for x in leaks),
        "p95_latency_ms": lat_sorted[max(0, int(0.95 * len(lat_sorted)) - 1)],
        "duplicates_detected": rep["duplicates"],
        "scanned_pages_read": [x["page"] for x in rep["ocr_pages"]] == g["scanned_pages"],
        "ring_recall": round(len(flagged & ring) / len(ring), 3),
        "ring_precision": round(len(flagged & ring) / max(1, len({c for c in flagged if "(open)" not in c})), 3),
    }
    metrics["pass"] = (metrics["key_fact_recall"] >= TARGETS["key_fact_recall"]
                       and metrics["citation_accuracy"] >= TARGETS["citation_accuracy"]
                       and metrics["leaks"] == TARGETS["leaks"]
                       and metrics["p95_latency_ms"] <= TARGETS["p95_latency_ms"])
    return {"metrics": metrics, "targets": TARGETS, "questions": rows, "leak_tests": leaks}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
