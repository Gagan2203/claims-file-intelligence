"""Component 7 - Policy wording resolver.

Rules (not AI) pick the form edition and endorsements in force on the date of
loss for the policy's state. Only then is the clause quoted.
"""
from datetime import date


def _d(s):
    return date.fromisoformat(s) if s else None


def resolve(lib, claim_id, topic):
    claim = next(c for c in lib["claims"] if c["claim"] == claim_id)
    pol = next(p for p in lib["policies"] if p["policy"] == claim["policy"])
    dol = _d(claim["date_of_loss"])
    trace = [f"Claim {claim_id}: policy {pol['policy']}, state {pol['state']}, date of loss {dol}"]

    if not (_d(pol["term_start"]) <= dol <= _d(pol["term_end"])):
        return {"status": "needs_adjuster", "reason": "Date of loss is outside the policy term", "trace": trace}

    editions = [f for f in lib["forms"] if f["form"] == pol["form"] and f["state"] in ("ALL", pol["state"])
                and _d(f["effective"]) <= dol and (f["expires"] is None or dol <= _d(f["expires"]))]
    if len(editions) != 1:
        return {"status": "needs_adjuster", "reason": f"{len(editions)} editions match; adjuster must choose",
                "options": [e["edition"] for e in editions], "trace": trace}
    ed = editions[0]
    trace.append(f"Edition {pol['form']} {ed['edition']} in force (effective {ed['effective']})")

    ends = [e for e in lib["endorsements"] if e["code"] in pol["endorsements"]
            and e["state"] in ("ALL", pol["state"]) and _d(e["effective"]) <= dol]
    for e in ends:
        trace.append(f"Endorsement {e['code']} {e['edition']} applies (modifies {e['modifies']})")

    topic_l = topic.lower()
    key = next((k for k in list(ed["clauses"]) + [e["modifies"] for e in ends] if k in topic_l), None)
    if key is None:
        return {"status": "not_found", "reason": f"No clause on '{topic}' in this edition or its endorsements",
                "trace": trace}
    base = ed["clauses"].get(key)
    override = [e for e in ends if e["modifies"] == key]
    result = {"status": "resolved", "topic": key, "trace": trace,
              "base_clause": {"source": f"{pol['form']} {ed['edition']}", "text": base} if base else None,
              "endorsements": [{"source": f"{e['code']} {e['edition']}", "text": e["text"]} for e in override],
              "limit_on_declarations": pol["limits"].get(key)}
    result["controlling"] = result["endorsements"][-1] if override else result["base_clause"]
    return result
