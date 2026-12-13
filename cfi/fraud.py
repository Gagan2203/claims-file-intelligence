"""Component 8a - Fraud ring detection (SIU only, batch).

1. Entity resolution: the same shop / clinic / lawyer under different spellings.
2. Claim graph: two claims are linked when they share 2+ entities.
3. Louvain community detection finds tight clusters.
4. Each cluster is scored by how unusual its shared providers are (lift).
"""
import csv
import re
from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx

GENERIC = {"law", "group", "grp", "esq", "llc", "inc", "center", "ctr", "and", "the", "associates",
           "auto", "body", "medical", "&"}
ENTITY_COLS = ["repair_shop", "clinic", "attorney", "phone"]


def _key(name):
    toks = [t for t in re.findall(r"[a-z0-9]+", name.lower()) if t not in GENERIC]
    return " ".join(toks)


def resolve_entities(values):
    """Map raw names to a canonical key. Names whose distinctive words are a
    subset of another's are merged ('jorge moreno' -> 'moreno')."""
    keys = {v: _key(v) for v in values if v}
    canon = {}
    for v, k in sorted(keys.items(), key=lambda kv: len(kv[1])):
        target = next((c for c in canon.values() if c and (set(c.split()) <= set(k.split())
                                                            or set(k.split()) <= set(c.split()))), k)
        canon[v] = target
    return canon


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def detect(rows, min_size=5, extra=None):
    rows = rows + ([extra] if extra else [])
    maps = {c: resolve_entities({r[c] for r in rows}) for c in ENTITY_COLS if c != "phone"}
    ents = {}
    for r in rows:
        e = {f"{c}:{maps[c][r[c]]}" for c in maps if r[c]}
        e.add(f"phone:{r['phone']}")
        ents[r["claim"]] = e

    # claim graph: weight = number of shared entities (2+)
    by_entity = defaultdict(list)
    for cl, es in ents.items():
        for e in es:
            by_entity[e].append(cl)
    g = nx.Graph()
    pair_w = Counter()
    for e, cls in by_entity.items():
        if len(cls) > 60:          # very common entity (big shop) carries little signal
            continue
        for a, b in combinations(sorted(cls), 2):
            pair_w[(a, b)] += 1
    for (a, b), w in pair_w.items():
        if w >= 2:
            g.add_edge(a, b, weight=w)

    comms = nx.community.louvain_communities(g, weight="weight", seed=1) if g.number_of_edges() else []
    n = len(rows)
    freq = Counter(e for es in ents.values() for e in es)
    paid = {r["claim"]: float(r.get("paid") or 0) for r in rows}
    avg_paid = sum(paid.values()) / n
    rings = []
    for c in comms:
        if len(c) < min_size:
            continue
        shared = Counter(e for cl in c for e in ents[cl])
        core = [e for e, k in shared.most_common() if k >= 0.5 * len(c) and not e.startswith("phone:")]
        # lift: how much more often these providers appear together than chance predicts
        expected = n
        for e in core:
            expected *= freq[e] / n
        lift = len(c) / max(expected, 1e-9)
        rings.append({
            "claims": sorted(c), "size": len(c),
            "shared_entities": [{"entity": e, "claims": k} for e, k in shared.most_common(8) if k > 1],
            "lift": round(lift, 1),
            "avg_paid": round(sum(paid[x] for x in c) / len(c)),
            "portfolio_avg_paid": round(avg_paid),
            "density": round(nx.density(g.subgraph(c)), 2),
            # flag only when shop, clinic AND lawyer recur together far beyond chance
            "flagged": lift >= 50 and len({e.split(":")[0] for e in core}) >= 3,
        })
    rings.sort(key=lambda r: -r["lift"])
    return rings, maps
