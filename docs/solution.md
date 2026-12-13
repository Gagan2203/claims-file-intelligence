# Claims File Intelligence — Solution

Dec 11, 2026

## Problem

- Claim files of 10 to 3,000 pages: mixed, duplicated, badly scanned documents
- 12 years of closed files across 20+ systems (about 1 billion pages)
- Design rule: every statement points to a page; "not found in N pages", never a bare "no"

**Hard limits:** data stays in the US · SIU notes hidden from adjusters · health and privileged data protected · only an adjuster denies or reduces a claim · every AI-assisted outcome traceable · $6M, team of 12, payback within 18 months · 1.2M claims a year, 40,000 in 3 days after a storm

## Open questions for the client

- Adjuster time baseline: 20 adjusters for 2 weeks before launch?
- Which systems hold open files, and can they emit document events?
- Policy forms repository with effective dates, or only PDFs?
- Who may see privileged material?
- Where are SIU notes stored today?
- Share of closed-file pages that are scans or handwriting?
- Which states have AI-in-claims rules to document?
- 200 closed bodily injury files for the test set?

## Architecture

![Architecture: 6 layers, live and batch paths](images/solution-architecture.png)

**Key design choices**

- Rules pick policy wording; AI only quotes it
- "Was there ever" questions scan every page, no top-k cut-off
- Access filter runs before search
- Fraud output goes to SIU only
- A person makes every denial or reduction

## Components

| # | Component | Prototype technique | Production technique |
| --- | --- | --- | --- |
| 1 | Ingest + parse | PyMuPDF, RapidOCR, keyword classifier, SHA-256 + MinHash dedupe | Azure AI Document Intelligence; fine-tuned classifier |
| 2 | Sensitivity + access | Tags inherited by document; filter before ranking | Presidio + Azure AI Language; Entra ID attribute-based access |
| 3 | Retrieval | BM25 + TF-IDF + MiniLM vectors, RRF fusion, bge reranker | Azure AI Search hybrid with semantic reranker |
| 4 | Cited answer | Extractive lines with page citations; relevance threshold | Azure OpenAI over retrieved pages only; same citation rule |
| 5 | "Was there ever" scan | Every page dated before the loss | Same, on page metadata |
| 6 | Verification | Exact numbers; 60%+ word overlap; full-file search for negatives | Entailment (NLI) model |
| 7 | File summary | Checklist map-reduce; cached by page hash | Azure OpenAI batch; refresh on document events |
| 8 | Policy wording | Rules by form, state, date of loss; endorsements layered | Same rules over the forms repository |
| 9 | Fraud + fakes | Entity resolution, claim graph, Louvain clusters; photo metadata + ELA | Spark + Neo4j; image-forensics model |
| 10 | Audit + evaluation | Append-only log; ground-truth question set; Langfuse traces | Immutable storage + Log Analytics; test set from real files |

Prototype details and results: [walkthrough.md](walkthrough.md).

## Measuring success

| Stage | Measure | Target |
| --- | --- | --- |
| Before launch | Key-fact recall | 98%+ |
| Before launch | Citation accuracy | 95%+ |
| Before launch | Restricted-page leaks | 0 |
| Before launch | Answer time, 95th percentile | under 5 s |
| After launch | Adjuster time reading files | -30% |
| After launch | Claim cycle time | -30% in 12 months |
| After launch | Answers flagged wrong | under 2% |
| After launch | SIU referrals that become cases | up vs baseline |
| Always | Cost per answer and summary | within budget |

## Scaling

- **Open claims:** document events → Azure Service Bus → OCR and indexing workers
- **Archive:** parallel backfill, newest years and bodily injury files first
- **Search:** Azure AI Search, scoped to one claim per query
- **Storm surge:** autoscale on queue depth; questions before summary refreshes
- **Fraud graph:** nightly Spark job into Neo4j
- **Residency:** Azure US regions; model with no data retention

## Roadmap

![Year-one roadmap: 4 phases, 4 gates](images/roadmap.png)

## Risks

| Risk | Mitigation |
| --- | --- |
| A summary misses a key fact | Exhaustive scan, verifier, recall gate per release |
| Restricted content reaches an adjuster | Filter before search, leak tests, page-view audit |
| Poor scans | Per-page OCR confidence; low-confidence pages shown as open items |
| Low adoption | In the claims screen; 50-adjuster pilot; weekly feedback |
| Archive OCR cost | Cheaper read model; backfill priority files first |
| Regulator concerns | Human decides; full audit trail; per-state documentation |

## Budget and team

| Item | Cost |
| --- | --- |
| Team of 12 | $2.6M |
| OCR (open claims + priority archive) | $1.2M |
| AI model use | $0.6M |
| Search, storage, graph, compute | $0.6M |
| Security, compliance, test-set labelling | $0.4M |
| Contingency | $0.6M |

**Team:** product owner, solution architect, 3 AI/ML engineers, 2 data engineers, 2 software engineers, 1 QA and evaluation engineer, 1 security and compliance lead, 1 claims subject-matter expert.
