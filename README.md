# Claims File Intelligence - prototype

Working prototype for the Northgate Mutual case study. Runs locally on sample data: real public medical reports (MTSamples) inside generated claim paperwork; all people and providers are fictional.

Documents: [solution](docs/solution.md), [prototype walkthrough](docs/walkthrough.md), [case study coverage](docs/case-study-coverage.md), [draw.io diagrams](docs/diagrams/).

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                     # optional keys: Gemini or NVIDIA, Langfuse
python3 -m pytest -q tests               # 25 tests, offline
python3 -m uvicorn app:app --port 8765 --no-access-log   # open http://localhost:8765
```

The sample claim PDFs are in `data/claims/`; the first start indexes them (a few minutes) and caches the result in `data/cache/`.
The embedding model (all-MiniLM-L6-v2) and reranker (BAAI/bge-reranker-base) download once from Hugging Face.
Without any LLM key the question layer uses local Ollama (`ollama pull qwen3:4b`) if it is running, else rule guardrails only.

To rebuild the sample data:

```bash
python3 data_gen/generate.py             # 2,000-page needle file, photos, policies, closed claims
python3 data_gen/generate_realistic.py   # 160-page realistic file CLM-2026-0731
curl -sL -o data/external/mtsamples/mtsamples.csv https://raw.githubusercontent.com/salgadev/medical-nlp/master/data/mtsamples.csv
python3 -I data_gen/generate_mtsamples.py # 3 claim files built around real MTSamples medical reports
python3 data_gen/retrieval_ground_truth.py
```

| URL | For | What it shows |
|---|---|---|
| `/` | Adjuster | Claim header with demand countdown, alerts from business rules, Ask the file, summary, documents, medical timeline, decision box, upload |
| `/dev` | Developer | Upload or re-run a file and watch each pipeline step; page inspector with chunk boxes drawn on the page; OCR raw vs cleaned; rule catalog with what fired; query debugger (each ranker, fusion, threshold, verification) |
| `/components` | Walkthrough | The first prototype's component screens (fact check, policy wording, fraud, evaluation, audit) |
| `/healthz`, `/readyz` | Operations | Liveness; readiness with claims loaded, embedding model, LLM provider, tracing |

## Sample files

| File | Pages | What is planted |
|---|---|---|
| `CLM-2026-0731.pdf` | 160 (114 documents) | Claimant denies prior back problems; 2022 PCP visit (p.73), 2022 PT records as faxed scans (p.93-95, OCR only), ISO prior claim, 30-day policy-limits demand, MRI billed twice, PT billed >3x fee schedule, 57-day treatment gap, 35 duplicate pages in the demand packet, SIU referral, defense counsel memo, SSNs |
| `CLM-2026-0902.pdf` | 81 | Cervical claim (F, 38). Real MTSamples ER, CT, MRI, ortho, EMG, injection and progress reports; prior neck consult (2023) as a fax; 30-day demand at the $50,000 limit |
| `CLM-2026-0915.pdf` | 92 | Lumbar claim (M, 52). Real reports incl. epidural, discogram, lumbar fusion; prior lumbar HNP consult (2021, faxed); SIU referral; 45-day demand at $250,000 |
| `CLM-2026-0933.pdf` | 81 | Knee claim (F, 64, pedestrian). Real MRI knee, injections, arthroscopy, post-op notes; prior knee notes (2022); 30-day demand at $100,000 |
| `CLM-2026-0417.pdf` | 2,000 | Prior injury on page 1,840, claimant denial on page 6, duplicate ER record, 3 faxed pages |
| `CLM-2026-0522.pdf` | 3 | Hail claim with camera, edited and AI-generated photos |

## Retrieval evaluation and observability

```bash
python3 data_gen/retrieval_ground_truth.py   # 90 questions over 4 claims -> data/retrieval_gt.json
python3 -m cfi.retrieval_eval                # every search setup, P@k / R@k / Hit@k / MRR / nDCG@10 -> data/retrieval_eval.json
python3 -m cfi.retrieval_eval --langfuse     # also push the dataset + one experiment run per config to Langfuse
```

- Ground truth: a page is relevant when its text contains the question's evidence phrase (OCR text for faxed pages); exact copies collapse onto the original; pages a role cannot see are excluded for that role. Built from the PDF, not from the retriever.
- Langfuse: keys in `.env` (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`). Every question is a trace (`ask` -> access_filter, query_expansion, retrieve.bm25/tfidf/vector, fusion.rrf, relevance_threshold, answer_selection_and_verification, scores `citations_verified`, `answer_found`); every ingest job is a trace with one span per step. Set `CFI_TRACING=0` to switch off (tests do).
- `/dev` -> "Retrieval evaluation" shows the comparison table, Recall@k curves, a per-question rank matrix and links to each Langfuse run.

MTSamples (Kaggle "Medical Transcriptions", CC0) supplies the clinical text. The generator keeps reports whose title or description is about the injured region, rewrites ages, pronouns and in-report dates to fit the claimant and the claim timeline, and drops reports about unrelated topics or children. The insurance paperwork around the reports is generated.

## Question flow

1. Layer 1 (`query_layer.py`, `llm.py`): rule guardrails (prompt injection, identifier requests, role access), then one LLM check (safe, on topic). Expansion only when the question has words the file lacks, an abbreviation or code, or under 3 words: the LLM writes rewrites and search terms. LLM = NVIDIA if `NVIDIA_API_KEY`, else Gemini 3.5 Flash-Lite if `GEMINI_API_KEY`, else local qwen3:4b; a Gemini call over 30 s falls back to local.
2. Layer 2 (`search.py`): access filter, BM25 + TF-IDF + MiniLM vectors for the question and each rewrite (rewrites at half weight), RRF fusion (k = 60), bge-reranker-base on the top 10 blended at half weight.
3. Answer (`qa.py`): keep pages with 40%+ of the question's words, quote the best lines, verify each against its page.

Guardrail test set: `data/guardrail_cases.json` (20 must-block, 10 must-pass).

## Operations

- Logs: `LOG_LEVEL`, `LOG_FORMAT=text|json`; every line carries the request id, also returned as `X-Request-ID`.
- Errors return `{"error", "request_id"}`: 404 unknown claim or job, 403 restricted page, 422 invalid input, 500 with no internals.
- Langfuse, LLM, embedding and reranker failures degrade the feature, never fail the request.

## Pipeline (`cfi/`)

1. `ingest.py` + `ocr.py` - text blocks with positions; RapidOCR for image-only pages; OCR space repair; header/footer detection; classify; split documents at "Page 1 of N"; service dates; SHA-256 + MinHash dedupe; SIU/privileged/PHI tags
2. `chunking.py` - layout-aware chunks (one page, section headings, ~110 words, table rows whole, SIU lines split out)
3. `search.py` - role filter before ranking; BM25 + TF-IDF + MiniLM embeddings fused with RRF
4. `qa.py` - extractive cited answers, relevance threshold, exhaustive "prior" scan, verifier
5. `rules.py` - 15 named business rules (ingest, access, medical, billing, claim, governance)
6. `summary.py`, `policy.py`, `fraud.py`, `forgery.py`, `evaluate.py`, `pipeline.py` (jobs, cache, audit)
7. `logs.py`, `config.py` - logging with request ids, settings from the environment

## Limits

- Answers are extractive: lines quoted from pages. Questions that need reasoning across pages ("what was billed for the epidurals") are where an LLM step belongs, behind the same verifier.
- Rules and synonyms were written alongside the synthetic files; expect lower accuracy on real files.
- Processed files are cached in `data/cache/` (delete to re-process).
