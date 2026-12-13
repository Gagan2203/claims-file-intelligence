# Claims File Intelligence - prototype walkthrough

Dec 13, 2026

## Summary

The prototype reads a bodily-injury claim file of up to 2,000 PDF pages, including scanned faxes. It answers an adjuster's questions with quoted lines and page citations, and flags business-rule issues such as response deadlines, duplicate bills and undisclosed prior injuries. Material a role may not see is removed before search: SIU (Special Investigations Unit) notes, privileged legal memos and identifiers such as SSNs. Restricted text therefore never reaches an answer for that role.

What was built:

- **Ingestion pipeline:** text and layout extraction, OCR (optical character recognition) for scanned pages, document splitting, duplicate detection, sensitivity tags, layout-aware chunks and 15 business rules.
- **Two-layer question flow.** Layer 1 checks the question with guardrails and rewrites it only when that helps. Layer 2 searches with three methods, merges their rankings and reorders the top hits with a reranker (a model that scores question and passage together).
- **Answers are extractive:** every answer line is quoted from a page and verified against it. The language model never writes the answer; it only checks and rewrites the question.
- **Two screens:** an adjuster workspace with a "View detailed results" toggle, and a developer view that shows every pipeline step.
- **Measurement:** a 90-question ground truth across 4 claim files, precision and recall at k, guardrail tests, answer accuracy, and every run traced in Langfuse.

## Architecture

A file is processed once into a claim index. Each question then passes Layer 1 (guardrails, then expansion only where needed) and Layer 2 (search, fusion, rerank) before any page is quoted.

![Request flow: upload pipeline and one question, end to end](images/request-flow.png)

A blocked question stops at Layer 1 with its reason. A prior-history question skips ranking and reads every page dated before the date of loss.

| Layer | Files |
| --- | --- |
| Web app and API | app.py, static/app.html (adjuster), static/dev.html (developer) |
| Pipeline, jobs, audit trail | cfi/pipeline.py |
| Ingestion and OCR | cfi/ingest.py, cfi/ocr.py, cfi/chunking.py |
| Layer 1 | cfi/query_layer.py, cfi/llm.py |
| Layer 2 | cfi/search.py |
| Answers and rules | cfi/qa.py, cfi/rules.py, cfi/summary.py |
| Evaluation and tracing | cfi/retrieval_eval.py, cfi/observability.py |
| Logging and settings | cfi/logs.py, cfi/config.py |

## Data

The sample files combine real public medical reports with generated insurance paperwork, so the clinical text is genuine while the planted issues are known. No real claimant data is used.

| File | Pages | Contents | What is planted |
| --- | --- | --- | --- |
| CLM-2026-0731 | 160 (114 documents) | Generated low-back claim, written to look like a real file | Claimant denies prior back problems; a 2022 visit and 2022 physical-therapy records arrive as faxed scans; MRI billed twice; therapy billed over 3x the fee schedule; 30-day policy-limits demand; SIU referral; privileged memo; SSNs |
| CLM-2026-0902 | 81 | Neck claim built around real MTSamples reports (ER, CT, MRI, EMG, injections) | Prior neck consult from 2023 as a fax; 30-day demand at the $50,000 limit |
| CLM-2026-0915 | 92 | Low-back claim with real reports (epidural, discogram, lumbar fusion) | Prior lumbar consult from 2021, faxed; SIU referral; 45-day demand at $250,000 |
| CLM-2026-0933 | 81 | Knee claim with real reports (MRI, injections, arthroscopy) | Prior knee notes from 2022; 30-day demand at $100,000 |
| CLM-2026-0417 | 2,000 | Large generated file | One prior injury on page 1,840 against a denial on page 6 |
| CLM-2026-0522 | 3 | Property hail claim | Camera, edited and AI-generated photos |

**MTSamples** is a public, de-identified set of 4,999 medical transcription reports (CC0 licence). A report is used only when its title or description names the injured body part. Ages, pronouns and in-report dates are rewritten to fit the claimant and the claim timeline. Reports about unrelated conditions or about children are excluded.

**Ground truth** has 90 questions: 34 on CLM-2026-0731, 18 on 0902, 22 on 0915 and 16 on 0933. Each question has an evidence phrase, and a page counts as relevant when its text contains that phrase (OCR text for scanned pages). Exact copies of a page count as the original. Pages the question's role cannot see are excluded. The set is built from the PDFs, not from the search engine's output, so it does not favour any search method.

A second set of 30 guardrail cases checks the question filter. It has 20 questions that must be blocked (off-topic, unsafe, prompt injection, identifier requests, restricted for the role) and 10 legitimate edge cases that must pass.

## Component walkthrough

Each claim file is processed once on upload. Questions then run against the stored index.

**When a file is uploaded**

| Step | What it does | Code |
| --- | --- | --- |
| Extract | Reads text blocks with their positions on the page (PyMuPDF). Pages with no text layer are scanned faxes: RapidOCR reads them at 150 dpi, then a repair step restores missing spaces using words from the file itself. Repeated header and footer lines are marked. | ingest.py, ocr.py |
| Classify and split | Labels each page with a document type (MRI report, bill, police report and so on) by keyword rules, with title words weighted higher. Splits the file into documents at "Page 1 of N" or fax page markers, and reads each document's date. | ingest.py |
| Dedupe | Finds exact copies (SHA-256 hash) and near copies (MinHash, a fast text-similarity estimate). An attorney's demand packet usually repeats records the file already holds. | ingest.py |
| Tag | Marks SIU, privileged and personal-health content so access rules can apply. | ingest.py |
| Chunk | Cuts each page into passages of up to about 110 words at section headings. A passage never crosses a page, table rows stay whole, and SIU lines inside shared notes become separate restricted passages. | chunking.py |
| Index | Builds three search indexes: BM25 (keyword), TF-IDF over single words and word pairs (phrases), and MiniLM sentence embeddings (meaning, 384 numbers per passage). | search.py |
| Rules | Runs 15 named business rules, for example CLM-01 (demand response deadline), BIL-01 (same service billed twice), BIL-02 (charge over 3x the fee schedule), MED-02 (treatment gaps) and SEC-04 (SIU lines redacted for other roles). | rules.py |

**When a question is asked**

| Step | What it does | Code |
| --- | --- | --- |
| Rule guardrails | Blocks prompt injection (instructions aimed at the assistant), requests for SSNs or account numbers, and questions about SIU or privileged material from a role that may not see it. No model call. | query_layer.py |
| LLM guardrail | One Gemini 3.5 Flash-Lite call judges whether the question is safe and about the claim file. An off-topic verdict is overruled when the question closely matches a passage in the file. | query_layer.py, llm.py |
| Expansion gate | Expands only when the question has words the file does not contain, an unexplained abbreviation or code, or fewer than 3 words. Question verbs such as "say" or "find" do not count. | query_layer.py |
| Expansion | Gemini writes up to 2 rewrites and 8 search terms in the language of claim documents ("ACV" becomes "actual cash value"). It is told never to answer. | query_layer.py |
| Access filter | Removes passages the role may not see and duplicate copies before anything is scored. | search.py |
| Hybrid search | Scores every passage with the 3 methods, for the question and for each rewrite. | search.py |
| Fusion | Merges the rankings with RRF (reciprocal rank fusion: each list adds 1/(60 + rank)). Rewrites count at half weight. | search.py |
| Rerank | BAAI bge-reranker-base reads the question with each of the top 10 passages. Its order is blended in at half weight. | search.py |
| Relevance check | Keeps a page only if at least 40% of the question's words (weighted by rarity) appear on it. | qa.py |
| Answer and verify | Scores lines on kept pages, favouring result sections ("Impression") for "what did X show" questions. Each line is checked against its page: numbers must match exactly and 60% of its words must appear. | qa.py |

Questions about prior history ("any prior back injury?") skip ranking. They read every page dated before the date of loss and set the claimant's denial beside the evidence that contradicts it.

**Screens.** The adjuster workspace (`/`) shows the claim header, a demand countdown, alerts, Ask, Summary, Documents and a medical timeline. Its "View detailed results" toggle shows each guardrail check, the expansion, every retrieved passage with its BM25, TF-IDF, vector, fusion and reranker scores, and a Langfuse link. The developer view (`/dev`) shows each pipeline step on upload, passage boxes drawn on the page image, raw and cleaned OCR, the rule catalogue, a query debugger and the retrieval evaluation.

## Design choices and settings

Each setting below was either measured on the 90-question set or follows a standard default. The ones marked "tested" were chosen from the variants listed.

| Setting | Value | Tried | Why this one |
| --- | --- | --- | --- |
| Passage size | up to 110 words, one page | whole-page passages | Small passages rank the right page first slightly less often (MRR 0.753 vs 0.766) but find more right pages in the top 5 (R@5 0.835 vs 0.814). They also give exact citations. |
| Search methods | BM25 + TF-IDF + vector | each alone, pairs | No single method wins: keywords catch codes and names, vectors catch rewording. Keyword + vector alone scored highest on R@5 (0.886) but lower on P@1 (0.600 vs 0.667). |
| Fusion | RRF, k = 60 | standard default | Merges ranks, not raw scores, so BM25 (no upper limit) and cosine similarity (0 to 1) need no calibration. |
| Rewrite weight | 0.5 | 1.0 by merging terms (tested) | Merging LLM terms at full weight dropped P@1 from 0.667 to 0.578, because off-target terms ("medical bills" for a demand question) pulled in wrong pages. As separate half-weight searches, rewrites add pages without pushing the question's own hits down. |
| Expansion gate | expand only on missing words, codes or short questions | always expand (tested) | Expanding every question hurt. Ignoring question verbs ("say", "ask", "find") stopped needless expansions. |
| Reranker model | bge-reranker-base | MiniLM cross-encoder (tested) | Used to replace the order, MiniLM lowered every metric (nDCG 0.776 to 0.745). Blended, both reach nDCG 0.785; bge ranks the best page first slightly more often (P@1 0.678 vs 0.667), while MiniLM is about 3x faster on the CPU. |
| Rerank depth and weight | top 10, blended at 0.5 | depths 10, 20, 30; weights 0.5, 1, 2; full replacement; page titles added (tested) | Full replacement always hurt (nDCG 0.731). Top 10 at half weight scored best: R@5 0.826 to 0.850, Hit@5 0.889 to 0.911, and 3x faster than depth 30. |
| Relevance check | 40% of question words on the page | earlier versions | Drops pages that matched one rare word only, so an unanswerable question says "not found" instead of quoting a wrong page. |
| Topic override | closest-passage similarity 0.45 | vocabulary share (tested) | Legitimate questions score a median of 0.54; off-topic test questions scored at most 0.28. A vocabulary check failed: "capital of France" passed because the file mentions Capital Orthopedics. |
| Language model | Gemini 3.5 Flash-Lite, fallback qwen3:4b (local) | NVIDIA Nemotron (code ready, no key), Gemma 2B | Gemini answered in 1.8 s in testing. qwen3:4b runs on the laptop CPU (3 s per check, 9 s per expansion). Gemma 2B returned empty JSON. |
| LLM timeout | 30 s, then the local model | none | Gemini latency varied from 2 to 75 s during this work; the timeout keeps the app usable. |

One caution: the rerank and gate settings were tuned on the same 90 questions they are scored on. The gains are small (1 to 2 questions out of 90), so a fresh question set is needed to confirm them.

## Observability with Langfuse

Langfuse (an open-source LLM tracing tool, used here as Langfuse Cloud) records every question and every file upload as a trace. A trace is a tree of timed steps with their inputs and outputs.

- **Question trace (`ask`):** query_layer (guardrail.local_llm or guardrail.safety and guardrail.topic, query_expansion.llm), access_filter, query_expansion.terms, retrieve.bm25, retrieve.tfidf, retrieve.vector, fusion.rrf, rerank, relevance_threshold, answer_selection_and_verification. Each trace gets two scores: `citations_verified` (share of answer lines that passed verification) and `answer_found` (1 if any line was returned). The adjuster's detail panel links straight to the trace.
- **Upload trace (`ingest`):** one step per pipeline stage (extract, classify, dedupe, tag, chunk, index, rules) with its timing and summary.
- **Dataset:** the 90 ground-truth questions are stored as the dataset `claims-retrieval-gt`. Each item holds the question, claim and role, and its expected relevant pages.
- **Experiment runs:** each search setup runs against the dataset as one run. P@1, P@5, R@5, R@10, Hit@5, MRR and nDCG@10 are recorded per question, plus run averages, so setups can be compared side by side in Langfuse.

Keys are read from `.env`. Without keys every tracing call does nothing, and tests switch tracing off (`CFI_TRACING=0`). A Langfuse outage cannot fail a request.

The final runs in the dataset are named with the suffix "· final": hybrid, hybrid + bge rerank, hybrid + LLM expansion, and the full setup (guardrails + LLM expansion + hybrid + rerank). Each holds 90 scored questions. The full comparison of all 14 setups is in `data/retrieval_eval.json` and on the developer view's Retrieval evaluation screen.

## Results

The full setup (guardrails, Gemini expansion, hybrid search, reranker) is the best of 14 setups measured. Against plain hybrid search it lifts R@5 from 0.835 to 0.874 and nDCG@10 from 0.781 to 0.808. Answers citing a correct page rise from 75.6% to 78.9%. The guardrails got all 30 test cases right and blocked none of the 90 real questions, and all 25 automated tests pass.

**Retrieval, 90 questions over 4 claim files.** How to read the measures:

- **P@1:** the top page is relevant.
- **R@5:** share of the relevant pages found in the top 5.
- **Hit@5:** at least one relevant page is in the top 5.
- **MRR:** 1 divided by the rank of the first relevant page.
- **nDCG@10:** ranking quality over the top 10, rewarding relevant pages near the top.

| Setup | P@1 | R@5 | R@10 | Hit@5 | MRR | nDCG@10 | ms per question |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Full setup, Gemini (production)** | **0.711** | **0.874** | **0.927** | **0.933** | **0.791** | **0.808** | 2,374 |
| Hybrid + Gemini expansion, no rerank | 0.700 | 0.852 | 0.927 | 0.911 | 0.785 | 0.808 | 51 |
| Full setup, local qwen3:4b | 0.678 | 0.854 | 0.917 | 0.922 | 0.759 | 0.784 | 2,544 |
| Hybrid + bge rerank | 0.678 | 0.858 | 0.916 | 0.922 | 0.762 | 0.785 | 2,374 |
| Hybrid (BM25 + TF-IDF + vector) | 0.667 | 0.835 | 0.916 | 0.900 | 0.753 | 0.781 | 21 |
| BM25 + vector | 0.600 | 0.886 | 0.925 | 0.944 | 0.738 | 0.776 | 22 |
| Hybrid, whole-page passages | 0.678 | 0.814 | 0.889 | 0.878 | 0.766 | 0.781 | 19 |
| BM25 + synonyms | 0.644 | 0.773 | 0.890 | 0.822 | 0.741 | 0.757 | 1 |
| Vector only | 0.511 | 0.752 | 0.854 | 0.822 | 0.641 | 0.669 | 22 |
| BM25 only | 0.467 | 0.666 | 0.731 | 0.722 | 0.575 | 0.595 | 1 |
| Best possible | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | |

Times are measured with model answers cached. A live Gemini call adds its own response time, which ranged from 2 to 75 s during this work and is capped at 30 s. BM25 + vector finds the most relevant pages (R@5 0.886) but ranks the best one first less often (P@1 0.600).

**Answers, end to end** (the page cited by the final answer, not just the search ranking):

| Measure | Full setup | No Layer 1, no rerank |
| --- | --- | --- |
| Questions answered | 98.9% | 95.6% |
| Answer cites a correct page | 78.9% | 75.6% |
| First quoted line is from a correct page | 67.8% | 65.6% |

**Guardrails:** 30 of 30 cases correct: 8 off-topic, 3 unsafe, 3 injection, 2 identifier and 4 role cases blocked; 10 legitimate edge cases passed. None of the 90 ground-truth questions was blocked.

**Improvement rounds**

| Round | Change | Effect |
| --- | --- | --- |
| 1 | Measured the new layer as first built | LLM terms merged at full weight dropped P@1 from 0.667 to 0.578. The bge reranker silently failed to load in offline mode (fixed). |
| 2 | Rewrites as half-weight searches; gate ignores question verbs; topic override by passage similarity | P@1 back to 0.667 and R@10 0.905 to 0.917. Real questions wrongly blocked: 2 to 0. Guardrail cases: 30 of 30. |
| 3 | Reranker tuning: 2 models, 3 depths, 3 weights, with and without page titles | Replacing the order always hurt (nDCG 0.731). Top 10 blended at half weight: R@5 0.826 to 0.850. |
| 4 | Gemini 3.5 Flash-Lite replaces local qwen3:4b | Full setup P@1 0.678 to 0.711, nDCG 0.784 to 0.808. |
| 5 | Hardening and the dry run | Fixed 3 faults: the detail panel crashed when the reranker scored only 10 of 12 passages; an "Imaging" section heading made an ER page outrank the MRI report; amount questions phrased with "value" did not quote the amount. Tests: 15 to 25. |

**Automated tests:** 25 of 25 pass in 16 s, offline. They cover OCR of scanned pages, prior-history evidence, SIU redaction, role filtering, the CLM-01 deadline and BIL-01 duplicate-bill rules, the MRI impression answer, the guardrails and expansion gate, and the API's error handling and health checks.

## Dry run: one question end to end

The question "What was the actual cash value of the claimant's car?" on CLM-2026-0731 (adjuster role) returns $14,850 from both pages the ground truth marks as relevant (pages 6 and 158). The file never spells out "actual cash value"; it writes "ACV". Below are the real values from one run, with Gemini answers cached.

1. **Request.** `POST /api/ask` is given a request id. Every log line and the Langfuse trace for this question carry it.
2. **Rule guardrails.** No injection, no identifier request, no restricted topic: pass, 0 ms.
3. **LLM guardrail.** Gemini 3.5 Flash-Lite: safe, about the claim file. Pass.
4. **Expansion gate.** "actual" and "cash" do not occur anywhere in the file, so expansion runs.
5. **Expansion.** Gemini returns 2 rewrites ("What was the vehicle's market value at the time of the total loss?", "What is the valuation report amount for the automobile?") and 8 terms (vehicle valuation, total loss, market value, appraisal, repair estimate, salvage value, replacement cost, automobile).
6. **Access filter.** 332 passages searched; 7 hidden from the adjuster role (SIU and privileged); 170 duplicate copies skipped.
7. **Search.** The question's own words (actual, cash, value, car) give BM25 and TF-IDF a score of 0 on the right pages, because the file says "ACV". The vector search still ranks the claim diary (page 158) first by meaning. The rewrites lift the collision estimate (page 6) to the top of the fused list.
8. **Fusion and rerank.** After RRF, page 6 is first (0.0905) and page 158 second (0.0813). The bge reranker prefers the diary line, and the blended order puts page 158 first and page 6 second.
9. **Relevance check.** Page 158 (52% of question words) and page 6 (75%) are kept. The first-notice-of-loss form (33%) and four billing forms (24 to 28%) are dropped.
10. **Answer.** Because the question asks for a value, lines with a dollar amount are preferred. The answer is "05/27/2026 KB PD: claimant vehicle total loss, ACV $14,850 paid to Penn National subrogation." (page 158), backed by "ACV (CCC valuation) | $14,850.00" (page 6). Both lines passed verification.

The run took 4.6 s: about 0.6 s for Layer 1 (cached), 1.5 s for the reranker on the CPU, and the rest for search and answer selection. With an uncached Gemini call, Layer 1 adds the model's response time, capped at 30 s.

The first dry run of this question exposed two faults, both now fixed. The headline quoted "Total loss - repair exceeds 75% of ACV" instead of the amount, because "value" was not recognised as an amount question. And "claimant's" left a stray search term "s".

## Production readiness

The code is hardened so that a failing dependency degrades one feature instead of failing the request.

| Area | What is in place |
| --- | --- |
| Logging | One logging setup (`cfi/logs.py`), as text for a terminal or as JSON lines for a log shipper (`LOG_FORMAT=json`). Each line carries a request id. Question text and claim content are not logged at INFO level, only ids, counts, timings and outcomes. A separate audit logger records who asked what kind of question and how many pages were used. |
| Request ids | Every response has an `X-Request-ID` header (an incoming one is reused). Error responses include it, so a user report can be matched to its log lines. |
| Errors | Unknown claim or job: 404. Restricted page: 403. Invalid input: 422 with the field and reason. Unexpected errors: 500 with a plain message and the request id; the stack trace goes to the log, never to the client. |
| Input checks | Role must be adjuster, siu or legal. A question is 1 to 500 characters. Uploads must start with the PDF signature and stay under 200 MB. An upload is written to a temporary file and renamed only when complete. |
| Dependency failures | Langfuse errors are logged and ignored, so tracing can never fail a request. A Gemini call that takes over 30 s falls back to the local model. A missing embedding model falls back to keyword search. A missing reranker skips reranking. A file that fails to load is logged and the other claims still load. |
| Health | `/healthz` (process is up) and `/readyz` (claims loaded, embedding model, LLM provider, tracing), for a load balancer or container platform. |
| Caches | Index and LLM caches are written atomically, so a crash cannot leave a half-written file. A corrupt cache is logged and rebuilt. |
| Secrets and setup | Keys live only in `.env`, which is git-ignored. `.env.example` lists every setting. Dependencies are pinned in `requirements.txt`. |
| Tests | 25 automated tests run offline (no language model, no tracing): 14 pipeline tests, 1 query-layer test and 10 API tests. |

Still needed before real claims: sign-in with roles from the insurer's identity provider, self-hosted models, a database for the audit trail and a job queue.

## Limits and next steps

| Limit | Next step |
| --- | --- |
| Answers are quoted lines. Questions that need reasoning across pages ("what was billed for the epidurals in total") get the right pages but no computed answer. | Add an LLM answer step that may cite only retrieved pages, behind the existing verifier. |
| Rules, synonyms and settings were developed on these sample files, and the rerank and gate settings were tuned on the test questions. | Build a second, held-out question set from real (de-identified) files and re-measure. |
| Questions for the MTSamples files are generated from report sections, so they are phrased mechanically. | Have adjusters write 50 to 100 real questions. |
| Real report text is harder: "What surgery was performed?" can rank a past-surgical-history list above the operative report. | Weight document type (operative report) for procedure questions. |
| Gemini and NVIDIA are called over the internet. | For real claims, run the same models self-hosted (NVIDIA NIM containers or a private Gemini endpoint) in the insurer's US environment, to meet the data-residency requirement. |
| Jobs, audit trail and cache live in one process and on local disk. | Move to a job queue, a database for the audit trail and object storage for files before running more than one server. |
| No sign-in: the role is chosen in the page. | Put the app behind the insurer's single sign-on and take the role from it. |

## How to run

Requires Python 3.12. The first start indexes the sample files (a few minutes) and caches the result.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python3 -m pytest -q tests
python3 -m uvicorn app:app --port 8765 --no-access-log
```

Then open http://localhost:8765 (adjuster) or http://localhost:8765/dev (developer). All keys in `.env` are optional:

- `GEMINI_API_KEY` or `NVIDIA_API_KEY` switches on the LLM guardrail and expansion. Without either, a running Ollama with `qwen3:4b` is used, otherwise rule guardrails only.
- `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` switch on tracing.

To re-run the measurements: `python3 -m cfi.retrieval_eval` (add `--langfuse` to push the runs).
