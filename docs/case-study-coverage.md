# Claims File Intelligence — Case Study Coverage

Dec 14, 2026

## Summary

Of 29 asks in the case study, 15 are covered, 10 partly covered and 4 not covered. The gaps are mostly about running at Northgate's scale and keeping data in the US, not about the core question-and-answer flow.

- **Covered:** cited answers, the "was there ever" full-file scan (the page 1,840 failure), restricted-content access, policy wording rules, fraud rings on sample data, human-only decisions, audit trail, the four approach parts.
- **Partly covered:** live-call speed, closed-file connectors, edited documents, cloud deployment, payback math.
- **Not covered:** measured adjuster time, US-only data path, production volume, the month 1 and month 6 message.

Source: *AI Engineer Case Study – Claims File Intelligence (Prototype)*, sections 1 to 3.

## Client problems and stakeholder asks

Sections 1.2, 1.3 and 2.1 of the case study.

| Ask | Status | How the prototype handles it |
| --- | --- | --- |
| Mixed document piles (loss forms, police, estimates, medical, notes, emails, attorney letters, policy) | Covered | The file is split into documents, each tagged by type; every answer cites a page. |
| Bodily injury files with duplicates and uneven scans | Covered | SHA-256 plus MinHash (near-duplicate matching) removes copies; scanned pages go through OCR (reading text from images). |
| 12 years of closed files in 20+ systems | Partly covered | 600 closed claims loaded from one CSV for fraud analysis; no links to the source systems. |
| Policy wording by form edition, endorsements, state, date of loss | Covered | Rules pick the form and layer endorsements; AI only quotes the wording. Sample forms only, not 4,000 editions. |
| Health, privileged and SIU content kept from the wrong people | Covered | Pages tagged by sensitivity; role filter runs before search; restricted pages return 403; guardrails block SIU questions from adjusters. |
| Adjuster time never measured | Not covered | No baseline in the prototype; the approach proposes a time study. |
| Fraud rings through repair shops, clinics, attorneys | Covered | Entity matching, claim graph and Louvain clusters (groups of tightly linked claims); finds all 14 planted ring claims. |
| AI-generated photos and edited documents | Partly covered | Photos: metadata and ELA (error level analysis: spots pasted regions). Edited PDFs are not checked. |
| Pilot missed a prior injury on page 1,840 | Covered | "Was there ever" questions scan every page before the loss date; finds page 1,840 in the 2,000-page test file; a no reads "not found in N pages". |
| Answers within seconds on live calls; SIU can wait hours | Partly covered | Search answers in about a second; the optional language-model layer can add many seconds when the hosted model is slow. |
| Only a qualified adjuster denies or reduces a claim | Covered | AI never decides; recording a decision needs the adjuster's written reason. |
| Show regulators how any AI outcome was reached | Covered | Audit log of who asked what and which pages were cited; Langfuse trace and request id per question. |
| Policyholder data stays in the US | Not covered | Hosted model (Gemini) and Langfuse (EU region) send data outside the US; local model mode keeps it on the machine. |
| 1.2M claims a year, 40,000 in 3 days, 1B archive pages | Not covered | Single process, indexes in memory; scale is in the design only. |
| $6M, team of 12, payback in 18 months | Partly covered | Budget split and team in the approach doc; payback not worked out. |
| Claims VP: any claim or policy question answered in seconds | Partly covered | Claim and policy questions answered with citations; speed as above. |
| Chief claims officer: current summary on every file, cycle time -30% | Partly covered | Checklist summary per file, refreshed on upload; cycle time not measurable in a prototype. |
| SIU lead: rings across everything paid, no tip-offs | Partly covered | Rings found on sample closed claims; results shown to the SIU role only. |
| General counsel: every statement needs a source | Covered | Every answer line cites a page; a checker confirms numbers and word overlap with that page. |
| CFO: $6M all in, payback in 18 months | Partly covered | Budget table given; payback depends on the time baseline. |

## Approach, prototype and session asks

Sections 2.2, 2.3 and 3 of the case study.

| Ask | Status | Where it is covered |
| --- | --- | --- |
| Part 1: reading of the problem, assumptions, client questions, options and recommendation | Covered | [solution.md](solution.md): Problem and Open questions; [walkthrough.md](walkthrough.md): what was chosen and why |
| Part 2: components, design choices, changes at Northgate's volume | Covered | [solution.md](solution.md): architecture diagram, 10 components (prototype vs production), Scaling |
| Part 3: measures before and after launch | Covered | [solution.md](solution.md): Measuring success table |
| Part 4: first build, for whom and why, what comes after | Partly covered | Roadmap image shows phases and gates; who the first build serves and why is not written down |
| Prototype: one piece, and why it was chosen | Covered | Cited answers plus full-file scan, chosen because the pilot failed on a missed prior injury |
| Built in a cloud stack (preferred) | Partly covered | Runs locally; each part is mapped to an Azure service but not deployed |
| Live demo, how it is built, what the tests show | Covered | Adjuster and developer screens; 25 automated tests; retrieval, answer and guardrail evaluations |
| Risks, budget and team | Covered | [solution.md](solution.md): Risks, Budget and team |
| Message to the chief claims officer in month 1 and month 6 | Not covered | Not written |

## Gaps and how to solve them

Each gap below matches a partly or not covered row above. The three that matter most for a live client panel are listed first.

| Gap | How to solve it |
| --- | --- |
| Data leaves the US (Gemini, Langfuse EU) | Azure OpenAI in a US region with no data retention; Langfuse US region (us.cloud.langfuse.com) or self-hosted; local model for demos |
| Not built for Northgate's volume | Document events into a queue (Azure Service Bus) feeding OCR and indexing workers; Azure AI Search scoped to one claim per query; autoscale on queue depth during storms; indexes stored, not rebuilt on start |
| Live-call speed with the language-model layer | Call the model only when the question is unclear (the gate already does this); cache answers; in-region model; measure 95th-percentile time against a 5-second target |
| Adjuster time and cycle time not measured | Two-week time study of 20 adjusters before launch; 50-adjuster pilot compared with a matched group |
| Payback not worked out | Hours saved per adjuster (from the time study) × adjuster cost × 2,500 adjusters, set against the $6M |
| Closed files in 20+ systems | One connector per system into a common document store; backfill newest years and bodily injury files first; same dedupe across systems |
| Fraud rings on sample data only | Nightly Spark job into a graph database (Neo4j) over every paid claim; results only in the SIU queue, never in adjuster screens |
| Edited documents not checked | PDF edit history and metadata checks, font and layout anomaly checks, an image-forensics model; content credentials (C2PA) where cameras supply them |
| Sample policy forms only | Load the forms repository with effective dates; same rules engine; tests per state and form edition |
| Checker matches words, not meaning | Add an NLI model (natural language inference: checks the page actually supports the sentence) |
| Roles picked in the screen, no sign-in | Entra ID sign-in with attribute-based access (rights set by role, team and claim) |
| Uploads lost on restart | Store files in blob storage and claim records in a database |
| Not deployed to a cloud | Package as a container; deploy to Azure Container Apps in a US region |
| First build: for whom and why | Write down: bodily injury adjusters first, because those files are longest and caused the pilot failure |
| Month 1 and month 6 message | Month 1: baseline measured, pilot live, recall gate passed. Month 6: adoption, time saved against baseline, cycle-time trend, errors flagged |

## Evidence for the covered rows

| Check | Result |
| --- | --- |
| Automated tests (fresh clone) | 25 of 25 pass |
| Prior injury on page 1,840 of a 2,000-page file | Found |
| Planted fraud ring in 600 closed claims | 14 of 14 claims found |
| Retrieval, right page first (P@1) | 0.711, up from 0.667 without the first layer and reranker |
| Retrieval, right page in top 10 (R@10) | 0.927 |
| Answers citing a correct page | 78.9% |
| Guardrail test cases | 30 of 30 correct; 0 of 90 normal questions blocked |
| Adjuster opening an SIU page | Refused (403) |
