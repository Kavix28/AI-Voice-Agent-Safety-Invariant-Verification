Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Kavyansh Kapoor
Institution & Roll Identifier: VIT Bhopal University | 23BCE11762
GitHub Repository Link: https://github.com/Kavix28/AI-Voice-Agent-Safety-Invariant-Verification
Target Commit Hash: 2c9b82feeffbe1b6a56397634048f97d20358036

## 1. Problem Definition
AI voice agents handling 100,000+ daily financial calls (KYC, debt recovery, wealth advisory) face severe regulatory risks: RBI/SEBI breaches (guaranteed-return mis-selling, coercive threats), raw PII exposure (Aadhaar, PAN, cards), and multi-turn prompt injections. Running large LLMs inline per turn violates latency budgets and determinism. I engineered a deterministic, mathematically verifiable safety pipeline enforcing strict compliance, privacy, and concurrency invariants at scale.

## 2. Solution Approach with Use Case
Each streaming ASR turn enters my verification engine before response commitment:
1. **Tier 1 Deterministic Guardrail (<0.1 ms):** Scrubs Indian KYC PII in linear time using Verhoeff Aadhaar, Luhn Card, PAN, CVV, and email-safe UPI matchers, while blocking RBI/SEBI violations via a compositional phrase-AST with negation/disclaimer guards.
2. **Tier 2 Semantic & Drift Scorer (<0.3 ms):** Evaluates redacted turns via pre-baked word + character TF-IDF, `TruncatedSVD`, calibrated `LogisticRegression`, centroid cosine margin, and NLI axiom-contradiction scoring to catch Hinglish coercion and jailbreaks.
3. **Tier 3 LangGraph Escalation:** Routes ambiguous turns (`0.30 <= risk_score < 0.80`) through a stateful 4-node `LangGraph` `StateGraph` (`context_aggregator` -> `policy_cross_examiner` -> `remediation_synthesizer` -> `ledger_committer`).
4. **Trade-Off Rationale:** Resolving >99% of clear turns in Tiers 1–2 preserves sub-millisecond p95 latency and offline determinism while reserving graph reasoning for borderline cases.

## 3. User Interface Design
I built a single-page telemetry dashboard (`src/dashboard/index.html`, served at `/` via FastAPI) displaying live audit verdicts, decision rationale explanations, p50/p95/p99 latency gauges, tier routing breakdown, and redacted alerts via `/v1/metrics` and `/v1/audit/turn` without exposing raw PII.

## 4. System Architecture & Technical Approach
Each `CallTurn` uses a strict Pydantic v2 schema (`extra="forbid"`). Tier 1 combines single-pass $O(n)$ regexes with check-digit automata (Verhoeff dihedral $D_5$ table for Aadhaar; Luhn mod-10 for cards) so benign 12-digit loan IDs avoid false redactions. Tier 2 projects sparse word/subword (`char_wb` 3–5) features into a 96-dim `C`-contiguous LSA manifold for fast dot-product inference alongside cosine NLI contradiction against regulatory axioms and bounded historical drift (`t < turn_index`). Tier 3 compiles a deterministic `LangGraph` `StateGraph` backed by an async-safe append-only `AuditLedger` with SHA-256 hash chaining.

## 5. Invariants, Concurrency & Edge Conditions
- **Zero Raw PII Persistence:** Scrubbing runs before verdict construction and ledger writes; verified across 500 Hypothesis property-based fuzz payloads (Verhoeff Aadhaar, PAN, Card).
- **Idempotency & Concurrency Safety:** Ledger entries are keyed by `(call_id, turn_index, transcript_sha256)` under `threading.RLock`; 1,000 concurrent async duplicates commit exactly 1 entry.
- **Deterministic Replay Parity:** Wall-clock `latency_ms` is excluded from canonical hashes, guaranteeing bit-for-bit identical risk scores, actions, and hash chains on replay.
- **Adversarial & ReDoS Edge Cases:** Tested against 10,000-character backtracking payloads, Hinglish threats, corporate emails (`@go-yubi.com`) colliding with UPI patterns, and multi-turn prompt injections.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated in an offline Docker container (`--network=none`, 42 s total including `pytest` + 100k simulation) on 100,000 synthetic turns (82% clean servicing, 8% valid/invalid KYC, 6% Hinglish breaches, 4% prompt-injection/ReDoS):
- **Throughput:** 100,000 calls processed in **29.97 s** (**3,336.3 calls/sec**); Peak RSS **613.7 MB**.
- **Latency Percentiles:** p50 **0.207 ms**, p95 **0.337 ms**, p99 **0.989 ms** (ReDoS 10k-char p95 <15 ms).
- **Accuracy & Routing:** Precision **1.0000**, Recall **1.0000**, F1 **1.0000**, Critical Violation FNR **0.00% (0/14,000)**, Raw PII Leaks **0**. Tier 1 resolved 12,500 turns, Tier 2 resolved 86,750, and Tier 3 audited 750.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Pre-baked `char_wb` TF-IDF + SVD + NLI scoring achieves >3,300 calls/sec CPU throughput offline, trading off deep zero-overlap synonym comprehension provided by neural transformers.
- **10x Scale Bottleneck & Remediation:** At 1M+ daily calls across replicas, in-process locks and full-chain verification in `AuditLedger` bottleneck single nodes. Remediation: partition streams by `call_id` over Kafka, store redacted audit records in partitioned PostgreSQL, and run a quantized multilingual MiniLM ONNX model solely on the <1% Tier 3 path.

## 8. AI Assistance Audit Log (Mandatory)
- **Human Ownership & AI Role:** I independently designed the 3-tier cascading architecture, mathematical check-digit invariants, speaker-asymmetry policies, and verification strategy. I used AI tools (Google Gemini and Antigravity IDE) solely as a productivity aid for FastAPI/dashboard boilerplate scaffolding, repetitive unit/fuzz test expansion, and wording review.
- **Manual Diagnosis & Fixes of AI-Generated Flaws:** Through manual adversarial testing, I caught and fixed three defects in AI-assisted drafts: (1) the initial UPI regex falsely redacted corporate emails (`compliance.desk@go-yubi.com`), resolved via strict domain boundaries; (2) initial SHA-256 ledger payloads included wall-clock `latency_ms`, breaking deterministic replay parity under concurrency; and (3) paraphrased coercion/asset-seizure phrases bypassed early lexical rules, resolved by engineering compositional AST lookback guards and speaker-specific escalation rules.
