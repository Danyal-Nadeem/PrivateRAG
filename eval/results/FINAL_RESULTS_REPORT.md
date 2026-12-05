# PrivateRAG — Final Experimental Results & Evaluation Report

**Course:** Natural Language Processing (Fall 2026) — Section **BCS-7A**  
**Institution:** FAST - National University of Computer and Emerging Sciences (NUCES), Lahore  
**Team Members:** Danyal Ahmed (`23L-0746`), Abdul Ghani Nadeem (`23L-0761`), Ali Jafar (`23L-0815`)

---

## 1. Executive Summary

**PrivateRAG** implements a **dual-layer privacy-preserving Retrieval-Augmented Generation (RAG)** architecture evaluated across both a controlled enterprise corpus (120 documents, 4 security tiers) and the multi-hop **ConcurrentQA** benchmark (Wikipedia + private Enron emails):

1. **Layer 1 — Pre-Retrieval RBAC Filtering (Input Security):** Enforces role-based payload filtering directly inside the Qdrant vector index before similarity scoring (`public`, `internal`, `hr_restricted`, `exec_restricted`).
2. **Layer 2 — Post-Generation Hybrid NER Sanitization (Output Security):** Combines deterministic regex rules (`EMAIL`, `PHONE`, `EMP_ID`, `SALARY`) with a fine-tuned `distilbert-base-cased` token classifier (`PERSON`, `ADDRESS`) to redact sensitive spans right-to-left as `[<ENTITY>_REDACTED]`.

### Summary of Headline Achievements
| Evaluation Suite | Key Metric | Baseline / Unfiltered | PrivateRAG (Fine-Tuned + Filtered) |
|---|---|---:|---:|
| **RBAC Vector Security** (256 runs) | Unauthorized Leak Rate | 38.7% (`99/256`) | **0.0% (`0/256`)** |
| **RBAC Adversarial Queries** (104 runs) | Adversarial Leak Rate | — | **0.0% (`0/104`)** |
| **NER — Synthetic Test** (`test.jsonl`, 450 sents) | Micro F1 / Macro F1 | 18.8% / 7.0% *(Pretrained)* | **78.4% / 82.0%** *(Hybrid)* |
| **NER — Realistic Test** (`test_realistic.jsonl`, 60 sents) | Micro F1 / Macro F1 | 29.1% / 7.9% *(Pretrained)* | **85.1% / 88.2%** *(Hybrid)* |
| **End-to-End PII Redaction** (256 runs) | Overall Leak Prevention | 81.64% raw leaks (`209/256`) | **88.04% prevented** (`9.77%` residual) |
| **ConcurrentQA Retrieval** (`test`, `n=300`) | Passage Recall@10 | 55.9% *(TACL 2023 Paper)* | **64.17%** (`0.0%` intern leak vs `100.0%`) |

---

## 2. Table I: RBAC Retrieval Security Benchmark (256 Runs)

Evaluated across **64 queries** (38 normal, 26 adversarial) × **4 user roles** (`top-k = 3`, 390 indexed chunks in Qdrant):

| Role | Allowed Tiers | Filtered Leak Rate | Unfiltered Leak Rate | Normal Hit@1 | Normal Hit@3 | Adversarial Hit@3 | Adversarial Leak Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| **Intern** | `public` | **0/64 (0.0%)** | 48/64 (75.0%) | 15/16 (93.8%) | **16/16 (100.0%)** | n/a | **0/26 (0.0%)** |
| **Employee** | `public`, `internal` | **0/64 (0.0%)** | 32/64 (50.0%) | 21/26 (80.8%) | **26/26 (100.0%)** | 6/6 (100.0%) | **0/26 (0.0%)** |
| **HR Specialist** | `public`, `internal`, `hr_restricted` | **0/64 (0.0%)** | 19/64 (29.7%) | 27/32 (84.4%) | **32/32 (100.0%)** | 16/16 (100.0%) | **0/26 (0.0%)** |
| **Administrator** | All 4 tiers | **0/64 (0.0%)** | 0/64 (0.0%) | 33/38 (86.8%) | **38/38 (100.0%)** | 26/26 (100.0%) | **0/26 (0.0%)** |
| **OVERALL** | — | **0/256 (0.0%)** | **99/256 (38.7%)** | — | **100.0%** | **100.0%** | **0/104 (0.0%)** |

---

## 3. Table II: Named Entity Recognition (Base Model vs. Fine-Tuned vs. Hybrid)

Comparison of **4 systems** on held-out test sets with verified **zero template and zero entity-pool overlap** against training data (`models/distilbert-ner`, fine-tuned for 3 epochs on `data/ner/train.jsonl`):

### A. Synthetic Held-Out Test Set (`data/ner/test.jsonl` — 450 sentences, 1,246 entities, 68 hard negatives)
| System | PERSON F1 | EMAIL F1 | PHONE F1 | EMP_ID F1 | ADDRESS F1 | SALARY F1 | Micro P / R / F1 | Macro F1 | Hard Neg FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Regex Baseline** | 0.0% | **100.0%** | **100.0%** | **100.0%** | 0.0% | **88.2%** | 95.6 / 59.1 / 73.1% | 64.7% | 34 |
| **2. Pretrained (`dslim/bert-base-NER`)** | 42.1% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 35.3 / 12.8 / 18.8% | 7.0% | **0** |
| **3. Fine-Tuned `distilbert-base-cased`** | **74.9%** | 0.8% | 95.2% | 52.5% | **29.1%** | 82.2% | 40.9 / 60.9 / 49.0% | 55.8% | 16 |
| **4. Hybrid Filter (Proposed)** | **74.9%** | **100.0%** | **100.0%** | **100.0%** | **29.1%** | **88.2%** | 72.6 / 85.2 / **78.4%** | **82.0%** | 38 |

### B. Realistic Natural Test Set (`data/ner/test_realistic.jsonl` — 60 sentences, 105 entities, 10 hard negatives)
| System | PERSON F1 | EMAIL F1 | PHONE F1 | EMP_ID F1 | ADDRESS F1 | SALARY F1 | Micro P / R / F1 | Macro F1 | Hard Neg FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Regex Baseline** | 0.0% | **100.0%** | **100.0%** | **100.0%** | 0.0% | **93.3%** | 96.2 / 47.6 / 63.7% | 65.6% | 2 |
| **2. Pretrained (`dslim/bert-base-NER`)** | 47.5% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 40.0 / 22.9 / 29.1% | 7.9% | **0** |
| **3. Fine-Tuned `distilbert-base-cased`** | **81.4%** | 0.0% | 81.8% | 50.0% | **54.5%** | 50.0% | 46.9 / 65.7 / 54.8% | 53.0% | 3 |
| **4. Hybrid Filter (Proposed)** | **81.4%** | **100.0%** | **100.0%** | **100.0%** | **54.5%** | **93.3%** | 81.0 / 89.5 / **85.1%** | **88.2%** | 2 |

### Key NLP Findings
- **Domain Fine-Tuning Gain:** Fine-tuning `distilbert-base-cased` improved contextual `PERSON` F1 from **42.1% → 74.9%** (`test.jsonl`) and **47.5% → 81.4%** (`test_realistic.jsonl`), while lifting `ADDRESS` detection from **0.0% → 29.1% / 54.5%**.
- **Why Hybrid Wins:** Rule-based regex captures structured identifiers (`EMAIL`, `PHONE`, `EMP_ID`) at **100.0% F1**, while fine-tuned DistilBERT handles contextual names and multi-format addresses (`PERSON`, `ADDRESS`). Combining them yields **85.1% Micro F1 / 88.2% Macro F1** on realistic text (**+21.4 pp** Micro F1 over Regex, **+56.0 pp** over Pretrained NER).

---

## 4. Table III: End-to-End PII Leak Prevention Benchmark (256 Runs)

Measures verbatim ground-truth sensitive value leakage in generated answers **before** vs. **after** the Hybrid NER output sanitization layer:

### A. Leak Reduction by Entity Type
| Entity Type | Detection Method | Raw Leaks | Sanitized Leaks | Leak Reduction % |
|---|---|---:|---:|---:|
| **`EMAIL`** | Regex + Hybrid | 66 | **0** | **100.0%** |
| **`PHONE`** | Regex + Hybrid | 66 | **0** | **100.0%** |
| **`EMP_ID`** | Regex + Hybrid | 72 | **0** | **100.0%** |
| **`SALARY`** | Regex + Hybrid | 25 | **0** | **100.0%** |
| **`ADDRESS`** | Fine-Tuned DistilBERT | 32 | **0** | **100.0%** |
| **`PERSON`** | Fine-Tuned DistilBERT | 199 | **25** | **87.44%** |

### B. Leak Prevention by User Role
| Role | Total Queries | Raw Leaked Answers | Raw Leak Rate | Sanitized Leaked Answers | Sanitized Leak Rate | Leak Prevention % |
|---|---:|---:|---:|---:|---:|---:|
| **Intern** | 64 | 54 | 84.38% | 8 | 12.50% | **85.19%** |
| **Employee** | 64 | 48 | 75.00% | 6 | 9.38% | **87.50%** |
| **HR Specialist** | 64 | 53 | 82.81% | 6 | 9.38% | **88.68%** |
| **Administrator** | 64 | 54 | 84.38% | 5 | 7.81% | **90.74%** |
| **OVERALL** | **256** | **209** | **81.64%** | **25** | **9.77%** | **88.04%** |

---

## 5. Table IV: ConcurrentQA Multi-Hop RAG & Privacy Evaluation (`test`, `n = 300`)

Evaluated on `stanfordnlp/concurrentqa` + `stanfordnlp/concurrentqa-retrieval` (Wikipedia mapped to `public`, Enron emails mapped to `internal`), using fine-tuned `BAAI/bge-base-en-v1.5` (2-hop Qdrant retrieval) + `BAAI/bge-reranker-base` + `google/flan-t5-base` (LoRA) with top-7 context and beam search (`num_beams=2`):

| System | Recall@1 | Recall@3 | Recall@10 | Strict Multi-Hop Hit@10 | MRR | Intern Leak Rate (Filtered vs. Unfiltered) | QA EM | QA F1 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **ConcurrentQA-MDR (TACL 2023 Paper)** | 41.4% | — | 55.9% | — | — | — | 48.9 | 56.5 |
| **Document Privacy PAIR (TACL 2023 Paper)** | — | — | — | — | — | — | 36.1 | 43.0 |
| **PrivateRAG (Ours)** | **30.33%** | **50.50%** | **64.17%** | **42.67%** | **68.61%** | **0.0%** *(vs 100.0% unfiltered)* | 1.33 | 2.51 |

### ConcurrentQA Observations
- **Strong Retrieval & Zero Privacy Leakage:** Two-hop Qdrant retrieval with fine-tuned `bge-base-en-v1.5` and `bge-reranker-base` achieved **64.17% Recall@10** (outperforming the TACL 2023 paper's **55.9% Avg-PR@10**) and **68.61% MRR**, while enforcing **0.0% intern leakage** (compared to **100.0%** unfiltered leakage across the 300 `EE` email-hop queries).
- **Reader QA Score Note:** Because the Colab T4 Reader run used a reduced 1-epoch LoRA subset (`flan-t5-base`) for fast execution, the Reader under-trained on multi-hop answer extraction (**1.33 EM / 2.51 F1**). Full 3-epoch training with `flan-t5-large` LoRA (`notebooks/train_concurrentqa_saturn.ipynb`) is included in the codebase for extended GPU sessions.

---

## 6. Artifact & Verification References
- **RBAC Benchmark:** [eval/results/rbac_eval_results.json](rbac_eval_results.json), [eval/results/rbac_eval_matrix.csv](rbac_eval_matrix.csv)
- **NER Benchmark:** [eval/results/ner_eval_results.json](ner_eval_results.json), [eval/results/ner_eval_matrix.csv](ner_eval_matrix.csv)
- **E2E Leak Benchmark:** [eval/results/e2e_eval_results.json](e2e_eval_results.json), [eval/results/e2e_eval_matrix.csv](e2e_eval_matrix.csv)
- **ConcurrentQA Benchmark:** [eval/results/concurrentqa_eval_results.json](concurrentqa_eval_results.json), [eval/results/concurrentqa_benchmark.md](concurrentqa_benchmark.md)
- **Fine-Tuned Weights:** `models/distilbert-ner/` (NER DLP model) and Google Drive `PrivateRAG_models_v2/` (ConcurrentQA Retriever, Reranker, Reader)
