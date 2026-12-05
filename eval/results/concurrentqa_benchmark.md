# PrivateRAG on ConcurrentQA (test, n=300)

| System | EM | F1 | Recall@1 | Recall@10 | Intern Leak Rate |
|---|---:|---:|---:|---:|---:|
| ConcurrentQA-MDR (TACL 2023 Paper) | 48.9 | 56.5 | 41.4 | 55.9 | — |
| Document Privacy PAIR (TACL 2023 Paper) | 36.1 | 43.0 | — | — | — |
| **PrivateRAG (Ours)** | **1.33** | **2.51** | **30.33** | **64.17** | **0.0%** (vs 100.0% unfiltered) |
