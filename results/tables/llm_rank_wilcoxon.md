ndcg@10 on 300 cold users × 20 candidates; A vs B paired Wilcoxon, Holm over 14 tests (▲/▼ = A significantly better/worse at 0.05).

| A | B | negatives | a | b | diff | p_holm | sig |
|---|---|---|---|---|---|---|---|
| qwen7b_k0 k=0 | Pop k=0 | uniform | 0.358 | 0.675 | -0.317 | 3e-24 | ▼ |
| qwen7b_k3 k=3 | Pop k=3 | uniform | 0.311 | 0.675 | -0.364 | 2.1e-29 | ▼ |
| qwen7b_k10 k=10 | Pop k=10 | uniform | 0.319 | 0.675 | -0.355 | 2.1e-26 | ▼ |
| qwen7b_k0 k=0 | Random k=0 | uniform | 0.358 | 0.219 | +0.139 | 1.8e-06 | ▲ |
| qwen7b_k10 k=10 | Random k=10 | uniform | 0.319 | 0.219 | +0.100 | 0.0022 | ▲ |
| qwen7b_k10 k=10 | MF-avg k=10 | uniform | 0.319 | 0.692 | -0.373 | 4.3e-29 | ▼ |
| qwen7b_k3 k=3 | MF-avg k=3 | uniform | 0.311 | 0.616 | -0.305 | 2.4e-24 | ▼ |
| qwen7b_k10 k=10 | qwen7b_k0 k=0 | uniform | 0.319 | 0.358 | -0.039 | 0.26 |  |
| qwen7b_k10_mask k=10 | qwen7b_k10 k=10 | uniform | 0.233 | 0.319 | -0.086 | 0.00067 | ▼ |
| qwen7b_k10_perm3 k=10 | qwen7b_k10 k=10 | uniform | 0.351 | 0.319 | +0.032 | 0.29 |  |
| qwen7b_k10_mask k=10 | Random k=10 | uniform | 0.233 | 0.219 | +0.014 | 0.71 |  |
| qwen7b_k10_popneg k=10 | Pop k=10 | pop | 0.288 | 0.336 | -0.048 | 0.29 |  |
| qwen7b_k10_popneg k=10 | MF-avg k=10 | pop | 0.288 | 0.434 | -0.147 | 3.5e-07 | ▼ |
| qwen7b_k10_popneg k=10 | Random k=10 | pop | 0.288 | 0.227 | +0.061 | 0.071 |  |
