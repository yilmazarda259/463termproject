ndcg@20, content A vs content B at the same k (paired Wilcoxon, Holm-corrected over 24 tests; ▲/▼ = A significantly better/worse at 0.05).

| comparison | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| llm_enriched vs genre_year | 0.081 vs 0.067▲ | 0.097 vs 0.073▲ | 0.102 vs 0.086▲ | 0.118 vs 0.110 |
| llm_enriched vs plot_bge | 0.081 vs 0.089 | 0.097 vs 0.094 | 0.102 vs 0.087▲ | 0.118 vs 0.100▲ |
| llm_enriched+Pop(k) vs genre_year+Pop(k) | 0.373 vs 0.374 | 0.374 vs 0.376 | 0.376 vs 0.378 | 0.391 vs 0.394 |
| llm_enriched+Pop(k) vs plot_bge+Pop(k) | 0.373 vs 0.374 | 0.374 vs 0.379 | 0.376 vs 0.378 | 0.391 vs 0.387 |
| plot_bge vs genre_year | 0.089 vs 0.067▲ | 0.094 vs 0.073▲ | 0.087 vs 0.086 | 0.100 vs 0.110 |
| plot_bge+Pop(k) vs genre_year+Pop(k) | 0.374 vs 0.374 | 0.379 vs 0.376 | 0.378 vs 0.378 | 0.387 vs 0.394 |
