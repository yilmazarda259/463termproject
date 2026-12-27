ndcg@20, content A vs content B at the same k (paired Wilcoxon, Holm-corrected over 24 tests; ▲/▼ = A significantly better/worse at 0.05).

| comparison | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| llm_enriched vs genre_year | 0.086 vs 0.071▲ | 0.110 vs 0.081▲ | 0.103 vs 0.088▲ | 0.122 vs 0.112 |
| llm_enriched vs plot_bge | 0.086 vs 0.088 | 0.110 vs 0.100 | 0.103 vs 0.096 | 0.122 vs 0.105▲ |
| llm_enriched+Pop(k) vs genre_year+Pop(k) | 0.408 vs 0.404 | 0.409 vs 0.412 | 0.412 vs 0.410 | 0.422 vs 0.433▼ |
| llm_enriched+Pop(k) vs plot_bge+Pop(k) | 0.408 vs 0.406 | 0.409 vs 0.403 | 0.412 vs 0.405 | 0.422 vs 0.416 |
| plot_bge vs genre_year | 0.088 vs 0.071▲ | 0.100 vs 0.081▲ | 0.096 vs 0.088 | 0.105 vs 0.112 |
| plot_bge+Pop(k) vs genre_year+Pop(k) | 0.406 vs 0.404 | 0.403 vs 0.412▼ | 0.405 vs 0.410 | 0.416 vs 0.433▼ |
