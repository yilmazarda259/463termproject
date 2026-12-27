NDCG@20 difference vs genre_year (same model, same seed); * = paired Wilcoxon, Holm-corrected over 30 tests, p<0.05.

| model | llm_enriched | orig206 | plot_bge |
|---|---|---|---|
| ALDI s42 | -0.013* | -0.005* | -0.020* |
| ALDI s43 | -0.000 | +0.005* | -0.004* |
| DeepMusic s42 | +0.039* | +0.070* | +0.023* |
| DeepMusic s43 | +0.050* | +0.081* | -0.029* |
| DropoutNet s42 | +0.039* | +0.042* | -0.004 |
| DropoutNet s43 | -0.021* | +0.017* | +0.004* |
| Heater s42 | -0.006* | +0.013* | -0.006* |
| Heater s43 | +0.067* | +0.072* | +0.064* |
| KNN s42 | -0.017* | -0.017* | -0.028* |
| KNN s43 | -0.027* | -0.017* | +0.002 |
