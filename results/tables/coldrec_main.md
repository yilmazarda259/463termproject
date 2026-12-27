## Item cold-start: cold-test NDCG@20 (mean over seeds ± half range)

| model | (no content) | genre_year | llm_enriched | orig206 | plot_bge |
|---|---|---|---|---|---|
| ALDI |  | 0.161 ±0.002 | 0.155 ±0.005 | 0.161 ±0.003 | 0.149 ±0.006 |
| DeepMusic |  | 0.168 ±0.018 | 0.212 ±0.024 | 0.243 ±0.024 | 0.165 ±0.007 |
| DropoutNet |  | 0.118 ±0.022 | 0.127 ±0.007 | 0.148 ±0.010 | 0.118 ±0.026 |
| Heater |  | 0.144 ±0.006 | 0.175 ±0.030 | 0.187 ±0.023 | 0.173 ±0.029 |
| KNN |  | 0.156 ±0.008 | 0.134 ±0.012 | 0.139 ±0.008 | 0.143 ±0.007 |
| Random | 0.029 ±0.001 |  |  |  |  |

## Item cold-start: cold-test Recall@20

| model | (no content) | genre_year | llm_enriched | orig206 | plot_bge |
|---|---|---|---|---|---|
| ALDI |  | 0.167 ±0.003 | 0.159 ±0.002 | 0.169 ±0.003 | 0.147 ±0.002 |
| DeepMusic |  | 0.173 ±0.015 | 0.205 ±0.015 | 0.232 ±0.023 | 0.168 ±0.007 |
| DropoutNet |  | 0.116 ±0.013 | 0.121 ±0.003 | 0.147 ±0.000 | 0.106 ±0.025 |
| Heater |  | 0.137 ±0.005 | 0.147 ±0.017 | 0.178 ±0.006 | 0.155 ±0.025 |
| KNN |  | 0.150 ±0.004 | 0.123 ±0.012 | 0.130 ±0.007 | 0.129 ±0.005 |
| Random | 0.027 ±0.001 |  |  |  |  |

## User cold-start (k=0): cold-test NDCG@20

| model | (no content) | orig206 |
|---|---|---|
| DeepMusic |  | 0.460 ±0.019 |
| DropoutNet |  | 0.434 ±0.018 |
| Heater |  | 0.422 ±0.024 |
| KNN |  | 0.454 ±0.015 |
| Pop | 0.452 ±0.015 |  |
| Random | 0.043 ±0.000 |  |

## User cold-start (k=0): cold-test Recall@20

| model | (no content) | orig206 |
|---|---|---|
| DeepMusic |  | 0.085 ±0.000 |
| DropoutNet |  | 0.079 ±0.001 |
| Heater |  | 0.076 ±0.003 |
| KNN |  | 0.084 ±0.001 |
| Pop | 0.084 ±0.000 |  |
| Random | 0.005 ±0.000 |  |

## User cold (k=0): model vs Pop (ndcg@20, paired Wilcoxon, Holm; ▲/▼ significant at 0.05)

| model | seed | model_score | pop | diff | rel | p_holm | sig |
|---|---|---|---|---|---|---|---|
| DeepMusic | 42 | 0.4783 | 0.4671 | 0.0113 | +2.4% | 0.043 | ▲ |
| DeepMusic | 43 | 0.4410 | 0.4362 | 0.0048 | +1.1% | 0.317 |  |
| DropoutNet | 42 | 0.4517 | 0.4671 | -0.0154 | -3.3% | 0.0161 | ▼ |
| DropoutNet | 43 | 0.4165 | 0.4362 | -0.0197 | -4.5% | 6.95e-05 | ▼ |
| Heater | 42 | 0.4459 | 0.4671 | -0.0212 | -4.5% | 2.49e-06 | ▼ |
| Heater | 43 | 0.3983 | 0.4362 | -0.0380 | -8.7% | 4.41e-20 | ▼ |
| KNN | 42 | 0.4688 | 0.4671 | 0.0018 | +0.4% | 0.317 |  |
| KNN | 43 | 0.4395 | 0.4362 | 0.0032 | +0.7% | 0.317 |  |

## User cold (k=0): zip-less user content vs full (ndcg@20, paired Wilcoxon, Holm)

| model | seed | nozip | full | diff | p_holm |
|---|---|---|---|---|---|
| DeepMusic | 42 | 0.4777 | 0.4783 | -0.0006 | 1 |
| DropoutNet | 42 | 0.4626 | 0.4517 | 0.0110 | 0.269 |
| Heater | 42 | 0.4344 | 0.4459 | -0.0115 | 0.306 |
| KNN | 42 | 0.4686 | 0.4688 | -0.0002 | 1 |
