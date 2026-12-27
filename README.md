# Cold-start recommendation on MovieLens-1M

CENG463 term project, group P29 (topic E5). We compare collaborative filtering, content embeddings and LLMs for new users and new films on one protocol: MovieLens-1M, Wikipedia plots and the [ColdRec](https://github.com/YuanchenBei/ColdRec) toolkit.

**Report:** [report/report_draft.md](report/report_draft.md) · **Result tables:** [results/tables/](results/tables/) · **Figures:** [results/figures/](results/figures/)

![k-curve](results/figures/fig_kcurve.png)

## Main findings
- **New users:** no method reliably beats item popularity until about five known interactions. At ten, averaging the MF embeddings of the known films beats popularity by 12% NDCG@20.
- **New films:** every content model is 4–8× better than random. The best content source depends on the model.
- **LLMs:** as a zero-shot ranker, Qwen2.5-7B reaches about half of popularity's NDCG@10. LLM-written film profiles improve one of the five item models (DeepMusic) on both data splits.

## Repository
| Path | Content |
|---|---|
| `src/data/` | content matrices, Wikipedia plots, LLM film profiles, few-shot splits |
| `src/models/` | few-shot baselines (popularity, content profile, MF fold-in, hybrids) |
| `src/llm/` | LLM ranking: candidate sets, prompts, notebook generator |
| `src/eval/`, `src/analysis/` | metrics, significance tests, tables, figures |
| `patches/coldrec/` | our patches to ColdRec commit 1108192 (described in report §3.4) |
| `notebooks/` | Colab notebooks for training and LLM inference (GPU; notes in Turkish) |
| `tests/` | unit and regression tests |

## Setup
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch pandas numpy scipy scikit-learn pytest requests \
    mwparserfromhell sentence-transformers matplotlib faiss-cpu
git clone https://github.com/YuanchenBei/ColdRec.git third_party/ColdRec
cd third_party/ColdRec && git checkout 1108192 && git am ../../patches/coldrec/*.patch && cd ../..
.venv/bin/python -m pytest -q tests/   # tests that need the data are skipped without it
```

**Data (not included, see "Data and licences"):**
- ColdRec's ML-1M (`movielens.zip` from [ColdRec's Drive folder](https://drive.google.com/drive/folders/13JJ25vf5dpFzxe1ITQYONrEIUAsB2ZU8)) → `third_party/ColdRec/data/movielens/`
- original [ML-1M](https://grouplens.org/datasets/movielens/1m/) → `data/raw/ml-1m/`
- `links.csv` of [ML-25M](https://grouplens.org/datasets/movielens/25m/) → `data/raw/links_ml25m.csv` (imdbId)

## Reproducing the results
**1. Content matrices (local)**
```bash
.venv/bin/python src/data/build_content.py movies          # data/processed/movies.csv
.venv/bin/python src/data/build_content.py genre_year      # data/content/genre_year.npy
.venv/bin/python src/data/fetch_wikipedia_plots.py         # data/processed/plots.csv (~1 h, cached)
.venv/bin/python src/data/build_content.py plot_bge        # data/content/plot_bge.npy
```

**2. Training and LLM inference (Colab, T4 GPU).** The notebooks use the Drive folder `MyDrive/ceng463_p29/`. Run them in this order, each in its own session.

| Notebook | What it does | Upload to Drive first |
|---|---|---|
| `colab_llm_enrich.ipynb` | LLM film profiles → `content/llm_enriched.npy` | `processed/movies.csv` |
| `colab_coldrec.ipynb` | leakage test, learning-rate search, item/user cold grids, export | `patches/coldrec/`, `content/*.npy` |
| `colab_llm_rank.ipynb` | LLM listwise ranking (300 users × 20 candidates) | `processed/movies.csv`, `llm_rank/candidates_s0_*.jsonl` |

`src/llm/make_candidates.py` writes the candidate sets. `src/llm/make_rank_notebook.py` generates `colab_llm_rank.ipynb`; run it again after changing `src/llm/llm_rank.py`.

**3. Analysis (local).** Download `export_for_local.zip` and `results/llm_rank/*.jsonl` (→ `results/llm_rank/`) from Drive.
```bash
# ColdRec grids
.venv/bin/python src/analysis/import_export.py ~/Downloads/export_for_local.zip
.venv/bin/python src/analysis/coldrec_results.py

# few-shot k-curve
.venv/bin/python src/data/fewshot_split.py third_party/ColdRec movielens --seed 42
.venv/bin/python src/models/fewshot_baselines.py --content genre_year plot_bge llm_enriched \
    --mf_item_emb data/emb/ml_s42_orig206_cold_user_MF_item_emb.pt --part test
.venv/bin/python src/data/fewshot_split.py third_party/ColdRec ml_s43 --seed 43
.venv/bin/python src/models/fewshot_baselines.py --dataset ml_s43 --seed 43 --content genre_year plot_bge llm_enriched \
    --mf_item_emb data/emb/ml_s43_orig206_cold_user_MF_item_emb.pt --part test
.venv/bin/python src/analysis/stats.py fewshot --seed 42   # and --seed 43

# LLM ranking
.venv/bin/python src/eval/eval_candidates.py --cands data/llm_rank/candidates_s0_uniform.jsonl \
    --llm results/llm_rank/qwen7b_k0.jsonl results/llm_rank/qwen7b_k3.jsonl results/llm_rank/qwen7b_k10.jsonl \
          results/llm_rank/qwen7b_k10_mask.jsonl results/llm_rank/qwen7b_k10_perm3.jsonl
.venv/bin/python src/eval/eval_candidates.py --cands data/llm_rank/candidates_s0_pop.jsonl \
    --llm results/llm_rank/qwen7b_k10_popneg.jsonl
.venv/bin/python src/analysis/stats.py llmrank

.venv/bin/python src/analysis/figures.py
```

## Data and licences
- MovieLens does not allow redistribution, so neither the ratings nor any file derived from them per user or film is in this repository. Only aggregate tables and figures are.
- Plot summaries come from English Wikipedia (CC BY-SA) and are not redistributed either.
- TMDB was not used: its terms forbid ML/AI use.
