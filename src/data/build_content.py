"""Item-content matrices for ColdRec, in ColdRec item-id order.

ColdRec item id k == k-th smallest MovieLens movieId present in ml-1m/ratings.dat (verified row-for-row).
Every matrix written here: shape (3706, d), float32, rows L2-normalised.

  python src/data/build_content.py movies      # data/processed/movies.csv (id order, title, year, genres, imdbId)
  python src/data/build_content.py genre_year  # data/content/genre_year.npy
  python src/data/build_content.py plot_bge    # data/content/plot_bge.npy (needs data/processed/plots.csv)
  python src/data/build_content.py llm_enriched  # data/content/llm_enriched.npy (needs data/processed/llm_profiles.csv)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
CONTENT = os.path.join(ROOT, "data", "content")
N_ITEMS = 3706
EMB_MODEL = "BAAI/bge-base-en-v1.5"


def l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def save(name, X):
    assert X.shape[0] == N_ITEMS, X.shape
    assert np.isfinite(X).all()
    os.makedirs(CONTENT, exist_ok=True)
    np.save(os.path.join(CONTENT, f"{name}.npy"), l2norm(X))
    print(f"{name}: {X.shape} -> data/content/{name}.npy")


def clean_title(t):
    """'Shawshank Redemption, The (1994)' -> 'The Shawshank Redemption'; also handles ', A' / ', An' and aka parts."""
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)
    t = re.sub(r"\s*\(a\.k\.a\..*?\)", "", t)
    t = re.sub(r"\s*\([^)]*\)\s*$", "", t)  # trailing alt-language title
    m = re.match(r"^(.*), (The|A|An|Les|La|Le|Il|Das|Der|Die|El|L')$", t)
    return f"{m.group(2)} {m.group(1)}".replace("L' ", "L'") if m else t


def movies():
    r = pd.read_csv(os.path.join(RAW, "ml-1m", "ratings.dat"), sep="::", engine="python", names=["u", "i", "s", "t"])
    ids = sorted(r.i.unique())
    assert len(ids) == N_ITEMS
    mv = pd.read_csv(os.path.join(RAW, "ml-1m", "movies.dat"), sep="::", engine="python",
                     names=["movieId", "raw_title", "genres"], encoding="latin-1").set_index("movieId").loc[ids]
    links = pd.read_csv(os.path.join(RAW, "links_ml25m.csv")).set_index("movieId")
    df = pd.DataFrame({"item": np.arange(N_ITEMS), "movieId": ids})
    df["raw_title"] = mv.raw_title.values
    df["title"] = [clean_title(t) for t in df.raw_title]
    df["year"] = df.raw_title.str.extract(r"\((\d{4})\)\s*$")[0].astype(int).values
    df["genres"] = mv.genres.values
    df["imdbId"] = df.movieId.map(links.imdbId).astype("Int64")
    df["n_ratings"] = df.movieId.map(r.i.value_counts()).values
    os.makedirs(PROC, exist_ok=True)
    df.to_csv(os.path.join(PROC, "movies.csv"), index=False)
    print(f"movies.csv: {len(df)} rows, imdbId coverage {df.imdbId.notna().mean():.1%}")
    return df


def load_movies():
    return pd.read_csv(os.path.join(PROC, "movies.csv"))


def genre_year():
    df = load_movies()
    genres = sorted({g for gs in df.genres for g in gs.split("|")})
    G = np.array([[g in gs.split("|") for g in genres] for gs in df.genres], dtype=np.float32)
    Y = pd.get_dummies(df.year).values.astype(np.float32)
    print(f"{len(genres)} genres + {Y.shape[1]} year columns")
    save("genre_year", np.hstack([G, Y]))


def embed(texts, batch_size=64):
    from sentence_transformers import SentenceTransformer
    import torch
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(EMB_MODEL, device=device)
    return model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)


def fallback_text(row):
    return f"{row.title} ({row.year}). Genres: {row.genres.replace('|', ', ')}."


def plot_bge():
    df = load_movies().merge(pd.read_csv(os.path.join(PROC, "plots.csv"))[["item", "plot"]].rename(columns={"plot": "plot_text"}), on="item", how="left")
    has = df["plot_text"].fillna("").str.len() > 0
    # bge works best on <=512 tokens; the plot already is the main signal, title/genres anchor short plots
    texts = [f"{fallback_text(r)} Plot: {r.plot_text}" if h else fallback_text(r) for r, h in zip(df.itertuples(), has)]
    print(f"plot coverage: {has.mean():.1%} ({has.sum()}/{len(df)}); others use title+year+genres")
    save("plot_bge", embed(texts))
    df.assign(has_plot=has)[["item", "has_plot"]].to_csv(os.path.join(PROC, "plot_coverage.csv"), index=False)


def llm_enriched():
    df = load_movies().merge(pd.read_csv(os.path.join(PROC, "llm_profiles.csv"))[["item", "profile"]], on="item", how="left")
    has = df.profile.fillna("").str.len() > 0
    print(f"LLM profile coverage: {has.mean():.1%}")
    texts = [f"{fallback_text(r)} {r.profile}" if h else fallback_text(r) for r, h in zip(df.itertuples(), has)]
    save("llm_enriched", embed(texts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["movies", "genre_year", "plot_bge", "llm_enriched"])
    {"movies": movies, "genre_year": genre_year, "plot_bge": plot_bge, "llm_enriched": llm_enriched}[ap.parse_args().what]()
