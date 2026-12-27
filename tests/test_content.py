"""Content matrices must satisfy the shared contract: (3706, d) float32, L2-normalised, ColdRec id order."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "data"))
from build_content import clean_title  # noqa: E402

CONTENT = os.path.join(ROOT, "data", "content")
NAMES = [n[:-4] for n in sorted(os.listdir(CONTENT))] if os.path.isdir(CONTENT) else []


@pytest.mark.parametrize("raw,clean", [
    ("Shawshank Redemption, The (1994)", "The Shawshank Redemption"),
    ("Toy Story (1995)", "Toy Story"),
    ("City of Lost Children, The (Cité des enfants perdus, La) (1995)", "The City of Lost Children"),
    ("Man with the Golden Gun, The (1974)", "The Man with the Golden Gun"),
])
def test_clean_title(raw, clean):
    assert clean_title(raw) == clean


@pytest.mark.skipif(not NAMES, reason="no content matrices built yet")
@pytest.mark.parametrize("name", NAMES)
def test_content_contract(name):
    X = np.load(os.path.join(CONTENT, f"{name}.npy"))
    assert X.shape[0] == 3706 and X.ndim == 2
    assert X.dtype == np.float32
    assert np.isfinite(X).all()
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-4)


def test_genre_year_matches_movies_dat():
    """Row k must describe the k-th smallest movieId: check genres of a few known films."""
    path = os.path.join(CONTENT, "genre_year.npy")
    movies = os.path.join(ROOT, "data", "processed", "movies.csv")
    if not (os.path.exists(path) and os.path.exists(movies)):
        pytest.skip("genre_year not built")
    mv = pd.read_csv(movies)
    genres = sorted({g for gs in mv.genres for g in gs.split("|")})
    X = np.load(path)
    for title in ["Toy Story", "The Shawshank Redemption"]:
        row = mv[mv.title == title].iloc[0]
        on = {genres[j] for j in np.nonzero(X[int(row["item"]), :len(genres)])[0]}
        assert on == set(row.genres.split("|")), (title, on)
