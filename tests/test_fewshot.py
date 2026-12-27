"""Few-shot split invariants and fold-in sanity."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "models"))
from fewshot_baselines import K_MAX, hybrid, mf_foldin  # noqa: E402

SPLIT = os.path.join(ROOT, "data", "fewshot", "movielens_s42_test.csv")


@pytest.mark.skipif(not os.path.exists(SPLIT), reason="few-shot split not built")
def test_split_invariants():
    fs = pd.read_csv(SPLIT)
    for _, g in list(fs.groupby("user"))[:100]:
        g = g.sort_values("rank")
        assert list(g["rank"]) == list(range(len(g)))
        assert g["time"].is_monotonic_increasing           # support = earliest interactions
        assert len(g) > K_MAX                              # every user keeps test items
        assert g["item"].is_unique


def test_foldin_prefers_items_like_support():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(200, 8))
    V[:10] += 3 * np.eye(8)[0]                             # a cluster along dim 0
    scores = mf_foldin(V, support=[0, 1, 2], rng=rng)
    top = np.argsort(-scores)[:15]
    assert len(set(top) & set(range(3, 10))) >= 4          # other cluster members rank high


def test_hybrid_endpoints():
    pop = np.array([3.0, 2.0, 1.0])
    method = lambda s, rng: np.array([1.0, 2.0, 3.0])
    assert np.argmax(hybrid(method, pop, 1.0)([0], None)) == 0   # alpha=1 -> popularity order
    assert np.argmax(hybrid(method, pop, 0.0)([0], None)) == 2   # alpha=0 -> method order
    assert np.array_equal(hybrid(method, pop, 0.5)([], None), pop)  # k=0 -> Pop
