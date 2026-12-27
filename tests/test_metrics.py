"""Our per-user metrics must reproduce ColdRec's ranking_evaluation exactly."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
sys.path.insert(0, os.path.join(ROOT, "third_party", "ColdRec"))
from metrics import per_user_metrics, summarize, topn_from_scores  # noqa: E402
from util.evaluator import ranking_evaluation  # noqa: E402


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_coldrec(seed):
    rng = np.random.default_rng(seed)
    n_items, users = 200, range(60)
    truth = {u: set(rng.choice(n_items, size=rng.integers(1, 40), replace=False).tolist()) for u in users}
    ranked = {u: rng.permutation(n_items)[:20].tolist() for u in users}
    for n in (10, 20):
        ours = summarize(per_user_metrics(ranked, truth, n))
        origin = {u: {i: 1 for i in truth[u]} for u in users}
        res = {u: [(i, 0.0) for i in ranked[u]] for u in users}
        _, perf = ranking_evaluation(origin, res, [n])
        hr, prec, rec, ndcg = perf[0]
        assert ours["recall"] == pytest.approx(rec, abs=1e-5)   # ColdRec rounds to 5 decimals
        assert ours["ndcg"] == pytest.approx(ndcg, abs=1e-5)


def test_topn_excludes_and_orders():
    scores = np.array([0.1, 0.9, 0.5, 0.8, 0.3])
    assert topn_from_scores(scores, np.arange(5), {1}, 3) == [3, 2, 4]
