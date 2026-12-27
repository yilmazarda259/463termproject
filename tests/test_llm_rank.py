"""D1a: LLMRank parser, candidate-file invariants, user-id mapping and a mock end-to-end run."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "llm"))
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
from llm_rank import borda, main as rank_main, parse_ranking  # noqa: E402

COLDREC = os.path.join(ROOT, "third_party", "ColdRec")
ML = os.path.join(COLDREC, "data", "movielens", "movielens.csv")
RAW = os.path.join(ROOT, "data", "raw", "ml-1m")
SPLIT = os.path.join(ROOT, "data", "fewshot", "movielens_s42_test.csv")
MOVIES = os.path.join(ROOT, "data", "processed", "movies.csv")
HAVE_DATA = all(os.path.exists(p) for p in [ML, RAW, SPLIT, MOVIES])
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="MovieLens / few-shot data not available")


# ------------------------------------------------------------------------------------------------ parser
def test_parse_clean():
    text = "\n".join(f"[{i}] Movie {i}" for i in [3, 1, 2] + list(range(4, 21)))
    rank, n = parse_ranking(text)
    assert n == 20 and rank[:3] == [2, 0, 1] and sorted(rank) == list(range(20))


def test_parse_duplicates_and_out_of_range():
    rank, n = parse_ranking("[5] A\n[5] A again\n[0] zero\n[21] too big\n[2] B\n[99] x")
    assert n == 2
    assert rank[:2] == [4, 1]
    assert rank[2:] == [i for i in range(20) if i not in (4, 1)]       # missing ones in given order


def test_parse_free_text_brackets():
    rank, n = parse_ranking("I think you would enjoy [7] most, followed by [3] and then [12].")
    assert n == 3 and rank[:3] == [6, 2, 11]


def test_parse_leading_number_fallback():
    rank, n = parse_ranking("Here is my ranking:\n4. Heat (1995)\n2) Casino (1995)\n2001: A Space Odyssey\n17 - X")
    assert n == 3 and rank[:3] == [3, 1, 16]


def test_parse_empty():
    for t in ["", None, "Sorry, I cannot help with that."]:
        rank, n = parse_ranking(t)
        assert n == 0 and rank == list(range(20))


def test_borda():
    assert borda([[1, 2, 3], [2, 1, 3], [2, 3, 1]], n=3) == [2, 1, 3]
    assert borda([[1, 2], [2, 1]], n=2) == [1, 2]                         # tie -> first ranking


# ------------------------------------------------------------------------------------------------ candidates
@pytest.fixture(scope="module")
def cand_rows():
    from make_candidates import build
    return {neg: build(seed=0, neg=neg, n_users=300) for neg in ["uniform", "pop"]}


@needs_data
@pytest.mark.parametrize("neg", ["uniform", "pop"])
def test_candidate_invariants(cand_rows, neg):
    rows = cand_rows[neg]
    ml = pd.read_csv(ML, usecols=["user", "item"])
    seen = ml.groupby("user")["item"].apply(set)
    fs = pd.read_csv(SPLIT)
    assert len(rows) == 300 and len({r["user"] for r in rows}) == 300
    assert set(r["user"] for r in rows) <= set(fs.user)
    for r in rows:
        g = fs[fs.user == r["user"]].sort_values("rank")
        assert len(r["cands"]) == 20 and len(set(r["cands"])) == 20
        assert r["pos"] in r["cands"]
        assert r["pos"] in set(g[g["rank"] >= 10]["item"])
        assert r["support"] == g[g["rank"] < 10]["item"].tolist()
        negs = set(r["cands"]) - {r["pos"]}
        assert not negs & seen[r["user"]]
        assert {"gender", "age", "occupation"} <= set(r)


@needs_data
def test_candidates_deterministic_and_shared_positives(cand_rows):
    from make_candidates import build
    again = build(seed=0, neg="uniform", n_users=300, check_mapping=False)
    assert again == cand_rows["uniform"]
    assert [(r["user"], r["pos"]) for r in cand_rows["uniform"]] == [(r["user"], r["pos"]) for r in cand_rows["pop"]]


@needs_data
def test_pop_negatives_more_popular(cand_rows):
    pop = pd.read_csv(ML, usecols=["item"])["item"].value_counts()
    mean_pop = {neg: np.mean([pop.get(i, 0) for r in rows for i in r["cands"] if i != r["pos"]])
                for neg, rows in cand_rows.items()}
    assert mean_pop["pop"] > 2 * mean_pop["uniform"]


@needs_data
def test_user_id_mapping():
    """ColdRec raw user u == ML-1M UserID u+1 (identical interaction sets)."""
    from make_candidates import check_user_mapping
    ml = pd.read_csv(ML, usecols=["user", "item"])
    assert check_user_mapping(ml, RAW, pd.read_csv(MOVIES), [0, 1, 2, 1000, 3000, 6039]) == 6


# ------------------------------------------------------------------------------------------------ end to end
@needs_data
@pytest.mark.parametrize("extra", [["--k", "3"], ["--k", "0"], ["--k", "10", "--mask_titles", "--n_perm", "3"]])
def test_mock_end_to_end(tmp_path, cand_rows, extra):
    from eval_candidates import eval_baseline, eval_llm, load_cands, pop_scores
    cands = tmp_path / "cands.jsonl"
    with open(cands, "w") as f:
        for r in cand_rows["uniform"][:5]:
            f.write(json.dumps(r) + "\n")
    out = tmp_path / "mock.jsonl"
    args = ["--cands", str(cands), "--movies", MOVIES, "--out", str(out), "--backend", "mock"] + extra
    rank_main(args)
    rank_main(args)                                                     # resume: nothing added
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 5 and all(r["n_parsed"] == 20 and r["n_fallback"] == 0 for r in rows)
    recs = load_cands(str(cands))
    k, res = eval_llm(str(out), recs)
    assert k == int(extra[1]) and res["summary"]["n_users"] == 5
    assert res["summary"]["pct_full_parse"] == 100.0
    for m in ["hr@1", "hr@5", "hr@10", "ndcg@1", "ndcg@5", "ndcg@10", "ndcg@20"]:
        assert 0.0 <= res["summary"][m] <= 1.0 and len(res["per_user"][m]) == 5
    assert res["summary"]["hr@1"] == res["summary"]["ndcg@1"]
    pop = pop_scores(COLDREC)
    base = eval_baseline(lambda s, rng: pop, recs, 3)
    assert base["summary"]["n_users"] == 5


def test_metrics_single_positive():
    """With one positive at 0-based position p (< n): HR@n = 1, NDCG@n = 1/log2(p+2)."""
    from eval_candidates import score_rankings
    recs = [{"user": 0, "pos": 7, "cands": list(range(20))}]
    res = score_rankings(recs, {0: [3, 5, 7] + [i for i in range(20) if i not in (3, 5, 7)]})
    s = res["summary"]
    assert s["hr@1"] == 0 and s["hr@5"] == 1 and s["ndcg@5"] == pytest.approx(1 / np.log2(4))
