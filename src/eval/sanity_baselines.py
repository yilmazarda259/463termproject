"""Random and Popularity baselines on a ColdRec split, scored with ColdRec's own evaluator.

Uses the same candidate rules as ColdRec (BaseRecommender._evaluate):
  cold test -> rank only cold items; warm test -> rank only warm items; train items are masked.
Popularity on the cold test uses genre popularity (cold items have no interactions).

Usage: python src/eval/sanity_baselines.py third_party/ColdRec movielens item [--seeds 0 1 2]
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd


def load_split(root, dataset, cold_object):
    d = os.path.join(root, "data", dataset, f"cold_{cold_object}")
    read = lambda f: pd.read_csv(os.path.join(d, f))
    info = pickle.load(open(os.path.join(d, "info_dict.pkl"), "rb"))
    return read("warm_train.csv"), read(f"cold_{cold_object}_test.csv"), read("warm_test.csv"), info


def as_origin(df):
    origin = {}
    for u, i in zip(df["user"], df["item"]):
        origin.setdefault(u, {})[i] = 1
    return origin


def rank(origin, train_by_user, candidates, scorer, n=20):
    cand = np.asarray(sorted(candidates))
    res = {}
    for u in origin:
        seen = train_by_user.get(u, set())
        s = scorer(u, cand).astype(float)
        s[np.isin(cand, list(seen))] = -np.inf
        top = np.argsort(-s, kind="stable")[:n]
        res[u] = [(int(cand[j]), float(s[j])) for j in top]
    return res


def genre_matrix(ml1m_dir, n_items):
    """Rows in ColdRec item-id order (= sorted original movieIds present in ratings)."""
    r = pd.read_csv(os.path.join(ml1m_dir, "ratings.dat"), sep="::", engine="python", names=["u", "i", "s", "t"])
    mv = pd.read_csv(os.path.join(ml1m_dir, "movies.dat"), sep="::", engine="python",
                     names=["i", "title", "genres"], encoding="latin-1").set_index("i")
    ids = sorted(r.i.unique())
    assert len(ids) == n_items
    genres = sorted({g for gs in mv.genres for g in gs.split("|")})
    return np.array([[g in mv.loc[i, "genres"].split("|") for g in genres] for i in ids], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coldrec_root")
    ap.add_argument("dataset")
    ap.add_argument("cold_object", choices=["item", "user"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ml1m_dir", default=None, help="raw ml-1m folder, enables genre-popularity on cold items")
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.coldrec_root))
    from util.evaluator import ranking_evaluation

    train, cold_test, warm_test, info = load_split(args.coldrec_root, args.dataset, args.cold_object)
    train_by_user = train.groupby("user")["item"].apply(set).to_dict()
    pop = train["item"].value_counts()
    item_pop = np.zeros(info["item_num"])
    item_pop[pop.index.values] = pop.values

    if args.cold_object == "item":
        settings = {"cold": (cold_test, info["cold_item"]), "warm": (warm_test, info["warm_item"])}
    else:
        # user cold: ColdRec ranks ALL items (no candidate mask), so do the same
        all_items = list(range(info["item_num"]))
        settings = {"cold": (cold_test, all_items), "warm": (warm_test, all_items)}

    out = {}
    for name, (test_df, cand) in settings.items():
        origin = as_origin(test_df)
        recalls, ndcgs = [], []
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            res = rank(origin, train_by_user, cand, lambda u, c: rng.random(len(c)))
            _, perf = ranking_evaluation(origin, res, [10, 20])
            recalls.append(perf[1][2]); ndcgs.append(perf[1][3])
        out[f"Random/{name}"] = {"recall@20": float(np.mean(recalls)), "ndcg@20": float(np.mean(ndcgs))}

        if name == "cold" and args.cold_object == "item":
            if args.ml1m_dir is None:
                continue
            G = genre_matrix(args.ml1m_dir, info["item_num"])
            warm = np.asarray(info["warm_item"])
            genre_pop = (G[warm] * item_pop[warm, None]).sum(0) / np.maximum(G[warm].sum(0), 1)
            score = G @ genre_pop / np.maximum(G.sum(1), 1)  # mean popularity of the item's genres
            label = "GenrePop/cold"
        else:
            score = item_pop
            label = f"Pop/{name}"
        res = rank(origin, train_by_user, cand, lambda u, c: score[c])
        _, perf = ranking_evaluation(origin, res, [10, 20])
        out[label] = {"recall@20": perf[1][2], "ndcg@20": perf[1][3]}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
