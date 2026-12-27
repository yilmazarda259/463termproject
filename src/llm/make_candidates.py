"""D1a: candidate sets for LLMRank-style listwise ranking (Hou et al. 2023, arXiv 2305.08845).

For n_users cold users of the few-shot TEST part (seeded sample):
  support : the user's 10 earliest items (few-shot ranks 0..9), in time order
  pos     : one random test item of the user (few-shot rank >= 10)
  negs    : 19 items the user NEVER interacted with in the full dataset (ColdRec movielens.csv)
              --neg uniform : uniform over unseen items (LLMRank protocol)
              --neg pop     : proportional to full-data popularity (harder variant)
  cands   : pos + negs, shuffled
  demographics from ML-1M users.dat (gender, age bucket, occupation), used by the k=0 prompt.

The positive item and the candidate order seed depend only on (seed, user), so the uniform and pop files
share users and positives; only the negatives differ.

User ids: ColdRec raw user u == ML-1M UserID u + 1 (asserted below on the interaction sets).

  python src/llm/make_candidates.py --seed 0 --neg uniform
  python src/llm/make_candidates.py --seed 0 --neg pop
Output: data/llm_rank/candidates_s{seed}_{neg}.jsonl (one JSON object per user)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
N_CANDS = 20
K_MAX = 10

# ML-1M README code tables (data/raw/ml-1m/README, "USERS FILE DESCRIPTION").
GENDER = {"M": "man", "F": "woman"}
AGE = {1: "under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56 or older"}
OCCUPATION = {0: "other or not specified", 1: "academic/educator", 2: "artist", 3: "clerical/admin",
              4: "college/grad student", 5: "customer service", 6: "doctor/health care",
              7: "executive/managerial", 8: "farmer", 9: "homemaker", 10: "K-12 student", 11: "lawyer",
              12: "programmer", 13: "retired", 14: "sales/marketing", 15: "scientist", 16: "self-employed",
              17: "technician/engineer", 18: "tradesman/craftsman", 19: "unemployed", 20: "writer"}


def read_dat(path, names):
    """Read an ML-1M '::'-separated file quickly (C engine on ':' and keep every other column)."""
    df = pd.read_csv(path, sep=":", header=None, engine="c", encoding="latin-1")
    df = df.iloc[:, ::2]
    df.columns = names
    return df


def load_users(raw_dir):
    """Demographics keyed by ColdRec raw user id (= UserID - 1)."""
    us = read_dat(os.path.join(raw_dir, "users.dat"), ["uid", "gender", "age", "occ", "zip"])
    assert sorted(us.uid) == list(range(1, len(us) + 1)), "ML-1M UserIDs are expected to be 1..6040"
    return {int(r.uid) - 1: {"gender": GENDER[r.gender], "age": AGE[int(r.age)], "occupation": OCCUPATION[int(r.occ)]}
            for r in us.itertuples()}


def check_user_mapping(ml, raw_dir, movies, users):
    """Assert ColdRec raw user u has exactly the interactions of ML-1M UserID u+1 (items mapped via movieId)."""
    r = read_dat(os.path.join(raw_dir, "ratings.dat"), ["uid", "movieId", "rating", "time"])
    r["item"] = r.movieId.map(dict(zip(movies.movieId, movies.item)))
    assert r["item"].notna().all()
    orig = r[r.uid.isin([u + 1 for u in users])].groupby("uid")["item"].apply(set)
    mine = ml[ml.user.isin(users)].groupby("user")["item"].apply(set)
    for u in users:
        assert mine[u] == orig[u + 1], f"user-id mapping broken for ColdRec user {u}"
    return len(users)


def build(seed=0, neg="uniform", n_users=300, fewshot=None, coldrec=None, raw_dir=None, movies_path=None,
          check_mapping=True):
    fewshot = fewshot or os.path.join(ROOT, "data", "fewshot", "movielens_s42_test.csv")
    coldrec = coldrec or os.path.join(ROOT, "third_party", "ColdRec")
    raw_dir = raw_dir or os.path.join(ROOT, "data", "raw", "ml-1m")
    movies_path = movies_path or os.path.join(ROOT, "data", "processed", "movies.csv")

    fs = pd.read_csv(fewshot)
    ml = pd.read_csv(os.path.join(coldrec, "data", "movielens", "movielens.csv"), usecols=["user", "item"])
    movies = pd.read_csv(movies_path)
    n_items = len(movies)
    assert (movies["item"].values == np.arange(n_items)).all()
    demo = load_users(raw_dir)

    pop = np.bincount(ml["item"].values, minlength=n_items).astype(float)
    seen = ml.groupby("user")["item"].apply(lambda s: set(s.tolist()))

    all_users = np.array(sorted(fs.user.unique()))
    users = sorted(np.random.default_rng(seed).choice(all_users, size=min(n_users, len(all_users)),
                                                     replace=False).tolist())
    if check_mapping:
        check_user_mapping(ml, raw_dir, movies, users)

    rows = []
    for u in users:
        g = fs[fs.user == u].sort_values("rank")
        support = g[g["rank"] < K_MAX]["item"].astype(int).tolist()
        test = g[g["rank"] >= K_MAX]["item"].astype(int).tolist()
        assert len(support) == K_MAX and test
        rng_pos = np.random.default_rng([seed, u, 0])             # shared by both --neg variants
        pos = int(rng_pos.choice(test))
        unseen = np.setdiff1d(np.arange(n_items), np.fromiter(seen[u], dtype=np.int64))
        rng_neg = np.random.default_rng([seed, u, 1 if neg == "uniform" else 2])
        if neg == "uniform":
            negs = rng_neg.choice(unseen, size=N_CANDS - 1, replace=False)
        else:
            p = pop[unseen] / pop[unseen].sum()
            negs = rng_neg.choice(unseen, size=N_CANDS - 1, replace=False, p=p)
        cands = [pos] + [int(i) for i in negs]
        np.random.default_rng([seed, u, 3]).shuffle(cands)
        rows.append({"user": int(u), "support": support, "pos": pos, "cands": cands, **demo[int(u)]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neg", default="uniform", choices=["uniform", "pop"])
    ap.add_argument("--n_users", type=int, default=300)
    ap.add_argument("--fewshot", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = build(args.seed, args.neg, args.n_users, args.fewshot)
    out = args.out or os.path.join(ROOT, "data", "llm_rank", f"candidates_s{args.seed}_{args.neg}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} users -> {out}  (user-id mapping ColdRec u == ML-1M UserID u+1 verified)")


if __name__ == "__main__":
    main()
