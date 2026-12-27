"""Few-shot user cold-start split on top of a ColdRec user-cold split.

For every cold user (ColdRec cold_user_val / cold_user_test), interactions are ordered by timestamp
(ties broken by a seeded shuffle: ML-1M has many ratings sharing one second). rank r = 0, 1, 2, ...
  support(k) = ranks < k            (k in {0, 1, 3, 5, 10})
  test       = ranks >= K_MAX (=10) (the SAME test items for every k, so the k-curve is comparable)

Output: data/fewshot/<dataset>_s<seed>_{val,test}.csv  with columns user,item,time,rank

  python src/data/fewshot_split.py third_party/ColdRec movielens --seed 42
"""
import argparse
import os

import numpy as np
import pandas as pd

K_MAX = 10
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def build(coldrec_root, dataset, seed):
    d = os.path.join(coldrec_root, "data", dataset)
    full = pd.read_csv(os.path.join(d, f"{dataset}.csv"))[["user", "item", "time"]]
    out_dir = os.path.join(ROOT, "data", "fewshot")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    for part in ("val", "test"):
        cold = pd.read_csv(os.path.join(d, "cold_user", f"cold_user_{part}.csv"))[["user", "item"]]
        df = cold.merge(full, on=["user", "item"], how="left")
        assert df.time.notna().all()
        df["tiebreak"] = rng.random(len(df))
        df = df.sort_values(["user", "time", "tiebreak"])
        df["rank"] = df.groupby("user").cumcount()
        n = df.groupby("user").size()
        assert n.min() > K_MAX, f"user with only {n.min()} interactions"
        path = os.path.join(out_dir, f"{dataset}_s{seed}_{part}.csv")
        df[["user", "item", "time", "rank"]].to_csv(path, index=False)
        same_sec = (df.groupby("user").time.transform(lambda t: t.duplicated(keep=False))).mean()
        print(f"{part}: {df.user.nunique()} users, {len(df)} interactions, test items/user median "
              f"{int((n - K_MAX).median())}, share of interactions with a same-second tie: {same_sec:.1%} -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("coldrec_root")
    ap.add_argument("dataset")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    expected = 42 if a.dataset == "movielens" else int(a.dataset.split("_s")[1]) if a.dataset.startswith("ml_s") else None
    assert expected is None or expected == a.seed, f"dataset {a.dataset} is the seed-{expected} split, got --seed {a.seed}"
    build(a.coldrec_root, a.dataset, a.seed)
