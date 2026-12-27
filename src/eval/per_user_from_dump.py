"""Per-user metrics from a ColdRec --dump_recs file (patch #5).

  python src/eval/per_user_from_dump.py RECS.json TEST.csv [--out per_user.json]

RECS.json : {raw_user: [raw_item, ...]} written by main.py --dump_recs (cold test, top max_N)
TEST.csv  : the ColdRec cold test split used for that run (cold_item_test.csv / cold_user_test.csv)
Output    : {"summary": {"recall@20": ..}, "per_user": {"ndcg@20": {u: v}}, "per_item_hits": {...}}
            per_item_hits[n][item] = how often a test item was retrieved in a top-n (popularity breakdown).
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from metrics import per_user_metrics  # noqa: E402

TOPN = (10, 20)


def load_truth(test_csv):
    df = pd.read_csv(test_csv)
    return {int(u): set(g["item"].astype(int)) for u, g in df.groupby("user")}


def from_dump(recs_json, test_csv, topn=TOPN):
    recs = {int(u): [int(i) for i in items] for u, items in json.load(open(recs_json)).items()}
    truth = load_truth(test_csv)
    missing = set(truth) - set(recs)
    assert not missing, f"{len(missing)} test users have no recommendations"
    out = {"summary": {}, "per_user": {}, "per_item_hits": {}}
    for n in topn:
        for m, v in per_user_metrics(recs, truth, n).items():
            out["summary"][f"{m}@{n}"] = float(np.mean(list(v.values())))
            out["per_user"][f"{m}@{n}"] = {str(u): x for u, x in v.items()}
        hits = Counter(i for u, rel in truth.items() for i in recs[u][:n] if i in rel)
        out["per_item_hits"][str(n)] = {str(i): c for i, c in hits.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("recs")
    ap.add_argument("test_csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = from_dump(a.recs, a.test_csv)
    print({k: round(v, 4) for k, v in res["summary"].items()})
    if a.out:
        json.dump(res, open(a.out, "w"))
