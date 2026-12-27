"""LLM-ranking evaluation on the SAME 20-candidate sets as the LLM ranker (1 positive + 19 negatives per user).

Baselines rank the 20 candidates of each user with support = the user's first k items (k in 0, 3, 10):
  Random, Pop (ColdRec warm_train counts, log1p), C0:<content> (cosine to the mean support vector),
  MF-avg (frozen ColdRec MF item embeddings, user = mean support embedding). C0 / MF-avg fall back to Pop
  at k=0, as in src/models/fewshot_baselines.py.
LLM runs: jsonl files written by src/llm/llm_rank.py (--llm a.jsonl b.jsonl ...), run name = file stem.

Metrics (single positive): HR@1,5,10 (= recall) and NDCG@1,5,10,20 via metrics.per_user_metrics.
Output: results/llm_rank/{method}__k{k}__{cands_stem}.json = {summary, per_user}

  python src/eval/eval_candidates.py --cands data/llm_rank/candidates_s0_uniform.jsonl --llm results/llm_rank/*.jsonl
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
sys.path.insert(0, os.path.join(ROOT, "src", "models"))
from metrics import per_user_metrics  # noqa: E402
from fewshot_baselines import N_ITEMS, coldrec_raw_item_order  # noqa: E402

KS = [0, 3, 10]
HR_AT = [1, 5, 10]
NDCG_AT = [1, 5, 10, 20]


def load_cands(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pop_scores(coldrec):
    train = pd.read_csv(os.path.join(coldrec, "data", "movielens", "cold_user", "warm_train.csv"))
    pop = np.zeros(N_ITEMS)
    vc = train["item"].value_counts()
    pop[vc.index.values] = vc.values
    return np.log1p(pop)


def rank_by_scores(scores, cands):
    """Candidates sorted by score (desc); ties keep the stored (shuffled) candidate order."""
    s = np.asarray(scores, dtype=float)[np.asarray(cands)]
    return [cands[i] for i in np.argsort(-s, kind="stable")]


def score_rankings(recs, ranked):
    """ranked: {user: [item ids] best first}. Only users present in `ranked` are evaluated."""
    truth = {r["user"]: {r["pos"]} for r in recs if r["user"] in ranked}
    summary, per_user = {"n_users": len(truth)}, {}
    for n in sorted(set(HR_AT) | set(NDCG_AT)):
        m = per_user_metrics(ranked, truth, n)
        if n in HR_AT:
            summary[f"hr@{n}"] = float(np.mean(list(m["recall"].values())))
            per_user[f"hr@{n}"] = {str(u): v for u, v in m["recall"].items()}
        if n in NDCG_AT:
            summary[f"ndcg@{n}"] = float(np.mean(list(m["ndcg"].values())))
            per_user[f"ndcg@{n}"] = {str(u): v for u, v in m["ndcg"].items()}
    return {"summary": summary, "per_user": per_user}


def baseline_methods(coldrec, content_names, mf_item_emb):
    """name -> scorer(support, rng) returning a full (N_ITEMS,) score vector."""
    pop = pop_scores(coldrec)
    methods = {"Random": lambda s, rng: rng.random(N_ITEMS), "Pop": lambda s, rng: pop}
    for c in content_names:
        p = os.path.join(ROOT, "data", "content", f"{c}.npy")
        if os.path.exists(p):
            C = np.load(p)
            methods[f"C0:{c}"] = lambda s, rng, C=C: C @ C[s].mean(0) if s else pop
    if mf_item_emb and os.path.exists(mf_item_emb):
        import torch
        V_mapped = torch.load(mf_item_emb, map_location="cpu").detach().numpy().astype(np.float64)
        order = coldrec_raw_item_order(coldrec, "movielens", "user")
        V = np.zeros_like(V_mapped)
        V[order] = V_mapped                     # row r of V = embedding of raw item r
        methods["MF-avg"] = lambda s, rng: V @ V[s].mean(0) if s else pop
    return methods


def eval_baseline(scorer, recs, k, seed=0):
    rng = np.random.default_rng(seed)
    ranked = {r["user"]: rank_by_scores(scorer(r["support"][:k], rng), r["cands"]) for r in recs}
    return score_rankings(recs, ranked)


def eval_llm(path, recs):
    """Validates an llm_rank.py output against the candidate sets and scores it."""
    by_user = {r["user"]: r for r in recs}
    with open(path) as f:
        out = [json.loads(line) for line in f if line.strip()]
    ks = {o["k"] for o in out}
    assert len(ks) == 1, f"{path}: mixed k values {ks}"
    ranked = {}
    for o in out:
        assert o["user"] in by_user, f"{path}: user {o['user']} not in candidate file"
        assert sorted(o["ranking"]) == sorted(by_user[o["user"]]["cands"]), f"{path}: bad ranking for {o['user']}"
        ranked[o["user"]] = o["ranking"]
    res = score_rankings(recs, ranked)
    npar = np.array([o["n_parsed"] for o in out], dtype=float)
    res["summary"]["mean_n_parsed"] = float(npar.mean())
    res["summary"]["pct_full_parse"] = float(100 * np.mean(npar == len(recs[0]["cands"])))
    return ks.pop(), res


def write(out_dir, method, k, cands_stem, res, extra=None):
    res = {"method": method, "k": k, "cands": cands_stem, **(extra or {}), **res}
    with open(os.path.join(out_dir, f"{method.replace(':', '_')}__k{k}__{cands_stem}.json"), "w") as f:
        json.dump(res, f)


def fmt_row(name, k, s):
    cols = " ".join(f"{s[c]:.4f}" for c in [f"hr@{n}" for n in HR_AT] + [f"ndcg@{n}" for n in NDCG_AT])
    extra = f"  parsed={s['mean_n_parsed']:.2f} full={s['pct_full_parse']:.0f}%" if "mean_n_parsed" in s else ""
    return f"{name:34s} {k:>3d} {s['n_users']:>4d}  {cols}{extra}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default=os.path.join(ROOT, "data", "llm_rank", "candidates_s0_uniform.jsonl"))
    ap.add_argument("--coldrec", default=os.path.join(ROOT, "third_party", "ColdRec"))
    ap.add_argument("--content", nargs="*", default=["genre_year", "plot_bge", "llm_enriched"])
    ap.add_argument("--mf_item_emb", default=os.path.join(ROOT, "data", "emb", "ml_s42_orig206_cold_user_MF_item_emb.pt"))
    ap.add_argument("--llm", nargs="*", default=[])
    ap.add_argument("--no_baselines", action="store_true")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "llm_rank"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    recs = load_cands(args.cands)
    stem = os.path.splitext(os.path.basename(args.cands))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    header = (f"{'method':34s} {'k':>3s} {'n':>4s}  " + " ".join(f"{'HR@' + str(n):>6s}" for n in HR_AT) + " "
              + " ".join(f"{'N@' + str(n):>6s}" for n in NDCG_AT))
    print(f"candidates: {args.cands} ({len(recs)} users)\n{header}")
    rows = {}
    if not args.no_baselines:
        for name, scorer in baseline_methods(args.coldrec, args.content, args.mf_item_emb).items():
            for k in KS:
                res = eval_baseline(scorer, recs, k, args.seed)
                write(args.out_dir, name, k, stem, res)
                rows[(name, k)] = res["summary"]
                print(fmt_row(name, k, res["summary"]), flush=True)
    for path in args.llm:
        name = os.path.splitext(os.path.basename(path))[0]
        k, res = eval_llm(path, recs)
        write(args.out_dir, name, k, stem, res, {"source": path})
        rows[(name, k)] = res["summary"]
        print(fmt_row(name, k, res["summary"]), flush=True)
    return rows


if __name__ == "__main__":
    main()
