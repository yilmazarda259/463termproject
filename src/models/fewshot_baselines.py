"""k-curve baselines for few-shot user cold-start (k = 0, 1, 3, 5, 10).

Methods (all rank ALL items, minus the user's support items; same test items for every k):
  Pop      : item popularity in ColdRec warm_train
  C0:<c>   : content profile = mean of the support items' content vectors (data/content/<c>.npy), cosine score.
             k=0 -> falls back to Pop.
  MF-foldin: frozen MF item embeddings (ColdRec backbone .pt); the user vector is a ridge regression
             fitted on the support items (target 1) + n_neg random unseen items (target 0). k=0 -> Pop.
             No model is trained: one small linear solve per user.
  MF-avg   : same frozen embeddings, user vector = mean of support item embeddings (dot-product score).

Output: results/fewshot/<method>__k<k>__<part>__s<seed>.json  {summary:{recall@20, ndcg@20, ...}, per_user:{ndcg@20:{u:v}}}

  python src/models/fewshot_baselines.py --coldrec third_party/ColdRec --dataset movielens --seed 42 \
      --content genre_year plot_bge [--mf_item_emb path/to/..._cold_user_MF_item_emb.pt] [--part test]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
from metrics import per_user_metrics, topn_from_scores  # noqa: E402

KS = [0, 1, 3, 5, 10]
K_MAX = 10
N_ITEMS = 3706
TOPN = [10, 20]


def coldrec_raw_item_order(coldrec_root, dataset, cold_object="user"):
    """Raw item id of every row of a ColdRec embedding table.

    ColdRec does NOT store embeddings by raw id: ColdStartDataBuilder numbers items in order of first
    appearance (warm_train, then warm/cold/overall val/test). We rebuild that numbering with ColdRec's
    own loader + builder (no training), exactly as main.py's Config does.
    """
    import pickle
    sys.path.insert(0, os.path.abspath(coldrec_root))
    from util.loader import DataLoader
    from util.databuilder import ColdStartDataBuilder
    d = os.path.join(coldrec_root, "data", dataset, f"cold_{cold_object}")
    load = lambda f: DataLoader.load_data_set(os.path.join(d, f))
    info = pickle.load(open(os.path.join(d, "info_dict.pkl"), "rb"))
    uc = np.load(os.path.join(coldrec_root, "data", dataset, f"{dataset}_user_content.npy")) if cold_object == "user" else None
    ic = np.load(os.path.join(coldrec_root, "data", dataset, f"{dataset}_item_content.npy")) if cold_object == "item" else None
    data = ColdStartDataBuilder(load("warm_train.csv"), load("warm_val.csv"), load(f"cold_{cold_object}_val.csv"),
                                load("overall_val.csv"), load("warm_test.csv"), load(f"cold_{cold_object}_test.csv"),
                                load("overall_test.csv"), info["user_num"], info["item_num"], info["warm_user"],
                                info["warm_item"], info["cold_user"], info["cold_item"], uc, ic)
    order = np.empty(len(data.item), dtype=np.int64)
    for raw, mapped in data.item.items():
        order[mapped] = raw
    return order


def check_dataset_seed(dataset, seed):
    """The split comes from --dataset, --seed only names outputs: refuse mismatches (e.g. movielens with seed 43)."""
    expected = 42 if dataset == "movielens" else int(dataset.split("_s")[1]) if dataset.startswith("ml_s") else None
    assert expected is None or expected == seed, f"dataset {dataset} is the seed-{expected} split, got --seed {seed}"


def mf_foldin(V, support, rng, lam=1.0, n_neg=50):
    pos = np.asarray(list(support))
    neg = rng.choice(np.setdiff1d(np.arange(len(V)), pos), size=n_neg, replace=False)
    X = V[np.concatenate([pos, neg])]
    y = np.concatenate([np.ones(len(pos)), np.zeros(n_neg)])
    u = np.linalg.solve(X.T @ X + lam * np.eye(V.shape[1]), X.T @ y)
    return V @ u


def zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-12)


def hybrid(scorer, pop_score, alpha):
    """(1 - alpha) * z(method) + alpha * z(log-popularity); alpha=1 -> Pop, alpha=0 -> method alone."""
    zp = zscore(pop_score)
    return lambda s, rng: (1 - alpha) * zscore(scorer(s, rng)) + alpha * zp if s else pop_score


def run_curve(scorer, fs, seed, ks=KS):
    truth = {u: set(g[g["rank"] >= K_MAX]["item"]) for u, g in fs.groupby("user")}
    hist = {u: g.sort_values("rank")["item"].tolist() for u, g in fs.groupby("user")}
    cand = np.arange(N_ITEMS)
    out = {}
    for k in ks:
        rng = np.random.default_rng(seed)
        ranked = {}
        for u in truth:
            support = hist[u][:k]
            # exclude ALL of the user's first K_MAX items for every k: ranks k..K_MAX-1 are neither positives nor
            # negatives, so leaving them in would make every curve rise with k mechanically (review finding #3)
            ranked[u] = topn_from_scores(scorer(support, rng), cand, set(hist[u][:K_MAX]), max(TOPN))
        res = {"k": k, "summary": {}, "per_user": {}}
        for n in TOPN:
            for m, v in per_user_metrics(ranked, truth, n).items():
                res["summary"][f"{m}@{n}"] = float(np.mean(list(v.values())))
                res["per_user"][f"{m}@{n}"] = {str(u): x for u, x in v.items()}
        out[k] = res
    return out


def select_alpha(scorer, pop_score, fs_val, seed, grid=(0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98)):
    """Validation NDCG@20 for every (alpha, k), k in {1, 3, 5, 10} (k=0 is Pop for every alpha).

    Returns (alpha maximising the mean over k, {k: alpha maximising that k}). The per-k choice is legitimate
    because k (= number of known interactions) is observed at serving time.
    """
    table = {a: {k: r["summary"]["ndcg@20"] for k, r in
                 run_curve(hybrid(scorer, pop_score, a), fs_val, seed, ks=[1, 3, 5, 10]).items()} for a in grid}
    best = max(grid, key=lambda a: np.mean(list(table[a].values())))
    per_k = {k: max(grid, key=lambda a: table[a][k]) for k in (1, 3, 5, 10)}
    print("    alpha on val (mean over k):", {a: round(float(np.mean(list(v.values()))), 4) for a, v in table.items()},
          "->", best, "| per k:", per_k, flush=True)
    return best, per_k


def hybrid_per_k(scorer, pop_score, alpha_by_k):
    """Hybrid whose alpha depends on the support size k = len(support)."""
    zp = zscore(pop_score)

    def f(s, rng):
        if not s:
            return pop_score
        a = alpha_by_k[len(s)]
        return (1 - a) * zscore(scorer(s, rng)) + a * zp
    return f


def fname(method):
    return method.replace(":", "_").replace("(k)", "-perk")


def evaluate(name, scorer, fs, part, out_dir, seed, extra=None):
    for k, res in run_curve(scorer, fs, seed).items():
        res.update({"method": name, "part": part, **(extra or {})})
        res["seed"] = seed
        with open(os.path.join(out_dir, f"{fname(name)}__k{k}__{part}__s{seed}.json"), "w") as f:
            json.dump(res, f)
        print(f"{name:26s} k={k:2d}  NDCG@20={res['summary']['ndcg@20']:.4f}  R@20={res['summary']['recall@20']:.4f}",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coldrec", default=os.path.join(ROOT, "third_party", "ColdRec"))
    ap.add_argument("--dataset", default="movielens")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--part", default="test", choices=["val", "test"])
    ap.add_argument("--content", nargs="*", default=[])
    ap.add_argument("--mf_item_emb", default=None)
    ap.add_argument("--lam", type=float, default=1.0)
    args = ap.parse_args()
    check_dataset_seed(args.dataset, args.seed)

    fs = pd.read_csv(os.path.join(ROOT, "data", "fewshot", f"{args.dataset}_s{args.seed}_{args.part}.csv"))
    train = pd.read_csv(os.path.join(args.coldrec, "data", args.dataset, "cold_user", "warm_train.csv"))
    pop = np.zeros(N_ITEMS)
    vc = train["item"].value_counts()
    pop[vc.index.values] = vc.values
    pop_score = np.log1p(pop)
    out_dir = os.path.join(ROOT, "results", "fewshot")
    os.makedirs(out_dir, exist_ok=True)

    fs_val = pd.read_csv(os.path.join(ROOT, "data", "fewshot", f"{args.dataset}_s{args.seed}_val.csv"))
    methods = {}
    for c in args.content:
        C = np.load(os.path.join(ROOT, "data", "content", f"{c}.npy"))
        methods[f"C0:{c}"] = lambda s, rng, C=C: C @ C[s].mean(0)
    if args.mf_item_emb:
        import torch
        V_mapped = torch.load(args.mf_item_emb, map_location="cpu").detach().numpy().astype(np.float64)
        order = coldrec_raw_item_order(args.coldrec, args.dataset, "user")
        assert V_mapped.shape[0] == len(order) == N_ITEMS, (V_mapped.shape, len(order))
        V = np.zeros_like(V_mapped)
        V[order] = V_mapped                     # row r of V = embedding of raw item r
        methods["MF-foldin"] = lambda s, rng: mf_foldin(V, s, rng, args.lam)
        # user vector = mean of support item embeddings, plain dot-product score (no negatives needed).
        # Chosen over the ridge fold-in on the VAL part only.
        methods["MF-avg"] = lambda s, rng: V @ V[s].mean(0)

    evaluate("Pop", lambda s, rng: pop_score, fs, args.part, out_dir, args.seed)
    for name, scorer in methods.items():
        evaluate(name, lambda s, rng, f=scorer: f(s, rng) if s else pop_score, fs, args.part, out_dir, args.seed)
        alpha, alpha_k = select_alpha(scorer, pop_score, fs_val, args.seed)
        evaluate(f"{name}+Pop", hybrid(scorer, pop_score, alpha), fs, args.part, out_dir, args.seed,
                 extra={"alpha": alpha})
        evaluate(f"{name}+Pop(k)", hybrid_per_k(scorer, pop_score, alpha_k), fs, args.part, out_dir, args.seed,
                 extra={"alpha_by_k": {str(k): a for k, a in alpha_k.items()}})


if __name__ == "__main__":
    main()
