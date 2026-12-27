"""Per-user ranking metrics, numerically identical to ColdRec's util/evaluator.py (tested in tests/test_metrics.py).

ColdRec definitions (binary relevance):
  recall@N = hits@N / |test items of user|
  ndcg@N   = DCG@N / IDCG@N, IDCG over min(|test|, N) ideal positions
ColdRec averages over users. Here we also return the per-user values, needed for paired tests (Wilcoxon).
"""
import numpy as np


def per_user_metrics(ranked, truth, n):
    """ranked: {user: [item, ...] best first}; truth: {user: set(items)} -> {'recall': {u: v}, 'ndcg': {u: v}}"""
    disc = 1.0 / np.log2(np.arange(2, n + 2))
    rec, ndcg = {}, {}
    for u, rel in truth.items():
        if not rel:
            continue
        top = ranked[u][:n]
        gains = np.array([1.0 if i in rel else 0.0 for i in top])
        rec[u] = gains.sum() / len(rel)
        idcg = disc[:min(len(rel), n)].sum()
        ndcg[u] = float((gains * disc[:len(gains)]).sum() / idcg)
    return {"recall": rec, "ndcg": ndcg}


def summarize(per_user):
    return {m: float(np.mean(list(v.values()))) for m, v in per_user.items()}


def topn_from_scores(scores, candidates, exclude, n):
    """scores: (n_items,) array; candidates: array of item ids; exclude: set of item ids."""
    cand = np.asarray(candidates)
    s = scores[cand].astype(float)
    if exclude:
        s[np.isin(cand, list(exclude))] = -np.inf
    k = min(n, len(cand))
    part = np.argpartition(-s, k - 1)[:k]
    return cand[part[np.argsort(-s[part], kind="stable")]].tolist()
