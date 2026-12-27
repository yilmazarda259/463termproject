"""Paired significance tests on per-user metrics (Wilcoxon signed-rank + Holm correction).

  python src/analysis/stats.py fewshot [--seed 42] [--metric ndcg@20]   -> results/tables/fewshot_wilcoxon_s42.md
                                                                          + fewshot_content_pairs_s42.md
  python src/analysis/stats.py llmrank                                  -> results/tables/llm_rank_wilcoxon.md

Every comparison is paired by user (same users, same test items), so a paired test is valid.
Holm controls the family-wise error over all comparisons in one table.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def paired_test(a, b):
    """a, b: {user: value}. Returns (mean diff a-b, p, n). Users must coincide."""
    users = sorted(set(a) & set(b))
    assert len(users) == len(a) == len(b), "per-user dicts cover different users"
    x = np.array([a[u] for u in users]) - np.array([b[u] for u in users])
    if np.allclose(x, 0):
        return 0.0, 1.0, len(users)
    return float(x.mean()), float(wilcoxon(x, zero_method="wilcox").pvalue), len(users)


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def load_fewshot(seed, part="test"):
    runs = {}
    for f in glob.glob(os.path.join(ROOT, "results", "fewshot", f"*__{part}__s{seed}.json")):
        r = json.load(open(f))
        runs[(r["method"], r["k"])] = r
    return runs


def fewshot_table(seed=42, metric="ndcg@20", baseline="Pop"):
    runs = load_fewshot(seed)
    rows = []
    for (m, k), r in sorted(runs.items()):
        if m == baseline or k == 0:
            continue
        d, p, n = paired_test(r["per_user"][metric], runs[(baseline, k)]["per_user"][metric])
        rows.append(dict(method=m, k=k, mean=r["summary"][metric], base=runs[(baseline, k)]["summary"][metric],
                         diff=d, rel=d / runs[(baseline, k)]["summary"][metric], p=p, n=n))
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"])
    df["sig"] = np.where(df.p_holm < 0.05, np.where(df["diff"] > 0, "▲", "▼"), "")
    return df


CONTENT_PAIRS = [("llm_enriched", "plot_bge"), ("llm_enriched", "genre_year"), ("plot_bge", "genre_year")]


def content_pairs_table(seed=42, metric="ndcg@20", variants=("", "+Pop(k)")):
    """Head-to-head content comparisons at each k (paired Wilcoxon, Holm over the whole table)."""
    runs = load_fewshot(seed)
    rows = []
    for v in variants:
        for a, b in CONTENT_PAIRS:
            ma, mb = f"C0:{a}{v}", f"C0:{b}{v}"
            for k in sorted({k for (m, k) in runs if m == ma and k > 0}):
                if (mb, k) not in runs:
                    continue
                ra, rb = runs[(ma, k)], runs[(mb, k)]
                d, p, n = paired_test(ra["per_user"][metric], rb["per_user"][metric])
                rows.append(dict(comparison=f"{a}{v} vs {b}{v}", k=k, a=ra["summary"][metric],
                                 b=rb["summary"][metric], diff=d, p=p, n=n))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = holm(df["p"])
    df["sig"] = np.where(df.p_holm < 0.05, np.where(df["diff"] > 0, "▲", "▼"), "")
    return df


def content_pairs_markdown(df, metric):
    piv = df.assign(cell=df.apply(lambda r: f"{r['a']:.3f} vs {r['b']:.3f}{r['sig']}", axis=1)) \
            .pivot(index="comparison", columns="k", values="cell")
    head = (f"{metric}, content A vs content B at the same k (paired Wilcoxon, Holm-corrected over "
            f"{len(df)} tests; ▲/▼ = A significantly better/worse at 0.05).\n\n")
    return head + md_table(piv)


LLM_PAIRS = [  # (A, B, candidate set): LLM vs baselines, and the LLM controls against plain k=10
    ("qwen7b_k0@0", "Pop@0", "uniform"), ("qwen7b_k3@3", "Pop@3", "uniform"), ("qwen7b_k10@10", "Pop@10", "uniform"),
    ("qwen7b_k0@0", "Random@0", "uniform"), ("qwen7b_k10@10", "Random@10", "uniform"),
    ("qwen7b_k10@10", "MF-avg@10", "uniform"), ("qwen7b_k3@3", "MF-avg@3", "uniform"),
    ("qwen7b_k10@10", "qwen7b_k0@0", "uniform"), ("qwen7b_k10_mask@10", "qwen7b_k10@10", "uniform"),
    ("qwen7b_k10_perm3@10", "qwen7b_k10@10", "uniform"),
    ("qwen7b_k10_mask@10", "Random@10", "uniform"),
    ("qwen7b_k10_popneg@10", "Pop@10", "pop"), ("qwen7b_k10_popneg@10", "MF-avg@10", "pop"),
    ("qwen7b_k10_popneg@10", "Random@10", "pop"),
]


def llmrank_table(metric="ndcg@10"):
    """Paired Wilcoxon on the 300 LLM-ranking users (same candidate sets), Holm over the table."""
    d = os.path.join(ROOT, "results", "llm_rank")
    rows = []
    for a, b, c in LLM_PAIRS:
        fa, fb = [os.path.join(d, f"{x.split('@')[0]}__k{x.split('@')[1]}__candidates_s0_{c}.json") for x in (a, b)]
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        ra, rb = json.load(open(fa)), json.load(open(fb))
        dd, p, n = paired_test(ra["per_user"][metric], rb["per_user"][metric])
        rows.append(dict(A=a.replace("@", " k="), B=b.replace("@", " k="), negatives=c,
                         a=ra["summary"][metric], b=rb["summary"][metric], diff=dd, p=p, n=n))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = holm(df["p"])
    df["sig"] = np.where(df.p_holm < 0.05, np.where(df["diff"] > 0, "▲", "▼"), "")
    return df


def llmrank_markdown(df, metric):
    t = df.assign(a=df.a.map("{:.3f}".format), b=df.b.map("{:.3f}".format), diff=df["diff"].map("{:+.3f}".format),
                  p_holm=df.p_holm.map("{:.2g}".format)).drop(columns=["p", "n"]).set_index("A")
    return (f"{metric} on 300 cold users × 20 candidates; A vs B paired Wilcoxon, Holm over {len(df)} tests "
            f"(▲/▼ = A significantly better/worse at 0.05).\n\n" + md_table(t))


def md_table(piv):
    """DataFrame -> GitHub markdown (no tabulate dependency)."""
    cols = [str(c) for c in piv.columns]
    lines = ["| " + " | ".join([piv.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    lines += ["| " + " | ".join([str(i)] + ["" if pd.isna(v) else str(v) for v in row]) + " |"
              for i, row in zip(piv.index, piv.values)]
    return "\n".join(lines)


def to_markdown(df, metric, baseline):
    piv = df.assign(cell=df.apply(lambda r: f"{r['mean']:.3f} ({r['rel']:+.0%}){r['sig']}", axis=1)) \
            .pivot(index="method", columns="k", values="cell")
    head = (f"{metric}, each method vs {baseline} at the same k (paired Wilcoxon, Holm-corrected over "
            f"{len(df)} tests; ▲/▼ = significantly better/worse at 0.05).\n\n")
    return head + md_table(piv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fewshot", "llmrank"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metric", default="ndcg@20")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", "tables")
    os.makedirs(out, exist_ok=True)
    if a.what == "llmrank":
        m = a.metric if a.metric != "ndcg@20" else "ndcg@10"
        lt = llmrank_table(m)
        md = llmrank_markdown(lt, m)
        open(os.path.join(out, "llm_rank_wilcoxon.md"), "w").write(md + "\n")
        lt.to_csv(os.path.join(out, "llm_rank_wilcoxon.csv"), index=False)
        print(md)
        raise SystemExit
    df = fewshot_table(a.seed, a.metric)
    md = to_markdown(df, a.metric, "Pop")
    open(os.path.join(out, f"fewshot_wilcoxon_s{a.seed}.md"), "w").write(md + "\n")
    df.to_csv(os.path.join(out, f"fewshot_wilcoxon_s{a.seed}.csv"), index=False)
    print(md)
    cp = content_pairs_table(a.seed, a.metric)
    if not cp.empty:
        md2 = content_pairs_markdown(cp, a.metric)
        open(os.path.join(out, f"fewshot_content_pairs_s{a.seed}.md"), "w").write(md2 + "\n")
        cp.to_csv(os.path.join(out, f"fewshot_content_pairs_s{a.seed}.csv"), index=False)
        print("\n" + md2)
