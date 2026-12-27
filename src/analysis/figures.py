"""Report figures -> results/figures/*.png (+ .pdf). Each figure is drawn only if its inputs exist.

  python src/analysis/figures.py

fig_kcurve        few-shot user cold: NDCG@20 lift over Pop vs k (results/fewshot, seed 42 [+43])
fig_plot_coverage Wikipedia plot coverage by item popularity quartile (data/processed/plots.csv, movies.csv)
fig_item_heatmap  item cold: model x content NDCG@20 (results/tables/coldrec_summary.csv)
fig_llm_rank      D1a: NDCG@10 on 20 candidates per method and k (results/llm_rank/*.json)

Palette: validated categorical order (dataviz reference palette, light mode, adjacent CVD dE >= 12.6). Two slots are
below 3:1 contrast on white, so every series is also direct-labelled (identity is never colour-only).
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "figures")
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 10, "axes.titlecolor": TEXT,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join("results", "figures", name + ".png"))


def load_fewshot(part="test"):
    rows = []
    for f in glob.glob(os.path.join(ROOT, "results", "fewshot", f"*__{part}__s*.json")):
        r = json.load(open(f))
        rows.append(dict(method=r["method"], k=r["k"], seed=r.get("seed", 42), ndcg=r["summary"]["ndcg@20"]))
    return pd.DataFrame(rows)


def fig_kcurve():
    df = load_fewshot()
    if df.empty:
        return
    df = df.groupby(["method", "k"]).ndcg.mean().reset_index()   # mean over available seeds
    pop = df[df.method == "Pop"].set_index("k").ndcg
    show = [("MF-avg", "CF: MF (mean of support embeddings)"),
            ("MF-avg+Pop(k)", "CF + popularity"),
            ("C0:genre_year+Pop(k)", "Genre/year profile + popularity"),
            ("C0:plot_bge+Pop(k)", "Plot-embedding profile + popularity"),
            ("C0:llm_enriched+Pop(k)", "LLM-profile embedding + popularity")]
    show = [(m, lab) for m, lab in show if m in set(df.method)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhline(0, color=NEUTRAL, lw=1.2, ls="--")
    ax.text(7.2, -1.2, "Popularity (Pop) = 0", color=TEXT2, fontsize=7.5, va="top")
    ends = []
    for (m, lab), c in zip(show, SERIES):
        d = df[df.method == m].set_index("k").ndcg.sort_index()
        lift = 100 * (d / pop.reindex(d.index) - 1)
        ax.plot(lift.index, lift.values, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=lab)
        ends.append([float(lift.iloc[-1]), lab, c])
    # direct labels at the right end, nudged apart so they never collide
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 3.2)
    for y, lab, c in ends:
        ax.text(10.4, y, lab, color=TEXT, fontsize=7.5, va="center")
        ax.plot([10.05, 10.35], [y, y], color=c, lw=2)
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_xlim(-0.3, 10.3)
    ax.set_xlabel("k = interactions known for the new user")
    ax.set_ylabel("NDCG@20 change vs. Pop (%)")
    ax.set_title("New users: popularity wins until ~5 ratings, CF takes over at 10")
    save(fig, "fig_kcurve")


def fig_plot_coverage():
    p, m = os.path.join(ROOT, "data", "processed", "plots.csv"), os.path.join(ROOT, "data", "processed", "movies.csv")
    if not (os.path.exists(p) and os.path.exists(m)):
        return
    x = pd.read_csv(m).merge(pd.read_csv(p)[["item", "plot"]], on="item")
    x["has"] = x["plot"].notna()
    x["q"] = pd.qcut(x.n_ratings.rank(method="first"), 4, labels=["Q1\nleast rated", "Q2", "Q3", "Q4\nmost rated"])
    cov = 100 * x.groupby("q", observed=True).has.mean()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    bars = ax.bar(range(4), cov.values, color=SERIES[0], width=0.6)
    for b, v in zip(bars, cov.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(4), cov.index)
    ax.set_ylim(0, 108)   # bars start at zero (no truncated baseline)
    ax.set_ylabel("films with a Wikipedia plot (%)")
    ax.set_title(f"Plot coverage {100 * x.has.mean():.1f}% overall, lowest for niche films")
    save(fig, "fig_plot_coverage")


def fig_item_heatmap():
    f = os.path.join(ROOT, "results", "tables", "coldrec_summary.csv")
    if not os.path.exists(f):
        return
    df = pd.read_csv(f)
    df = df[(df.scenario == "item") & (df.content != "-")]
    if df.empty:
        return
    order = [c for c in ["orig206", "genre_year", "plot_bge", "llm_enriched"] if c in set(df.content)]
    piv = df.groupby(["model", "content"])["ndcg@20"].mean().unstack("content")[order]
    rnd = pd.read_csv(f).query("scenario == 'item' and model == 'Random'")["ndcg@20"].mean()
    fig, ax = plt.subplots(figsize=(1.3 * len(order) + 2, 0.45 * len(piv) + 1.2))
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * np.nanmax(piv.values) else TEXT)
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(piv)), piv.index)
    ax.grid(False)
    ax.set_title(f"New films: cold-test NDCG@20 (Random = {rnd:.3f})")
    fig.colorbar(im, ax=ax, fraction=0.04)
    save(fig, "fig_item_heatmap")


def fig_llm_rank(metric="ndcg@10"):
    """Two panels (uniform / popularity-sampled negatives): one bar per condition, LLM bars in one colour."""
    d = os.path.join(ROOT, "results", "llm_rank")

    def val(method, k, cands):
        f = os.path.join(d, f"{method}__k{k}__candidates_s0_{cands}.json")
        return json.load(open(f))["summary"][metric] if os.path.exists(f) else None

    panels = [
        ("Random negatives", "uniform", [
            ("Random", "Random", 0, False), ("LLM, k=0 (demographics)", "qwen7b_k0", 0, True),
            ("LLM, k=3", "qwen7b_k3", 3, True), ("LLM, k=10", "qwen7b_k10", 10, True),
            ("LLM, k=10, titles masked", "qwen7b_k10_mask", 10, True),
            ("LLM, k=10, Borda over 3 orders", "qwen7b_k10_perm3", 10, True),
            ("Content profile (LLM text), k=10", "C0_llm_enriched", 10, False),
            ("Popularity", "Pop", 0, False), ("CF: MF-avg, k=10", "MF-avg", 10, False)]),
        ("Popularity-sampled negatives", "pop", [
            ("Random", "Random", 0, False), ("LLM, k=10", "qwen7b_k10_popneg", 10, True),
            ("Content profile (LLM text), k=10", "C0_llm_enriched", 10, False),
            ("Popularity", "Pop", 0, False), ("CF: MF-avg, k=10", "MF-avg", 10, False)]),
    ]
    data = [(title, [(lab, val(m, k, c), llm) for lab, m, k, llm in rows]) for title, c, rows in panels]
    if not any(v is not None and llm for _, rows in data for _, v, llm in rows):
        return   # no LLM run evaluated yet
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.9})
    for ax, (title, rows) in zip(axes, data):
        rows = [r for r in rows if r[1] is not None]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [v for _, v, _ in rows], height=0.62,
                color=[SERIES[3] if llm else (NEUTRAL if lab in ("Random", "Popularity") else SERIES[0])
                       for lab, _, llm in rows])
        for yy, (_, v, _) in zip(y, rows):
            ax.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(y, [lab for lab, _, _ in rows], fontsize=8)
        ax.set_xlim(0, 0.8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{metric.upper()} (1 relevant film among 20)")
    fig.suptitle("The 7B LLM ranks above random but far below popularity and CF",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=TEXT)
    save(fig, "fig_llm_rank")


if __name__ == "__main__":
    fig_kcurve()
    fig_plot_coverage()
    fig_item_heatmap()
    fig_llm_rank()
