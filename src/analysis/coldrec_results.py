"""Analyse the ColdRec grid exported from Colab (after src/analysis/import_export.py).

  python src/analysis/coldrec_results.py [--export data/colab_export]

Writes to results/tables/:
  coldrec_summary.csv        every run: scenario, model, content, seed, recall/ndcg @10/@20 (ColdRec's own numbers,
                             cross-checked against our per-user recomputation from the recs dump)
  coldrec_main.md            item cold: model x content, NDCG@20 / Recall@20, mean over seeds (+- half range);
                             user cold (k=0): models vs Random / Pop, orig206 vs nozip
  item_cold_wilcoxon.md      per model: every content vs genre_year, paired Wilcoxon per seed (Holm over the table)
  item_cold_llm_vs_plot.md   per model: llm_enriched vs plot_bge, paired Wilcoxon per seed (Holm over the table)
  item_cold_popularity.md    recall@20 of cold test items by popularity quartile (how many test users rated them)
and results/coldrec_per_user/<scenario>/<stem>.json (per-user metrics; input to stats and figures).
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "eval"))
sys.path.insert(0, os.path.join(ROOT, "src", "analysis"))
from metrics import per_user_metrics  # noqa: E402
from per_user_from_dump import from_dump  # noqa: E402
from stats import holm, md_table, paired_test  # noqa: E402

TOPN = (10, 20)
N_ITEMS = 3706
REF_CONTENT = "genre_year"
MAIN_ITEM_CONTENTS = ["orig206", "genre_year", "plot_bge", "llm_enriched"]   # leak_* / ablations stay out of main tables


def parse_result_txt(path):
    """Last JSON block of a ColdRec result file (files are appended to on reruns)."""
    txt = open(path).read()
    js = txt[txt.rindex("--- JSON (machine-readable) ---") + len("--- JSON (machine-readable) ---"):]
    js = js.strip().split("\n" + "=" * 80)[0]
    return json.loads(js)


def split_dir(export, seed, cold_object):
    return os.path.join(export, "splits", f"ml_s{seed}", f"cold_{cold_object}")


def baseline_runs(export, seed, cold_object):
    """Random and Pop on the exact ColdRec protocol (full ranking, train items excluded, warm items masked for
    item cold). Pop for item cold is meaningless (cold items have no train interactions), so only Random there."""
    d = split_dir(export, seed, cold_object)
    train = pd.read_csv(os.path.join(d, "warm_train.csv"))
    test = pd.read_csv(os.path.join(d, f"cold_{cold_object}_test.csv"))
    truth = {int(u): set(g["item"]) for u, g in test.groupby("user")}
    seen = {int(u): set(g["item"]) for u, g in train.groupby("user")}
    if cold_object == "item":
        cand = np.array(sorted(set(range(N_ITEMS)) - set(train["item"])))   # cold items only (warm masked)
    else:
        cand = np.arange(N_ITEMS)
    pop = np.zeros(N_ITEMS)
    vc = train["item"].value_counts()
    pop[vc.index.values] = vc.values
    out = {}
    rng = np.random.default_rng(seed)
    methods = {"Random": None} if cold_object == "item" else {"Random": None, "Pop": pop}
    for name, score in methods.items():
        ranked = {}
        for u in truth:
            c = np.array([i for i in cand if i not in seen.get(u, ())])
            if score is None:
                ranked[u] = rng.choice(c, size=min(20, len(c)), replace=False).tolist()
            else:
                ranked[u] = c[np.argsort(-score[c], kind="stable")[:20]].tolist()
        res = {"summary": {}, "per_user": {}, "per_item_hits": {}}
        for n in TOPN:
            for m, v in per_user_metrics(ranked, truth, n).items():
                res["summary"][f"{m}@{n}"] = float(np.mean(list(v.values())))
                res["per_user"][f"{m}@{n}"] = {str(u): x for u, x in v.items()}
            hits = Counter(i for u, rel in truth.items() for i in ranked[u][:n] if i in rel)
            res["per_item_hits"][str(n)] = {str(i): c for i, c in hits.items()}
        out[name] = res
    return out


def collect(export):
    rows, per_user = [], {}
    for f in sorted(glob.glob(os.path.join(export, "results", "*", "*.txt"))):
        scenario = os.path.basename(os.path.dirname(f))
        if scenario not in ("item", "user"):
            continue
        stem = os.path.basename(f)[:-4]
        model, content, seed = stem.split("__")[:3]
        seed = int(seed[1:])
        js = parse_result_txt(f)
        row = dict(scenario=scenario, model=model, content=content, seed=seed)
        for n in TOPN:
            m = js["metrics"][str(n)]["cold"]
            row[f"recall@{n}"], row[f"ndcg@{n}"] = m["Recall"]["mean"], m["NDCG"]["mean"]
        recs = os.path.join(export, "recs", scenario, stem + ".json")
        if os.path.exists(recs):
            res = from_dump(recs, os.path.join(split_dir(export, seed, scenario), f"cold_{scenario}_test.csv"))
            for n in TOPN:   # our recomputation must equal ColdRec's numbers (ColdRec rounds to 5 decimals)
                assert abs(res["summary"][f"ndcg@{n}"] - row[f"ndcg@{n}"]) < 2e-4, (stem, res["summary"], row)
            per_user[(scenario, model, content, seed)] = res
            out = os.path.join(ROOT, "results", "coldrec_per_user", scenario, stem + ".json")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            for old in glob.glob(os.path.join(os.path.dirname(out), f"{model}__{content}__s{seed}__lr*.json")):
                if old != out:   # our own output for a retired lr
                    os.remove(old)
            json.dump(res, open(out, "w"))
        row["has_recs"] = os.path.exists(recs)
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):   # two lr variants of one run would silently be averaged in the tables
        dup = df[df.duplicated(["scenario", "model", "content", "seed"], keep=False)]
        assert dup.empty, f"several result files for one model/content/seed (different lr?): {sorted(set(map(tuple, dup[['scenario', 'model', 'content', 'seed']].values)))}"
    seeds = sorted(df.seed.unique()) if len(df) else []
    for scenario in ("item", "user"):
        for seed in seeds:
            if not os.path.isdir(split_dir(export, seed, scenario)):
                continue
            for name, res in baseline_runs(export, seed, scenario).items():
                per_user[(scenario, name, "-", seed)] = res
                rows.append(dict(scenario=scenario, model=name, content="-", seed=seed, has_recs=True,
                                 **res["summary"]))
    return pd.DataFrame(rows), per_user


def mean_spread(df, index, columns, metric):
    g = df.groupby([index, columns])[metric]
    cell = g.mean().map("{:.3f}".format) + np.where(g.count() > 1, " ±" + (g.max() - g.min()).div(2).map("{:.3f}".format), "")
    return cell.unstack(columns).rename(columns={"-": "(no content)"})


def wilcoxon_vs_ref(df, per_user, metric="ndcg@20", ref=REF_CONTENT, contents=None):
    """Same model, same seed: each content (or only `contents`) vs `ref`; Holm over all tests of the call."""
    rows = []
    for (model, content, seed), _ in df[df.scenario == "item"].groupby(["model", "content", "seed"]):
        if content in (ref, "-") or (contents and content not in contents):
            continue
        a, b = per_user.get(("item", model, content, seed)), per_user.get(("item", model, ref, seed))
        if a is None or b is None:
            continue
        d, p, n = paired_test(a["per_user"][metric], b["per_user"][metric])
        rows.append(dict(model=model, content=content, seed=seed, diff=d, p=p, n=n))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p)
        out["cell"] = out.apply(lambda r: f"{r['diff']:+.3f}{'*' if r.p_holm < 0.05 else ''}", axis=1)
    return out


def nozip_ablation(df, per_user, metric="ndcg@20"):
    """User cold k=0: demographics without zip vs full user content, same model and same seed (paired)."""
    rows = []
    for r in df[(df.scenario == "user") & (df.content == "nozip")].itertuples():
        a, b = per_user.get(("user", r.model, "nozip", r.seed)), per_user.get(("user", r.model, "orig206", r.seed))
        if a is None or b is None:
            continue
        d, p, n = paired_test(a["per_user"][metric], b["per_user"][metric])
        rows.append(dict(model=r.model, seed=r.seed, nozip=a["summary"][metric], full=b["summary"][metric], diff=d, p=p))
    if not rows:
        return ""
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t = t.assign(**{c: t[c].map("{:.4f}".format) for c in ["nozip", "full", "diff"]},
                 p_holm=t.p_holm.map("{:.3g}".format)).drop(columns="p").set_index("model")
    return f"## User cold (k=0): zip-less user content vs full ({metric}, paired Wilcoxon, Holm)\n\n" + md_table(t)


def user_vs_pop(df, per_user, metric="ndcg@20"):
    """User cold k=0: each model (full user content) vs Pop, same seed (paired Wilcoxon, Holm over the table)."""
    rows = []
    for r in df[(df.scenario == "user") & (df.content == "orig206")].itertuples():
        a, b = per_user.get(("user", r.model, "orig206", r.seed)), per_user.get(("user", "Pop", "-", r.seed))
        if a is None or b is None:
            continue
        d, p, n = paired_test(a["per_user"][metric], b["per_user"][metric])
        rows.append(dict(model=r.model, seed=r.seed, model_score=a["summary"][metric], pop=b["summary"][metric],
                         diff=d, rel=d / b["summary"][metric], p=p))
    if not rows:
        return ""
    t = pd.DataFrame(rows).sort_values(["model", "seed"])
    t["p_holm"] = holm(t.p)
    t["sig"] = np.where(t.p_holm < 0.05, np.where(t["diff"] > 0, "▲", "▼"), "")
    t = t.assign(**{c: t[c].map("{:.4f}".format) for c in ["model_score", "pop", "diff"]},
                 rel=t.rel.map("{:+.1%}".format), p_holm=t.p_holm.map("{:.3g}".format)).drop(columns="p").set_index("model")
    return f"## User cold (k=0): model vs Pop ({metric}, paired Wilcoxon, Holm; ▲/▼ significant at 0.05)\n\n" + md_table(t)


def popularity_breakdown(export, per_user, n=20):
    rows = []
    for (scenario, model, content, seed), res in per_user.items():
        if scenario != "item":
            continue
        test = pd.read_csv(os.path.join(split_dir(export, seed, "item"), "cold_item_test.csv"))
        cnt = test["item"].value_counts()
        q = pd.qcut(cnt.rank(method="first"), 4, labels=["Q1 (rarest)", "Q2", "Q3", "Q4 (most rated)"])
        hits = pd.Series({int(i): c for i, c in res["per_item_hits"][str(n)].items()}).reindex(cnt.index).fillna(0)
        for b in q.cat.categories:
            idx = q[q == b].index
            rows.append(dict(model=model, content=content, seed=seed, bucket=b, recall=hits[idx].sum() / cnt[idx].sum()))
    return pd.DataFrame(rows)


def main(export):
    out = os.path.join(ROOT, "results", "tables")
    os.makedirs(out, exist_ok=True)
    df, per_user = collect(export)
    if df.empty:
        print("no ColdRec results found in", export)
        return
    df.to_csv(os.path.join(out, "coldrec_summary.csv"), index=False)
    item = df[(df.scenario == "item") & df.content.isin(MAIN_ITEM_CONTENTS + ["-"])]
    user = df[(df.scenario == "user") & df.content.isin(["orig206", "-"])]
    other = df[~df.index.isin(item.index) & ~df.index.isin(user.index)]
    if len(other):
        print("not in main tables:", sorted(set(zip(other.scenario, other.content))))
    md = []
    if len(item):
        md.append("## Item cold-start: cold-test NDCG@20 (mean over seeds ± half range)\n\n"
                  + md_table(mean_spread(item, "model", "content", "ndcg@20")))
        md.append("## Item cold-start: cold-test Recall@20\n\n" + md_table(mean_spread(item, "model", "content", "recall@20")))
        w = wilcoxon_vs_ref(item, per_user)
        if len(w):
            piv = w.pivot_table(index=["model", "seed"], columns="content", values="cell", aggfunc="first")
            piv.index = [f"{m} s{s}" for m, s in piv.index]
            piv.index.name = "model"
            open(os.path.join(out, "item_cold_wilcoxon.md"), "w").write(
                f"NDCG@20 difference vs {REF_CONTENT} (same model, same seed); * = paired Wilcoxon, Holm-corrected "
                f"over {len(w)} tests, p<0.05.\n\n" + md_table(piv) + "\n")
        lp = wilcoxon_vs_ref(item, per_user, ref="plot_bge", contents=["llm_enriched"])
        if len(lp):
            t = lp.assign(diff=lp["diff"].map("{:+.4f}".format), p_holm=lp.p_holm.map("{:.3g}".format),
                          sig=np.where(lp.p_holm < 0.05, np.where(lp["diff"] > 0, "▲", "▼"), ""))
            open(os.path.join(out, "item_cold_llm_vs_plot.md"), "w").write(
                f"NDCG@20 difference llm_enriched - plot_bge (same model, same seed); paired Wilcoxon, Holm over "
                f"{len(lp)} tests; ▲/▼ significant at 0.05.\n\n"
                + md_table(t[["model", "seed", "diff", "p_holm", "sig"]].set_index("model")) + "\n")
        pb = popularity_breakdown(export, {k: v for k, v in per_user.items() if k[2] in MAIN_ITEM_CONTENTS + ["-"]})
        if len(pb):
            piv = pb.groupby(["model", "content", "bucket"], observed=True).recall.mean().map("{:.3f}".format).unstack("bucket")
            piv.index = [f"{m} / {c}" for m, c in piv.index]
            piv.index.name = "model / content"
            open(os.path.join(out, "item_cold_popularity.md"), "w").write(
                "Recall@20 of cold test items, by popularity quartile of the item in the cold test set "
                "(mean over seeds).\n\n" + md_table(piv) + "\n")
    if len(user):
        md.append("## User cold-start (k=0): cold-test NDCG@20\n\n" + md_table(mean_spread(user, "model", "content", "ndcg@20")))
        md.append("## User cold-start (k=0): cold-test Recall@20\n\n" + md_table(mean_spread(user, "model", "content", "recall@20")))
    up = user_vs_pop(df, per_user)
    if up:
        md.append(up)
    nz = nozip_ablation(df, per_user)
    if nz:
        md.append(nz)
    open(os.path.join(out, "coldrec_main.md"), "w").write("\n\n".join(md) + "\n")
    print("\n\n".join(md))
    missing = df[~df.has_recs.astype(bool)]
    if len(missing):
        print(f"\n{len(missing)} runs without a recs dump (no per-user tests for them):",
              ", ".join(f"{r.model}/{r.content}/s{r.seed}" for r in missing.itertuples()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default=os.path.join(ROOT, "data", "colab_export"))
    main(ap.parse_args().export)
