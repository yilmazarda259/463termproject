"""Fetch English-Wikipedia plot sections for the 3706 ML-1M movies.

Route (most reliable first):
  1. imdbId (ML-25M links.csv) -> Wikidata P345 -> enwiki sitelink          [exact]
  2. no sitelink / no imdbId: try "<title> (<year> film)", "<title> (film)", "<title>"
     and accept a page only if its text mentions the release year and "film" [heuristic, flagged]
Plot = text of the first level-2 section named Plot / Plot summary / Synopsis / Premise / Story / Summary,
with wiki markup removed (mwparserfromhell.strip_code).

Pages are fetched as wikitext, 50 titles per API request (~80 requests in total), sequentially with a
pause between requests: per-page plaintext requests hit Wikipedia's rate limit (HTTP 429).
Wikipedia text is CC BY-SA 4.0: attribute in the report; derived data is not redistributed.

Output: data/processed/plots.csv  (item, movieId, title, year, wiki_title, source, plot)
Cache:  data/raw/wiki_pages.jsonl (title -> wikitext; resumable, delete to refetch)

  python src/data/fetch_wikipedia_plots.py [--limit N]
"""
import argparse
import json
import os
import re
import time

import mwparserfromhell
import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PROC = os.path.join(ROOT, "data", "processed")
CACHE = os.path.join(ROOT, "data", "raw", "wiki_pages.jsonl")
UA = "ceng463-coursework-plots/0.2 (academic course project)"
WIKI_API = "https://en.wikipedia.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"
PLOT_RE = r"^\s*(Plot|Plot summary|Plot synopsis|Synopsis|Premise|Story|Summary)\s*$"
MAX_CHARS = 4000
BATCH = 50
PAUSE = 1.0

session = requests.Session()
session.headers["User-Agent"] = UA


def get(url, method="GET", **params):
    last = None
    for attempt in range(8):
        try:
            r = (session.post(url, data=params, timeout=60) if method == "POST"
                 else session.get(url, params=params, timeout=60))
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after") or 0) or 5 * 2 ** attempt
                last = f"HTTP {r.status_code}"
                time.sleep(min(wait, 300))
                continue
            r.raise_for_status()
            d = r.json()
            if "error" in d and d["error"].get("code") == "maxlag":
                last = "maxlag"
                time.sleep(10)
                continue
            return d
        except (requests.RequestException, ValueError) as e:
            last = repr(e)
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"failed ({last}): {url}")


def imdb_to_enwiki(imdb_ids):
    """{ 'tt0114709': 'Toy Story', ... } via Wikidata P345 + enwiki sitelink."""
    out = {}
    ids = sorted(set(imdb_ids))
    for s in range(0, len(ids), 200):
        values = " ".join(f'"{i}"' for i in ids[s:s + 200])
        q = f"""SELECT ?imdb ?title WHERE {{
          VALUES ?imdb {{ {values} }}
          ?film wdt:P345 ?imdb .
          ?article schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title .
        }}"""
        res = get(SPARQL, method="POST", query=q, format="json")
        for b in res["results"]["bindings"]:
            out.setdefault(b["imdb"]["value"], b["title"]["value"])
        time.sleep(PAUSE)
    return out


class PageCache:
    """requested title -> (resolved title, wikitext); fetched in batches of 50."""

    def __init__(self, path):
        self.path, self.pages = path, {}
        if os.path.exists(path):
            for line in open(path):
                rec = json.loads(line)
                self.pages[rec["requested"]] = (rec["title"], rec["wikitext"])

    def fetch(self, titles):
        titles = [t for t in dict.fromkeys(titles) if t and t not in self.pages]
        with open(self.path, "a") as f:
            for s in range(0, len(titles), BATCH):
                chunk = titles[s:s + BATCH]
                d = get(WIKI_API, method="POST", action="query", prop="revisions", rvprop="content",
                        rvslots="main", redirects=1, format="json", formatversion=2, maxlag=5,
                        titles="|".join(chunk))
                q = d.get("query", {})
                # requested -> normalized -> redirect target
                alias = {n["from"]: n["to"] for n in q.get("normalized", [])}
                redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
                by_title = {p["title"]: p for p in q.get("pages", [])}
                for t in chunk:
                    final = redir.get(alias.get(t, t), alias.get(t, t))
                    p = by_title.get(final, {})
                    text = "" if p.get("missing") or "revisions" not in p else p["revisions"][0]["slots"]["main"]["content"]
                    rec = {"requested": t, "title": p.get("title") if text else None, "wikitext": text}
                    self.pages[t] = (rec["title"], text)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  pages {min(s + BATCH, len(titles))}/{len(titles)}", flush=True)
                time.sleep(PAUSE)

    def get(self, title):
        return self.pages.get(title, (None, ""))


def extract_plot(wikitext):
    if not wikitext:
        return ""
    secs = mwparserfromhell.parse(wikitext).get_sections(levels=[2], matches=PLOT_RE)
    if not secs:
        return ""
    text = secs[0].strip_code()
    text = re.sub(r"^\s*(Plot|Plot summary|Plot synopsis|Synopsis|Premise|Story|Summary)\s*\n", "", text)
    text = re.sub(r"\[\d+\]|\{\{.*?\}\}", "", text)
    return re.sub(r"\s+", " ", text).strip()[:MAX_CHARS]


def plain_head(wikitext, n=3000):
    return mwparserfromhell.parse(wikitext[:20000]).strip_code()[:n] if wikitext else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N movies (smoke test)")
    args = ap.parse_args()

    mv = pd.read_csv(os.path.join(PROC, "movies.csv"))
    if args.limit:
        mv = mv.head(args.limit)
    imdb = {int(r.item): f"tt{int(r.imdbId):07d}" for r in mv.itertuples() if pd.notna(r.imdbId)}
    mapping = imdb_to_enwiki(imdb.values())
    print(f"Wikidata sitelinks: {len(mapping)}/{len(imdb)} imdbIds", flush=True)

    cache = PageCache(CACHE)
    wiki_title = {int(r.item): mapping.get(imdb.get(int(r.item))) for r in mv.itertuples()}
    cache.fetch(wiki_title.values())

    # fallback for movies without a sitelink: candidate titles, validated by year + "film"
    missing = mv[[wiki_title[int(i)] is None for i in mv["item"]]]
    cands = {int(r.item): [f"{r.title} ({r.year} film)", f"{r.title} (film)", r.title] for r in missing.itertuples()}
    cache.fetch([c for cs in cands.values() for c in cs])

    rows = []
    for r in mv.itertuples():
        item = int(r.item)
        base = dict(item=item, movieId=int(r.movieId), title=r.title, year=int(r.year))
        if wiki_title[item]:
            title, text = cache.get(wiki_title[item])
            rows.append({**base, "wiki_title": title, "source": "wikidata", "plot": extract_plot(text)})
            continue
        rec = {**base, "wiki_title": None, "source": "none", "plot": ""}
        for c in cands[item]:
            title, text = cache.get(c)
            head = plain_head(text)
            if title and str(r.year) in head and "film" in head.lower():
                plot = extract_plot(text)
                if plot:
                    rec = {**base, "wiki_title": title, "source": "title_search", "plot": plot}
                    break
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(PROC, "plots.csv"), index=False)
    has = out["plot"].fillna("").str.len() > 0
    print(f"plots.csv: {has.sum()}/{len(out)} with plot ({has.mean():.1%}) | by source:",
          out[has].source.value_counts().to_dict(), "| median length:", int(out[has]["plot"].str.len().median()))


if __name__ == "__main__":
    main()
