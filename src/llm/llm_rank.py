"""D1a: LLMRank-style zero-shot listwise ranking of 20 candidates for cold users (Hou et al. 2023, arXiv 2305.08845).

The LLM sees the user's first k watched movies (k=0: demographics only, the strict cold-start / PromptRec
condition) and 20 candidates (1 held-out positive + 19 negatives, see make_candidates.py) and must rank all 20.

  --mask_titles : every movie is shown as "a {year} {genres} movie" instead of its title (memorisation ablation)
  --n_perm n    : rank each user under n candidate orderings (the 1st is the stored order) and aggregate by
                  Borda count (LLMRank's bootstrapping against position bias)
  --backend mock: seeded random permutation in the same text format (pipeline test without vLLM / GPU)

Self-contained on purpose (no project imports): the Colab notebook writes this file with %%writefile.
Resumable: users already in --out are skipped; results are appended after every chunk.
Output jsonl, one line per user: {user, k, ranking:[item ids], n_parsed, n_fallback, raw, ...}

  python llm_rank.py --cands data/llm_rank/candidates_s0_uniform.jsonl --movies data/processed/movies.csv \
      --k 3 --out results/llm_rank/qwen7b_k3.jsonl [--mask_titles] [--n_perm 3] [--backend mock]
"""
import argparse
import json
import os
import re
import zlib

import numpy as np
import pandas as pd

N_CANDS = 20
SYSTEM = "You are a movie recommender system."


# ----------------------------------------------------------------------------------------------- parsing
def parse_ranking(text, n=N_CANDS):
    """Candidate indices (0-based) in the order the model wrote them.

    Prefers the "[n]" pattern; if no valid "[n]" is found, falls back to numbers at the start of lines
    ("3. Title", "3) Title", "3 - Title"). Out-of-range numbers and repeats are ignored; candidates the
    model did not mention are appended in their given order. Returns (ranking, n_valid_parsed).
    """
    text = text or ""

    def collect(nums):
        out, seen = [], set()
        for s in nums:
            i = int(s) - 1
            if 0 <= i < n and i not in seen:
                seen.add(i)
                out.append(i)
        return out

    found = collect(re.findall(r"\[\s*(\d{1,3})\s*\]", text))
    if not found:
        found = collect(re.findall(r"^\s*(?:#|No\.?\s*)?(\d{1,3})(?=[\s.):\-]|$)", text, flags=re.M))
    n_valid = len(found)
    seen = set(found)
    return found + [i for i in range(n) if i not in seen], n_valid


def borda(rankings, n=N_CANDS):
    """Borda count over rankings of the same item set (each a list of item ids, best first).

    An item at position p of a list gets n - p points; ties are broken by the first ranking.
    """
    score = {}
    for r in rankings:
        for p, it in enumerate(r):
            score[it] = score.get(it, 0) + (n - p)
    first = {it: p for p, it in enumerate(rankings[0])}
    return sorted(score, key=lambda it: (-score[it], first[it]))


# ----------------------------------------------------------------------------------------------- prompts
def describe(row, mask):
    if mask:
        return f"a {row['year']} {row['genres'].replace('|', '/')} movie"
    return f"{row['title']} ({row['year']})"


def demographics_sentence(rec):
    s = f"I am a {rec['gender']}, aged {rec['age']}"
    occ = rec.get("occupation", "")
    if occ and not occ.startswith("other"):
        s += f", working as {occ}"
    return s + "."


def user_prompt(rec, cand_order, k, movies, mask):
    """LLMRank prompt. cand_order: the candidate item ids in the order shown to the model."""
    n = len(cand_order)
    if k > 0:
        hist = "\n".join(f"{j + 1}. {describe(movies[i], mask)}" for j, i in enumerate(rec["support"][:k]))
        head = f"I've watched the following movies in the past in order:\n{hist}\n\n"
        basis = "my watching history"
    else:
        head = demographics_sentence(rec) + "\n\n"
        basis = "my profile"
    cands = "\n".join(f"[{j + 1}] {describe(movies[i], mask)}" for j, i in enumerate(cand_order))
    return (f"{head}Now there are {n} candidate movies that I can watch next:\n{cands}\n\n"
            f"Please rank these {n} movies by measuring the possibilities that I would like to watch next most, "
            f"according to {basis}. Answer with all {n} candidate numbers, best first, one per line in the form "
            f"[n] Title. Do not add explanations.")


def candidate_orders(rec, n_perm, seed):
    """Order 0 is the stored (already shuffled) order; further orders are seeded permutations of it."""
    orders = [list(rec["cands"])]
    for p in range(1, n_perm):
        o = list(rec["cands"])
        np.random.default_rng([seed, rec["user"], p]).shuffle(o)
        orders.append(o)
    return orders


# ----------------------------------------------------------------------------------------------- backends
class MockBackend:
    """Random ranking written in the expected answer format; deterministic given the prompt and seed."""

    def __init__(self, seed=0):
        self.seed = seed

    def generate(self, prompts, max_tokens):
        outs = []
        for p in prompts:
            lines = re.findall(r"^\[(\d+)\] (.*)$", p, flags=re.M)
            perm = np.random.default_rng([self.seed, zlib.crc32(p.encode())]).permutation(len(lines))
            outs.append("\n".join(f"[{lines[j][0]}] {lines[j][1]}" for j in perm))
        return outs

    def format(self, user_msg):
        return f"{SYSTEM}\n\n{user_msg}"


class VLLMBackend:
    def __init__(self, model, max_model_len=2048, seed=0):
        from vllm import LLM  # lazy: vLLM is only installed on Colab
        self.llm = LLM(model=model, dtype="half", max_model_len=max_model_len, gpu_memory_utilization=0.90,
                       seed=seed, quantization="awq" if "AWQ" in model else None)
        self.tok = self.llm.get_tokenizer()
        self.seed = seed

    def format(self, user_msg):
        return self.tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": user_msg}],
                                            tokenize=False, add_generation_prompt=True)

    def generate(self, prompts, max_tokens):
        from vllm import SamplingParams
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=self.seed)
        return [o.outputs[0].text for o in self.llm.generate(prompts, params)]


def make_backend(name, model, seed=0):
    return MockBackend(seed) if name == "mock" else VLLMBackend(model, seed=seed)


# ----------------------------------------------------------------------------------------------- main
def rank_users(recs, backend, movies, k, mask, n_perm, max_tokens, seed):
    """One output record per user (all users of recs in a single generate call)."""
    prompts, meta = [], []
    for rec in recs:
        for order in candidate_orders(rec, n_perm, seed):
            prompts.append(backend.format(user_prompt(rec, order, k, movies, mask)))
            meta.append((rec, order))
    texts = backend.generate(prompts, max_tokens)
    out, by_user = [], {}
    for (rec, order), text in zip(meta, texts):
        idx, n_valid = parse_ranking(text, len(order))
        by_user.setdefault(rec["user"], []).append(([order[i] for i in idx], n_valid, text))
    for rec in recs:
        runs = by_user[rec["user"]]
        n_parsed = [r[1] for r in runs]
        o = {"user": rec["user"], "k": k, "ranking": borda([r[0] for r in runs]) if n_perm > 1 else runs[0][0],
             "n_parsed": float(np.mean(n_parsed)) if n_perm > 1 else n_parsed[0],
             "n_fallback": int(sum(len(rec["cands"]) - x for x in n_parsed)),
             "raw": [r[2] for r in runs] if n_perm > 1 else runs[0][2],
             "mask_titles": mask, "n_perm": n_perm}
        if n_perm > 1:
            o["n_parsed_per_perm"] = n_parsed
            o["rankings_per_perm"] = [r[0] for r in runs]
        out.append(o)
    return out


def main(argv=None, backend=None):
    """CLI entry point. Pass an already-built `backend` to reuse one loaded model across runs (notebook)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--movies", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "mock"])
    ap.add_argument("--mask_titles", action="store_true")
    ap.add_argument("--n_perm", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--chunk", type=int, default=100, help="users per generate call; output saved after each")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    mv = pd.read_csv(args.movies)
    movies = {int(r.item): {"title": r.title, "year": int(r.year), "genres": r.genres} for r in mv.itertuples()}
    with open(args.cands) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        recs = recs[:args.limit]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(line)["user"] for line in f if line.strip()}
    todo = [r for r in recs if r["user"] not in done]
    print(f"k={args.k} mask={args.mask_titles} n_perm={args.n_perm}: done {len(done)}, to rank {len(todo)} "
          f"-> {args.out}", flush=True)
    if not todo:
        return args.out
    if backend is None:
        backend = make_backend(args.backend, args.model, args.seed)
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for s in range(0, len(todo), args.chunk):
        res = rank_users(todo[s:s + args.chunk], backend, movies, args.k, args.mask_titles, args.n_perm,
                         args.max_tokens, args.seed)
        with open(args.out, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        npar = [r["n_parsed"] for r in res]
        print(f"  saved {len(done) + s + len(res)}/{len(recs)}  mean n_parsed={np.mean(npar):.2f}", flush=True)
    return args.out


if __name__ == "__main__":
    main()
