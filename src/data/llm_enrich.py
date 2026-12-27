"""D2: LLM-written movie profiles (LLMRec-style knowledge enhancement), one generation per movie.

The LLM sees ONLY title, year and genres (no plot, no ratings), so `llm_enriched` measures what the
LLM adds from its own world knowledge. Caveat for the report: ML-1M movies are well known, so this
is partly memorisation (report §4.5, §6).

Runs on a GPU with vLLM (Colab T4: Qwen2.5-7B-Instruct-AWQ; fallback Qwen2.5-3B-Instruct fp16).
Resumable: finished items are kept in the output CSV and skipped.

  python src/data/llm_enrich.py --movies data/processed/movies.csv --out data/processed/llm_profiles.csv
"""
import argparse
import os
import re

import pandas as pd

SYSTEM = ("You are a film expert writing short, factual catalogue descriptions for a movie recommender. "
          "Do not invent facts; if you do not know the film, describe what its title, year and genres suggest "
          "and say so briefly.")
USER = """Film: {title} ({year})
Genres: {genres}

Write one paragraph of 80-120 words covering: main themes and subject matter, tone and mood, \
style (e.g. pacing, visuals, humour), and the kind of viewer who would enjoy it. \
Do not list cast or awards and do not reveal the ending. Plain text only."""


def build_prompts(tok, df):
    return [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": USER.format(title=r.title, year=r.year, genres=r.genres.replace("|", ", "))}],
        tokenize=False, add_generation_prompt=True) for r in df.itertuples()]


def clean(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movies", default="data/processed/movies.csv")
    ap.add_argument("--out", default="data/processed/llm_profiles.csv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=500, help="save after every chunk")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    mv = pd.read_csv(args.movies)
    if args.limit:
        mv = mv.head(args.limit)
    done = pd.read_csv(args.out) if os.path.exists(args.out) else pd.DataFrame(columns=["item", "profile", "model"])
    todo = mv[~mv.item.isin(done.item)]
    print(f"done: {len(done)}, to generate: {len(todo)}, model: {args.model}")
    if todo.empty:
        return

    llm = LLM(model=args.model, dtype="half", max_model_len=1024, gpu_memory_utilization=0.90, seed=0,
              quantization="awq" if "AWQ" in args.model else None)
    params = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=220, seed=0)
    tok = llm.get_tokenizer()
    for s in range(0, len(todo), args.chunk):
        part = todo.iloc[s:s + args.chunk]
        outs = llm.generate(build_prompts(tok, part), params)
        new = pd.DataFrame({"item": part.item.values, "profile": [clean(o.outputs[0].text) for o in outs],
                            "model": args.model})
        done = pd.concat([done, new], ignore_index=True)
        done.to_csv(args.out, index=False)
        print(f"  saved {len(done)}/{len(mv)}", flush=True)
    print(done.sample(3, random_state=0).to_string())


if __name__ == "__main__":
    main()
