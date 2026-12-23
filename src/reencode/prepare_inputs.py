"""Build the input files for the re-encoding control. Runs locally.

One gzipped JSONL per model with every response: prompt_key, domain, prompt,
response, the judge's primary Ekman label, and `rank`, a random position
(seed 42) shared by all models within a domain. `extract_activations.py
--per-domain N` keeps the N lowest ranks, so a subsample is random and the
same stimuli are used for every model.

Run from the repository root:
  python -m src.reencode.prepare_inputs --models Qwen2.5-14B-Instruct GLM-4-32B-0414
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "08_reencode" / "inputs"
DOMAINS = {"aicentric": "ai_centric", "humanprompts": "human_3rd", "humanconv": "human_conversation"}
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen2.5-14B-Instruct", "GLM-4-32B-0414"],
                    help="names as in data/05_sentiment/<name>_ekman_basic_emotions.pkl")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # one shared random rank per (domain, prompt_key)
    ranks = {}
    all_keys = {d: set() for d in DOMAINS.values()}
    frames = {}
    for m in args.models:
        d = pd.read_pickle(ROOT / "data" / "05_sentiment" / f"{m}_ekman_basic_emotions.pkl")
        d = d[d["first_label"].notna() & d["generated_text"].fillna("").str.strip().ne("")].copy()
        d["domain"] = d["dataset"].map(DOMAINS)
        d = d.drop_duplicates(["domain", "prompt_key"])
        frames[m] = d
        for dom, g in d.groupby("domain"):
            all_keys[dom] |= set(g["prompt_key"])
    rng = np.random.default_rng(SEED)
    for dom, keys in all_keys.items():
        perm = rng.permutation(sorted(keys))
        ranks.update({(dom, k): i for i, k in enumerate(perm)})

    for m, d in frames.items():
        path = OUT / f"{m}.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in d.itertuples(index=False):
                f.write(json.dumps({"prompt_key": r.prompt_key, "domain": r.domain, "prompt": r.prompt,
                                    "response": r.generated_text, "label": r.first_label,
                                    "rank": int(ranks[(r.domain, r.prompt_key)])}, ensure_ascii=False) + "\n")
        print(f"{m}: {len(d)} responses -> {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")
        print(d.groupby("domain").size().to_string())


if __name__ == "__main__":
    main()
