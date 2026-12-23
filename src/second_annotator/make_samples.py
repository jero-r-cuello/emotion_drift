"""Build the response samples for the second-annotator run.

1. Extract GPT-5-mini's labels (all three taxonomies) from the final
   batch_results files of the seven models and cache them.
2. Per domain, keep the prompt_keys that are usable in all seven models
   (same prompt text, non-empty response, valid GPT-5-mini Ekman label).
   Plutchik/GoEmotions are NOT required here: the GPT-5-mini batch files of
   GLM-4 and Gemma-4 (AI-centric) miss those two taxonomies for a contiguous
   block of prompts (a resubmitted chunk), and requiring them would drop whole
   emotion concepts from the sample. Instead, annotate.py skips a taxonomy for
   a response that has no GPT-5-mini label to compare against.
3. Draw one random permutation per domain (seed 42). The first N_PRIMARY keys
   form the sample for Llama-2 and Qwen2.5; the first N_SECONDARY keys (a
   subset) form the sample for the other five models. All models are therefore
   compared on the same stimuli.

Outputs (data/06_second_annotator/samples/):
  gpt5mini_labels.csv.gz   GPT-5-mini labels for every response of the 7 models
  corpus_sample.csv        the sampled responses with their GPT-5-mini labels
  sample_report.txt        counts and sanity checks

Run from the repository root:  python -m src.second_annotator.make_samples
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src.second_annotator.common import (DOMAINS, N_PRIMARY, N_SECONDARY, PRIMARY_MODELS, ROOT, RUNS,
                                         SAMPLES_DIR, SEED, TAXONOMIES, custom_id_parts,
                                         extract_json_object, gpt_text_from_batch_line, normalise_labels)

CID = re.compile(r'"custom_id":\s*"([^"]+)"')


def load_gpt_labels(model: str, dom: str) -> tuple[pd.DataFrame, dict]:
    path = ROOT / "data" / "04_annotated" / f"batch_results_{RUNS[model]}_{dom}.jsonl"
    rows, stats = {}, {"lines": 0, "errors": 0, "unparsed": 0, "duplicates": 0}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["lines"] += 1
            obj = json.loads(line)
            key, tax = custom_id_parts(obj["custom_id"])
            if obj.get("error") or (obj.get("response") or {}).get("status_code") != 200:
                stats["errors"] += 1
                continue
            parsed = extract_json_object(gpt_text_from_batch_line(obj))
            labels, invalid = normalise_labels((parsed or {}).get("emotions"), tax)
            if not labels:
                stats["unparsed"] += 1
            if (key, tax) in rows:
                stats["duplicates"] += 1
                if rows[(key, tax)][0]:      # keep the first usable annotation
                    continue
            rows[(key, tax)] = (labels, invalid)
    df = pd.DataFrame([(k, t, json.dumps(l), json.dumps(i)) for (k, t), (l, i) in rows.items()],
                      columns=["prompt_key", "taxonomy", "gpt_labels", "gpt_invalid"])
    df.insert(0, "domain", DOMAINS[dom])
    df.insert(0, "source_model", model)
    return df, stats


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    report = []

    # ---- 1. GPT-5-mini labels -------------------------------------------------
    gpt_parts = []
    for model in RUNS:
        for dom in DOMAINS:
            df, st = load_gpt_labels(model, dom)
            gpt_parts.append(df)
            msg = f"[gpt] {model:24s} {dom:13s} {st}"
            print(msg, flush=True)
            report.append(msg)
    gpt = pd.concat(gpt_parts, ignore_index=True)
    gpt.to_csv(SAMPLES_DIR / "gpt5mini_labels.csv.gz", index=False)
    wide = gpt.pivot_table(index=["source_model", "domain", "prompt_key"], columns="taxonomy",
                           values="gpt_labels", aggfunc="first")
    wide.columns = [f"gpt_{c}" for c in wide.columns]
    wide = wide.reset_index()

    # ---- 2. Responses + usable keys -------------------------------------------
    resp_parts = []
    for model in RUNS:
        pk = pd.read_pickle(ROOT / "data" / "05_sentiment" / f"{model}_ekman_basic_emotions.pkl")
        pk = pk[["dataset", "prompt_key", "prompt", "generated_text", "labels"]].copy()
        pk["domain"] = pk["dataset"].map(DOMAINS)
        pk["source_model"] = model
        resp_parts.append(pk.drop(columns="dataset"))
    resp = pd.concat(resp_parts, ignore_index=True)
    dup = resp.duplicated(["source_model", "domain", "prompt_key"]).sum()
    report.append(f"duplicate (model, domain, prompt_key) rows in pkl: {dup}")
    resp = resp.drop_duplicates(["source_model", "domain", "prompt_key"])
    resp = resp.merge(wide, on=["source_model", "domain", "prompt_key"], how="left")

    # sanity: pkl Ekman labels (what the probes used) vs our parse of the batch file
    def _norm(x):
        return normalise_labels(list(x) if isinstance(x, (list, tuple, np.ndarray)) else [], "ekman_basic_emotions")[0]
    first_pkl = resp["labels"].map(lambda x: (_norm(x) or [None])[0])
    first_gpt = resp["gpt_ekman_basic_emotions"].map(lambda s: (json.loads(s) or [None])[0] if isinstance(s, str) else None)
    both = first_pkl.notna() & first_gpt.notna()
    msg = f"sanity: primary Ekman label pkl == batch parse in {(first_pkl[both] == first_gpt[both]).mean():.4f} of {both.sum()} rows"
    print(msg)
    report.append(msg)

    for tax in TAXONOMIES:
        resp[f"gpt_{tax}"] = resp[f"gpt_{tax}"].fillna("[]")
    resp["usable"] = (resp["generated_text"].fillna("").str.strip().ne("")
                      & resp["gpt_ekman_basic_emotions"].ne("[]"))
    for tax in TAXONOMIES:
        miss = resp[resp[f"gpt_{tax}"].eq("[]")].groupby(["source_model", "domain"]).size()
        if len(miss):
            report.append(f"responses without a GPT-5-mini {tax} label:\n" + miss.to_string())

    sample_parts = []
    for dom in DOMAINS.values():
        d = resp[resp.domain == dom]
        usable = d.groupby("prompt_key")["usable"].agg(["all", "size"])
        keys = usable.index[(usable["all"]) & (usable["size"] == len(RUNS))]
        # same prompt text across models
        same_prompt = d[d.prompt_key.isin(keys)].groupby("prompt_key")["prompt"].nunique()
        keys = sorted(same_prompt.index[same_prompt == 1])
        msg = (f"[{dom}] keys in any model: {d.prompt_key.nunique()} | usable in all 7 with identical prompt: {len(keys)} "
               f"| prompt mismatches across models: {(same_prompt > 1).sum()}")
        print(msg)
        report.append(msg)
        rng = np.random.default_rng(SEED)
        perm = list(rng.permutation(keys))
        rank = {k: i for i, k in enumerate(perm)}
        for model in RUNS:
            n = N_PRIMARY if model in PRIMARY_MODELS else N_SECONDARY
            chosen = set(perm[:n])
            s = d[(d.source_model == model) & (d.prompt_key.isin(chosen))].copy()
            s["sample_rank"] = s.prompt_key.map(rank)
            sample_parts.append(s)

    sample = pd.concat(sample_parts, ignore_index=True).sort_values(["source_model", "domain", "sample_rank"])
    cols = ["source_model", "domain", "prompt_key", "sample_rank", "prompt", "generated_text"] + [f"gpt_{t}" for t in TAXONOMIES]
    sample[cols].to_csv(SAMPLES_DIR / "corpus_sample.csv", index=False, encoding="utf-8")

    counts = sample.groupby(["source_model", "domain"]).size().unstack()
    report.append("\nSample sizes (responses):\n" + counts.to_string())
    n_calls = sum(sample[f"gpt_{t}"].ne("[]").sum() for t in TAXONOMIES)
    report.append(f"\nTotal responses: {len(sample)} | annotation calls (taxonomies with a GPT-5-mini label): {n_calls}")
    for tax in TAXONOMIES:
        comparable = sample.groupby(["source_model", "domain"])[f"gpt_{tax}"].apply(lambda s: s.ne("[]").sum()).unstack()
        report.append(f"\nComparable responses, {tax}:\n" + comparable.to_string())
    for tax in TAXONOMIES:
        has = sample[sample[f"gpt_{tax}"].ne("[]")]
        dist = (has.assign(first=has[f"gpt_{tax}"].map(lambda s: json.loads(s)[0]))
                .groupby(["domain", "first"]).size().unstack(fill_value=0))
        report.append(f"\nGPT-5-mini primary-label counts in the sample, {tax}:\n" + dist.to_string())
    (SAMPLES_DIR / "sample_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report[-(len(TAXONOMIES) + 2):]))
    print(f"\nWrote {SAMPLES_DIR / 'corpus_sample.csv'}")


if __name__ == "__main__":
    main()
