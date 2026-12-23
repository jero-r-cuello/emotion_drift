"""Primary-label class counts per model x domain x taxonomy (Appendix D).

Ekman: the labels the probes were trained on (data/05_sentiment/<model>_ekman_basic_emotions.pkl,
column first_label). Plutchik and GoEmotions: GPT-5-mini's first label from the cached batch
results (data/06_second_annotator/samples/gpt5mini_labels.csv.gz, built by
src.second_annotator.make_samples). GLM-4 and Gemma-4 AI-centric miss the Plutchik/GoEmotions
labels for a block of prompts (9,000 and 4,500 responses), so those cells have fewer responses.

Classes with fewer than 5 responses are dropped, as for the probes.

Outputs (data/09_class_counts/):
  class_counts_long.csv   model, domain, taxonomy, label, n, share (after the MIN_CLASS filter)
  class_summary.csv       per cell: n, n_classes, majority label and share, effective number of
                          classes exp(H), smallest class n
  ekman_shares.csv        Ekman class shares (%) per model x domain, wide
  summary.txt             readable tables

Run from the repository root:  python -m src.robustness.class_counts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "09_class_counts"
MIN_CLASS = 5
DOMAINS = {"aicentric": "ai_centric", "humanprompts": "human_3rd", "humanconv": "human_conv"}
MODELS = ["Llama-2-7b-chat-hf", "Llama-3.1-8B-Instruct", "Qwen2.5-14B-Instruct", "Qwen3-14B",
          "Qwen3.6-27B", "gemma-4-12b-it", "GLM-4-32B-0414"]
TAX = {"ekman_basic_emotions": "Ekman", "plutchik_wheel": "Plutchik", "go_emotions": "GoEmotions"}


def load_labels() -> pd.DataFrame:
    parts = []
    for m in MODELS:
        d = pd.read_pickle(ROOT / "data" / "05_sentiment" / f"{m}_ekman_basic_emotions.pkl")
        d = d[d["first_label"].notna()]
        parts.append(pd.DataFrame({"model": m, "domain": d["dataset"].map(DOMAINS), "taxonomy": "Ekman",
                                   "label": d["first_label"].str.lower()}))
    g = pd.read_csv(ROOT / "data" / "06_second_annotator" / "samples" / "gpt5mini_labels.csv.gz")
    g = g[g["taxonomy"].isin(["plutchik_wheel", "go_emotions"])]
    g["label"] = g["gpt_labels"].map(lambda s: (json.loads(s) or [None])[0])
    g = g[g["label"].notna()]
    parts.append(pd.DataFrame({"model": g["source_model"], "domain": g["domain"],
                               "taxonomy": g["taxonomy"].map(TAX), "label": g["label"]}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lab = load_labels()
    counts = lab.groupby(["model", "domain", "taxonomy", "label"]).size().rename("n").reset_index()
    counts = counts[counts["n"] >= MIN_CLASS].copy()
    counts["share"] = counts["n"] / counts.groupby(["model", "domain", "taxonomy"])["n"].transform("sum")
    counts.to_csv(OUT / "class_counts_long.csv", index=False)

    def cell(g: pd.DataFrame) -> pd.Series:
        p = g["share"].to_numpy()
        top = g.loc[g["n"].idxmax()]
        return pd.Series({"n": int(g["n"].sum()), "n_classes": len(g), "majority": top["label"],
                          "majority_share": float(top["share"]),
                          "eff_classes": float(np.exp(-(p * np.log(p)).sum())), "min_class_n": int(g["n"].min())})

    summ = counts.groupby(["taxonomy", "model", "domain"]).apply(cell, include_groups=False).reset_index()
    summ.to_csv(OUT / "class_summary.csv", index=False)

    ek = counts[counts["taxonomy"] == "Ekman"]
    shares = (ek.pivot_table(index=["model", "domain"], columns="label", values="share", fill_value=0) * 100).round(1)
    shares.to_csv(OUT / "ekman_shares.csv")

    with open(OUT / "summary.txt", "w", encoding="utf-8") as f:
        pd.set_option("display.width", 200)
        for t in ["Ekman", "Plutchik", "GoEmotions"]:
            s = summ[summ["taxonomy"] == t].drop(columns="taxonomy")
            f.write(f"\n=== {t}: per model x domain (classes with >= {MIN_CLASS} responses)\n")
            f.write(s.round(3).to_string(index=False) + "\n")
        f.write("\n=== Ekman class shares (%)\n" + shares.to_string() + "\n")
        f.write("\nDistributions differ between models: compare domains within a model, not averages over models.\n")
    print((OUT / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
