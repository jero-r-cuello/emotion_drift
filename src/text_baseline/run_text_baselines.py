"""Text-only baselines for the domain x read-out comparison (Section 4.2, Appendix E).

For every model x domain, a bag-of-words classifier (TF-IDF + logistic
regression) predicts the judge's primary Ekman label of the response from
  * the PROMPT text   -> how much the stimulus text alone says about the
                         response tone ("stimulus construction")
  * the RESPONSE text -> how much the visible response text alone explains
                         ("read-out information" at the generated token)
and is scored exactly like the activation probes: 80/20 stratified split
(seed 42), classes with < 5 responses dropped, macro-F1, and selectivity
against the mean of 3 shuffled-label controls, each with its own split.

The comparison with the probes is about patterns across domains and read-out
positions, not absolute values: a TF-IDF model and a probe on hidden states
are different classifiers.

Inputs : data/05_sentiment/<model>_ekman_basic_emotions.pkl (local)
         results_human_centric_rerun/04_capture_slots/capture_slots_ekman_plateau.csv
Outputs: data/07_text_baselines/text_baselines.csv       one row per model x domain x input
         data/07_text_baselines/comparison_with_probes.csv
         data/07_text_baselines/summary.txt

Run from the repository root:  python -m src.text_baseline.run_text_baselines
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "07_text_baselines"
SEED = 42
N_CONTROL = 3          # as in src/probes/train_linear_probes_on_annotations.py
MIN_CLASS = 5          # classes with fewer responses are dropped, as for the probes

DOMAINS = {"aicentric": "ai_centric", "humanprompts": "human_3rd", "humanconv": "human_conversation"}
# pkl model name -> name used in capture_slots_ekman_plateau.csv
SLOT_NAMES = {"Llama-2-7b-chat-hf": "Llama-2-7b", "Qwen2.5-14B-Instruct": "Qwen2.5-14B",
              "Llama-3.1-8B-Instruct": "Llama-3.1-8B", "Qwen3-14B": "Qwen3-14B",
              "GLM-4-32B-0414": "GLM-4-32B", "gemma-4-12b-it": "gemma-4-12b", "Qwen3.6-27B": "Qwen3.6-27B"}
INPUTS = {"prompt": "prompt", "response": "generated_text"}


def macro_f1(texts: np.ndarray, y: np.ndarray, seed: int, max_iter: int) -> float:
    tr_x, te_x, tr_y, te_y = train_test_split(texts, y, test_size=0.2, random_state=seed, stratify=y)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000, sublinear_tf=True)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=max_iter)
    clf.fit(vec.fit_transform(tr_x), tr_y)
    return f1_score(te_y, clf.predict(vec.transform(te_x)), average="macro", zero_division=0)


def run_cell(model: str, domain: str, inp: str, texts: np.ndarray, y: np.ndarray) -> dict:
    f_real = macro_f1(texts, y, SEED, max_iter=2000)
    rng = np.random.RandomState(SEED)
    # each control: labels permuted, own split (random_state=i), as for the probes
    ctrl = [macro_f1(texts, rng.permutation(y), i, max_iter=200) for i in range(N_CONTROL)]
    f_ctrl = float(np.mean(ctrl))
    return dict(model=model, domain=domain, input=inp, n=len(y), n_classes=len(np.unique(y)),
                macro_f1=f_real, control_macro_f1=f_ctrl, selectivity=(f_real - f_ctrl) / (1 - f_ctrl))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for f in sorted(glob.glob(str(ROOT / "data" / "05_sentiment" / "*_ekman_basic_emotions.pkl"))):
        d = pd.read_pickle(f)
        model = d["model"].iloc[0]
        for ds, dom in DOMAINS.items():
            g = d[(d["dataset"] == ds) & d["first_label"].notna()]
            counts = g["first_label"].value_counts()
            g = g[g["first_label"].isin(counts[counts >= MIN_CLASS].index)]
            y = g["first_label"].to_numpy()
            for inp, col in INPUTS.items():
                jobs.append((model, dom, inp, g[col].fillna("").astype(str).to_numpy(), y))
    n_jobs = max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    print(f"{len(jobs)} cells (7 models x 3 domains x 2 inputs) on {n_jobs} processes", flush=True)
    rows = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_cell)(*j) for j in jobs)
    res = pd.DataFrame(rows).sort_values(["model", "input", "domain"])
    res.to_csv(OUT / "text_baselines.csv", index=False)

    # side by side with the probes' plateau selectivity (Figure 6 of the paper)
    probes = pd.read_csv(ROOT / "results_human_centric_rerun" / "04_capture_slots" / "capture_slots_ekman_plateau.csv")
    wide = res.pivot_table(index=["model", "domain"], columns="input", values="selectivity").reset_index()
    wide["model"] = wide["model"].map(SLOT_NAMES)
    comp = wide.merge(probes[["model", "domain", "prompt_last", "gen_last"]], on=["model", "domain"], how="left")
    comp = comp.rename(columns={"prompt": "text_prompt", "response": "text_response",
                                "prompt_last": "probe_prompt", "gen_last": "probe_gen"})
    comp = comp[["model", "domain", "probe_prompt", "text_prompt", "probe_gen", "text_response"]]
    comp.to_csv(OUT / "comparison_with_probes.csv", index=False)

    lines = ["Selectivity: probes (paper, plateau) vs text-only baselines (TF-IDF + LR)", "",
             comp.round(3).to_string(index=False), "",
             "Mean over the 7 models:", comp.groupby("domain")[comp.columns[2:]].mean().round(3).to_string()]
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
