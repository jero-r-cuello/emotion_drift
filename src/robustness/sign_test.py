"""Across-model test of the domain x read-out interaction (Figure 11 / Section 4.2).

Unit of analysis: the model (n = 7). For each model and domain, plateau selectivity at the
prompt and at the generated last token is recomputed at full precision from the per-layer
sweeps (results/slot_sweep_<model>_<domain>.csv, Ekman, residual stream; plateau = layers
floor(0.5 L) .. floor(0.85 L), which reproduces capture_slots_ekman_plateau.csv exactly).

Delta_d = gen - prompt in domain d. Tested claims (two-sided exact binomial sign test, and
the exact Wilcoxon signed-rank test as a companion):
  Delta_AI > 0, Delta_3rd < 0, Delta_conv < 0                      (simple effects)
  Delta_AI - Delta_3rd > 0, Delta_AI - Delta_conv > 0               (interaction)
  Delta_AI - mean(Delta_3rd, Delta_conv) > 0                        (interaction, pooled)
With n = 7 the smallest attainable two-sided p is 2 / 2^7 = 0.0156.

Outputs (data/10_sign_test/): per_model.csv, tests.csv, summary.txt
Run from the repository root:  python -m src.robustness.sign_test
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "10_sign_test"
REF = ROOT / "results_human_centric_rerun" / "04_capture_slots" / "capture_slots_ekman_plateau.csv"
STD = {"ai_centric": "aicentric", "human_3rd": "humanprompts", "human_conversation": "humanconv"}
OLD = {"ai_centric": "aicentric", "human_3rd": "human3rd", "human_conversation": "humanconv"}
MODELS = {"Llama-2-7b": ("Llama", OLD), "Llama-3.1-8B": ("Llama31", STD), "Qwen2.5-14B": ("Qwen", OLD),
          "Qwen3-14B": ("Qwen314", STD), "GLM-4-32B": ("GLM4", STD), "gemma-4-12b": ("Gemma4", STD),
          "Qwen3.6-27B": ("Qwen36", STD)}
SLOTS = {"prompt": "last_token_activation", "gen": "gen_last_token_activation"}


def plateau(model: str, domain: str) -> dict:
    tag, names = MODELS[model]
    d = pd.read_csv(ROOT / "results" / f"slot_sweep_{tag}_{names[domain]}.csv")
    d = d[d["taxonomy"] == "ekman_basic_emotions"]
    n_layers = int(d["layer"].max()) + 1
    lo, hi = int(0.5 * n_layers), int(0.85 * n_layers)
    out = {"model": model, "domain": domain, "layers": f"{lo}-{hi}"}
    for pos, slot in SLOTS.items():
        s = d[(d["slot"] == slot) & d["layer"].between(lo, hi)]
        out[pos] = float(s["normalized_f1"].mean())
    return out


def test(name: str, x: np.ndarray) -> dict:
    k = int((x > 0).sum())
    return {"claim": name, "models_for": f"{k} of {len(x)}", "p_sign": binomtest(k, len(x), 0.5).pvalue,
            "p_wilcoxon": wilcoxon(x, method="exact").pvalue, "median": float(np.median(x)),
            "min": float(x.min()), "max": float(x.max())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    long = pd.DataFrame([plateau(m, d) for m in MODELS for d in STD])

    # check against the rounded CSV behind Figure 11
    ref = pd.read_csv(REF).merge(long, on=["model", "domain"])
    assert np.allclose(ref["prompt_last"], ref["prompt"].round(3)) and np.allclose(ref["gen_last"], ref["gen"].round(3))

    long["delta"] = long["gen"] - long["prompt"]
    w = long.pivot(index="model", columns="domain", values="delta").reindex(list(MODELS))
    w.columns = [f"delta_{c}" for c in w.columns]
    w["int_vs_3rd"] = w["delta_ai_centric"] - w["delta_human_3rd"]
    w["int_vs_conv"] = w["delta_ai_centric"] - w["delta_human_conversation"]
    w["int_vs_mean_human"] = w["delta_ai_centric"] - (w["delta_human_3rd"] + w["delta_human_conversation"]) / 2
    per_model = long.pivot(index="model", columns="domain", values=["prompt", "gen"]).reindex(list(MODELS))
    per_model.columns = [f"{a}_{b}" for a, b in per_model.columns]
    per_model = per_model.join(w)
    per_model.to_csv(OUT / "per_model.csv")

    tests = pd.DataFrame([
        test("AI-centric rises (gen > prompt)", w["delta_ai_centric"].to_numpy()),
        test("Human 3rd falls (gen < prompt)", -w["delta_human_3rd"].to_numpy()),
        test("Human conv falls (gen < prompt)", -w["delta_human_conversation"].to_numpy()),
        test("Delta AI > Delta human 3rd", w["int_vs_3rd"].to_numpy()),
        test("Delta AI > Delta human conv", w["int_vs_conv"].to_numpy()),
        test("Delta AI > mean Delta human", w["int_vs_mean_human"].to_numpy()),
    ])
    tests.to_csv(OUT / "tests.csv", index=False)

    with open(OUT / "summary.txt", "w", encoding="utf-8") as f:
        f.write("Plateau selectivity (Ekman), prompt vs generated last token, full precision\n\n")
        f.write(per_model.round(4).to_string() + "\n\n")
        f.write("Two-sided exact tests, model as unit (n = 7)\n\n")
        f.write(tests.round(4).to_string(index=False) + "\n")
    print((OUT / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
