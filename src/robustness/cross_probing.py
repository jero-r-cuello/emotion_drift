"""Cross-domain probing at the prompt read-out position (Section 4.2, cross-domain transfer).

Input: data/05_probe_testsplit/<model>/<domain>/: the Ekman probes trained at the
last prompt token (StandardScaler + LogisticRegression, C = 0.1, balanced) and the activations of
the exact 20 % test split they were evaluated on (1,600 prompts per domain, 5 plateau layers).

1. Transfer. Every probe is applied to the test activations of every domain (3 x 3 per model and
   layer). The diagonal is the in-domain score of the paper's probes.
     macro_f1      macro-F1 over the target domain's classes
     chance_f1     mean macro-F1 of the same predictions against 50 permutations of the target labels
     selectivity   (macro_f1 - chance_f1) / (1 - chance_f1), the same normalisation as the paper
2. Re-standardised transfer. As 1, but the probe's StandardScaler is replaced by the target
   domain's own mean and standard deviation (computed on the target activations, no labels). The
   logistic-regression weights are unchanged. If transfer recovers here, the domains share the
   emotion directions and differ by a shift of the activation distribution.
3. Probe-stability baseline. Within each domain, the 1,600 test activations are split into two
   stratified halves and a probe with the same recipe is trained on each. Same-class cosine and
   transfer between the two halves (within domain) are compared with the same quantities between
   half-probes of different domains (identical n). Repeated over --seeds splits.

Outputs (data/11_cross_probing/): transfer.csv, transfer_summary.csv, stability.csv,
stability_summary.csv, summary.txt. Each model's results are checkpointed in partial/ as soon as
they finish; after an interruption, rerunning the same command skips the finished models.
Run from the repository root:  python -m src.robustness.cross_probing
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "05_probe_testsplit"
OUT = ROOT / "data" / "11_cross_probing"
MODELS = ["llama2", "llama31", "qwen25", "qwen314", "qwen36", "gemma4", "glm4"]
DOMAINS = ["ai_centric", "human_3rd", "human_conv"]
N_PERM = 50


def load(model: str, dom: str):
    d = np.load(SRC / model / dom / "test_activations_fp16.npz", allow_pickle=True)
    meta = pd.read_json(SRC / model / dom / "meta.json", typ="series")
    return d, [int(x) for x in meta["repo_layers"]]


def score(pred, y, rng) -> dict:
    labels = sorted(set(y))
    f = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
    ch = np.mean([f1_score(rng.permutation(y), pred, labels=labels, average="macro", zero_division=0)
                  for _ in range(N_PERM)])
    return dict(macro_f1=f, chance_f1=ch, selectivity=(f - ch) / (1 - ch))


def same_class_cos(a: LogisticRegression, b: LogisticRegression) -> float:
    shared = [c for c in a.classes_ if c in b.classes_]
    wa = {c: a.coef_[i] for i, c in enumerate(a.classes_)}
    wb = {c: b.coef_[i] for i, c in enumerate(b.classes_)}
    return float(np.mean([wa[c] @ wb[c] / (np.linalg.norm(wa[c]) * np.linalg.norm(wb[c])) for c in shared]))


def transfer(model: str) -> list[dict]:
    rng = np.random.RandomState(0)
    data = {dom: load(model, dom) for dom in DOMAINS}
    layers = data[DOMAINS[0]][1]
    rows = []
    for layer in layers:
        X = {dom: data[dom][0][f"layer_{layer}"].astype(np.float32) for dom in DOMAINS}
        y = {dom: data[dom][0]["ekman_label"].astype(str) for dom in DOMAINS}
        probes = {dom: joblib.load(SRC / model / dom / "probes" / f"layer_{layer}.joblib") for dom in DOMAINS}
        for src, tgt in itertools.product(DOMAINS, DOMAINS):
            clf = probes[src]
            lr = clf[-1]
            direct = score(clf.predict(X[tgt]), y[tgt], rng)
            Xs = (X[tgt] - X[tgt].mean(0)) / (X[tgt].std(0) + 1e-6)
            restd = score(lr.predict(Xs), y[tgt], rng)
            rows.append(dict(model=model, layer=layer, source=src, target=tgt,
                             cos_same_class=same_class_cos(lr, probes[tgt][-1]),
                             **direct, **{f"restd_{k}": v for k, v in restd.items()}))
    return rows


def fit(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=500)).fit(X, y)


def stability(model: str, seeds: int, layer_pick: str) -> list[dict]:
    rng = np.random.RandomState(1)
    data = {dom: load(model, dom) for dom in DOMAINS}
    layers = data[DOMAINS[0]][1]
    layers = [layers[len(layers) // 2]] if layer_pick == "middle" else layers
    rows = []
    for layer in layers:
        X = {dom: data[dom][0][f"layer_{layer}"].astype(np.float32) for dom in DOMAINS}
        y = {dom: data[dom][0]["ekman_label"].astype(str) for dom in DOMAINS}
        for s in range(seeds):
            halves = {}
            for dom in DOMAINS:
                vc = pd.Series(y[dom]).value_counts()
                keep = np.isin(y[dom], vc[vc >= 4].index)      # stratification needs >= 2 per half
                idx = np.where(keep)[0]
                a, b = train_test_split(idx, test_size=0.5, random_state=s, stratify=y[dom][idx])
                halves[dom] = (a, b, fit(X[dom][a], y[dom][a]), fit(X[dom][b], y[dom][b]))
            for d1, d2 in itertools.combinations_with_replacement(DOMAINS, 2):
                a1, b1, p1a, p1b = halves[d1]
                a2, b2, p2a, p2b = halves[d2]
                if d1 == d2:
                    pairs = [(p1a, p1b, d1, b1), (p1b, p1a, d1, a1)]     # probe on one half, test on the other
                    cos = same_class_cos(p1a[-1], p1b[-1])
                else:
                    pairs = [(p1a, p2b, d2, b2), (p2a, p1b, d1, b1)]     # held-out half of the other domain
                    cos = np.mean([same_class_cos(p1a[-1], p2a[-1]), same_class_cos(p1b[-1], p2b[-1])])
                sel = []
                for probe, _, tgt, idx in pairs:
                    sel.append(score(probe.predict(X[tgt][idx]), y[tgt][idx], rng)["selectivity"])
                rows.append(dict(model=model, layer=layer, seed=s, pair=f"{d1}|{d2}",
                                 kind="within" if d1 == d2 else "across",
                                 cos_same_class=cos, transfer_selectivity=float(np.mean(sel)), n_half=len(a1)))
    return rows


def checkpointed(fn, path: Path, *a) -> pd.DataFrame:
    """Run fn(*a) unless its result is already on disk (resume after an interruption)."""
    if path.exists():
        return pd.read_csv(path)
    df = pd.DataFrame(fn(*a))
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)                       # atomic: a half-written file is never taken as done
    print(f"  done: {path.name}", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--stability-layers", choices=["middle", "all"], default="all")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / "partial"                  # one file per finished model; rerun the command to resume
    part.mkdir(exist_ok=True)

    tr = pd.concat(Parallel(n_jobs=args.n_jobs)(
        delayed(checkpointed)(transfer, part / f"transfer_{m}.csv", m) for m in MODELS), ignore_index=True)
    tr.to_csv(OUT / "transfer.csv", index=False)
    cols = ["macro_f1", "selectivity", "restd_selectivity", "cos_same_class"]
    tsum = tr.groupby(["model", "source", "target"])[cols].mean().reset_index()
    tsum.to_csv(OUT / "transfer_summary.csv", index=False)

    tag = f"s{args.seeds}_{args.stability_layers}"
    st = pd.concat(Parallel(n_jobs=args.n_jobs)(
        delayed(checkpointed)(stability, part / f"stability_{m}_{tag}.csv", m, args.seeds, args.stability_layers)
        for m in MODELS), ignore_index=True)
    st.to_csv(OUT / "stability.csv", index=False)
    ssum = st.groupby(["model", "kind", "pair"])[["cos_same_class", "transfer_selectivity"]].mean().reset_index()
    ssum.to_csv(OUT / "stability_summary.csv", index=False)

    pd.set_option("display.width", 220)
    with open(OUT / "summary.txt", "w", encoding="utf-8") as f:
        for metric in ["selectivity", "restd_selectivity", "cos_same_class"]:
            f.write(f"\n=== {metric}: source (rows) -> target (columns), mean over layers\n")
            for m in MODELS:
                piv = tsum[tsum.model == m].pivot(index="source", columns="target", values=metric).loc[DOMAINS, DOMAINS]
                f.write(f"\n{m}\n{piv.round(3).to_string()}\n")
            piv = tsum.groupby(["source", "target"])[metric].mean().unstack().loc[DOMAINS, DOMAINS]
            f.write(f"\nmean over 7 models\n{piv.round(3).to_string()}\n")
        f.write("\n=== probe stability (half-split probes, same n): within vs across domains\n")
        f.write(ssum.round(3).to_string(index=False) + "\n")
        f.write("\nmean over models\n" + st.groupby("kind")[["cos_same_class", "transfer_selectivity"]].mean().round(3).to_string() + "\n")
    print((OUT / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
