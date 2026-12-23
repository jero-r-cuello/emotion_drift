"""Train Ekman probes on the re-encoding activations (CPU) and summarise.

Probe specification as in src/probes/train_linear_probes_on_annotations.py:
StandardScaler + LogisticRegression(C=0.1, class_weight='balanced'), primary
label, classes with < 5 responses dropped, 80/20 stratified split (seed 42),
selectivity against the mean macro-F1 of 3 shuffled-label controls.

Within a domain, P, G and R use the same responses in the same order and
therefore the same train/test split, so the conditions are compared on
identical test items.

Outputs in <acts>/results/:
  probe_metrics.csv  one row per condition x domain x layer
  summary.csv        selectivity averaged over the kept (plateau) layers
Example:
  python -m src.reencode.train_probes --acts /workspace/reencode/Qwen2.5-14B-Instruct --n-jobs 32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED, N_CONTROL, MIN_CLASS = 42, 3, 5
DOMAINS = ["ai_centric", "human_3rd", "human_conversation"]


def load(cond_dir: Path):
    files = sorted(cond_dir.glob("chunk_*.npz"))
    if not files:
        return None
    parts = [np.load(f) for f in files]
    acts = np.concatenate([p["acts"] for p in parts])
    keys = np.concatenate([p["keys"] for p in parts])
    labels = np.concatenate([p["labels"] for p in parts])
    order = np.argsort(keys)                      # identical order across conditions
    return acts[order], keys[order], labels[order]


def fit_layer(X: np.ndarray, y: np.ndarray) -> dict:
    def score(labels, seed, max_iter):
        tr, te, ytr, yte = train_test_split(X, labels, test_size=0.2, random_state=seed, stratify=labels)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=max_iter))
        clf.fit(tr, ytr)
        return f1_score(yte, clf.predict(te), average="macro", zero_division=0)
    f_real = score(y, SEED, 2000)
    rng = np.random.RandomState(SEED)
    f_ctrl = float(np.mean([score(rng.permutation(y), i, 200) for i in range(N_CONTROL)]))
    return dict(macro_f1=f_real, control_macro_f1=f_ctrl, selectivity=(f_real - f_ctrl) / (1 - f_ctrl))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True, help="<out>/<model> directory written by extract_activations.py")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    root = Path(args.acts)
    meta = json.loads((root / "meta.json").read_text())
    layers = meta["layers_kept"]
    out = root / "results"
    out.mkdir(exist_ok=True)

    rows = []
    for dom in DOMAINS:
        loaded = {c: load(root / c / dom) for c in ["P", "G", "R"]}
        loaded = {c: v for c, v in loaded.items() if v is not None}
        if not loaded:
            print(f"  {dom}: no activations, skipped", flush=True)
            continue
        # keep only responses present in every extracted condition (a run stopped by
        # --max-hours can leave one condition a chunk ahead); same items -> same split
        common = set.intersection(*(set(v[1]) for v in loaded.values()))
        for cond, (acts, keys, labels) in loaded.items():
            keep_rows = np.isin(keys, list(common))
            acts, keys, labels = acts[keep_rows], keys[keep_rows], labels[keep_rows]
            counts = pd.Series(labels).value_counts()
            ok = np.isin(labels, counts[counts >= MIN_CLASS].index)
            X_all, y = acts[ok], labels[ok]
            print(f"  {cond}/{dom}: {len(y)} responses, {len(np.unique(y))} classes, {len(layers)} layers", flush=True)
            res = Parallel(n_jobs=args.n_jobs)(
                delayed(fit_layer)(X_all[:, j, :].astype(np.float32), y) for j in range(len(layers)))
            for k, r in zip(layers, res):
                rows.append(dict(condition=cond, domain=dom, layer=k, n=len(y), **r))
            pd.DataFrame(rows).to_csv(out / "probe_metrics.csv", index=False)

    df = pd.DataFrame(rows)
    summary = df.groupby(["domain", "condition"])["selectivity"].mean().unstack("condition")
    summary = summary[[c for c in ["P", "G", "R"] if c in summary]]
    summary.to_csv(out / "summary.csv")
    print(f"\n{meta['model']} - mean selectivity over layers {layers[0]}-{layers[-1]}")
    print("P = prompt read-out, G = generated read-out, R = response re-read as new input")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
