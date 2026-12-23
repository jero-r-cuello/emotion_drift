"""Paired bootstrap for the cross-probing transfer (complements src.robustness.cross_probing).

Per model, the predictions of every probe on every domain's test split are computed once (5
plateau layers). The test items of each target domain are then resampled with replacement
(B times, each domain independently); in each resample the selectivity of every probe on every
target is recomputed and averaged over the 5 layers. The chance level of each probe/target pair
is kept fixed at its full-sample value (mean macro-F1 of 50 label permutations), so the bootstrap
reflects the sampling of test items.

Statistics, per model (95 % percentile intervals):
  drop[a -> b]  in-domain selectivity on b minus selectivity of the probe trained on a, on b.
                In-domain and transferred probes are scored on the same resampled items (paired).
  asymmetry     mean retained fraction human -> AI-centric minus mean retained fraction between
                the two human domains (retained = transfer selectivity / in-domain selectivity).

Outputs (data/11_cross_probing/): bootstrap_drop.csv, bootstrap_asymmetry.csv, bootstrap_summary.txt
Run from the repository root:  python -m src.robustness.cross_probing_bootstrap
"""
from __future__ import annotations

import argparse
import itertools

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.robustness.cross_probing import DOMAINS, MODELS, OUT, SRC, load

N_PERM = 50


def macro_f1(y, p, classes):
    """Macro-F1 over `classes` (the target domain's labels), y/p integer-coded."""
    k = len(classes) + 1                                    # last code = predicted class absent in target
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)[: len(classes)]
    tp = np.diag(cm[:, : len(classes)])
    support, predicted = cm.sum(1), cm[:, : len(classes)].sum(0)
    denom = support + predicted
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def model_boot(model: str, B: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = np.random.RandomState(seed)
    data = {d: load(model, d) for d in DOMAINS}
    layers = data[DOMAINS[0]][1]
    ys, codes, classes = {}, {}, {}
    for d in DOMAINS:
        y = data[d][0]["ekman_label"].astype(str)
        classes[d] = sorted(set(y))
        ys[d] = np.array([classes[d].index(v) for v in y])
    # integer-coded predictions and fixed chance level, per (layer, source, target)
    pred, chance = {}, {}
    for layer in layers:
        X = {d: data[d][0][f"layer_{layer}"].astype(np.float32) for d in DOMAINS}
        for src in DOMAINS:
            clf = joblib.load(SRC / model / src / "probes" / f"layer_{layer}.joblib")
            for tgt in DOMAINS:
                p = clf.predict(X[tgt])
                code = np.array([classes[tgt].index(v) if v in classes[tgt] else len(classes[tgt]) for v in p])
                pred[layer, src, tgt] = code
                chance[layer, src, tgt] = np.mean([macro_f1(rng.permutation(ys[tgt]), code, classes[tgt])
                                                   for _ in range(N_PERM)])

    def sel(idx, layer, src, tgt):
        f = macro_f1(ys[tgt][idx], pred[layer, src, tgt][idx], classes[tgt])
        c = chance[layer, src, tgt]
        return (f - c) / (1 - c)

    n = {d: len(ys[d]) for d in DOMAINS}
    drops = {(a, b): [] for a, b in itertools.permutations(DOMAINS, 2)}
    asym = []
    for _ in range(B):
        idx = {d: rng.randint(0, n[d], n[d]) for d in DOMAINS}
        S = {(a, b): np.mean([sel(idx[b], L, a, b) for L in layers]) for a in DOMAINS for b in DOMAINS}
        for a, b in drops:
            drops[a, b].append(S[b, b] - S[a, b])
        ret = {(a, b): S[a, b] / S[b, b] for a, b in drops}
        to_ai = np.mean([ret["human_3rd", "ai_centric"], ret["human_conv", "ai_centric"]])
        human = np.mean([ret["human_3rd", "human_conv"], ret["human_conv", "human_3rd"]])
        asym.append(to_ai - human)

    def row(x, **kw):
        x = np.asarray(x)
        lo, hi = np.percentile(x, [2.5, 97.5])
        return dict(model=model, **kw, mean=float(x.mean()), ci_lo=float(lo), ci_hi=float(hi),
                    p_boot=float(2 * min((x <= 0).mean(), (x >= 0).mean())))

    return ([row(v, source=a, target=b) for (a, b), v in drops.items()], [row(asym)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=7)
    args = ap.parse_args()
    res = Parallel(n_jobs=args.n_jobs)(delayed(model_boot)(m, args.B, 100 + i) for i, m in enumerate(MODELS))
    drop = pd.DataFrame([r for d, _ in res for r in d])
    asym = pd.DataFrame([r for _, a in res for r in a])
    drop.to_csv(OUT / "bootstrap_drop.csv", index=False)
    asym.to_csv(OUT / "bootstrap_asymmetry.csv", index=False)
    pd.set_option("display.width", 200)
    with open(OUT / "bootstrap_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Paired bootstrap over test items, B = {args.B}, selectivity averaged over 5 plateau layers\n")
        f.write("\n=== drop = in-domain - transferred selectivity on the target domain\n")
        f.write(drop.round(3).to_string(index=False) + "\n")
        f.write(f"\nintervals excluding 0: {int((drop.ci_lo > 0).sum())} of {len(drop)}\n")
        f.write("\n=== asymmetry = retained(human -> AI-centric) - retained(between human domains)\n")
        f.write(asym.round(3).to_string(index=False) + "\n")
        f.write(f"\nintervals below 0: {int((asym.ci_hi < 0).sum())} of {len(asym)}\n")
    print((OUT / "bootstrap_summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
