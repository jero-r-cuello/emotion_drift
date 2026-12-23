"""Prompt read-out probes under label noise and with class distributions matched across domains
(an additional control, not reported in the paper). Runs on the P activations written by
src.reencode.extract_activations (CPU only).

Same probe as the paper and src.reencode.train_probes: StandardScaler + LogisticRegression
(C = 0.1, balanced), Ekman primary label, classes with < 5 responses dropped, 80/20 stratified
split (seed 42), selectivity against the mean macro-F1 of 3 shuffled-label controls.

Variants, per domain and plateau layer:
  clean          the paper's setting (reference)
  noise_10/20/30 the labels of that fraction of TRAINING items shuffled among themselves (class
                 counts unchanged; column `changed` = share of labels actually changed); the
                 test labels stay as annotated. Same split and controls as clean (a shuffled
                 control is unaffected by label noise).
  matched        the three domains subsampled to identical class counts: for each class with
                 >= --matched-min responses (default 30) in every domain, n_c = the smallest
                 count over domains, drawn at random in each domain. Same n and same class
                 distribution in every domain; own split and own 3 controls; repeated over
                 --matched-seeds subsamples (default 5) and averaged.

Reading: if AI-centric stays below the human domains under noise and after matching, neither
annotation noise nor class support explains the domain difference.

Outputs in <acts>/robustness/: metrics.csv (one row per variant x domain x layer),
summary.csv (selectivity averaged over layers), matched_counts.csv.
Example:
  python -m src.robustness.probe_robustness --acts /workspace/reencode/Qwen2.5-14B-Instruct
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

from src.reencode.train_probes import DOMAINS, MIN_CLASS, N_CONTROL, SEED, load

NOISE = [0.1, 0.2, 0.3]


def fit_f1(X, y_tr_override, y, seed, max_iter, tr_idx=None, te_idx=None):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=max_iter))
    clf.fit(X[tr_idx], y_tr_override)
    return f1_score(y[te_idx], clf.predict(X[te_idx]), average="macro", zero_division=0)


def split(y, seed):
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)


def controls(X, y):
    rng = np.random.RandomState(SEED)
    out = []
    for i in range(N_CONTROL):
        yp = rng.permutation(y)
        tr, te = split(yp, i)
        out.append(fit_f1(X, yp[tr], yp, i, 200, tr, te))
    return float(np.mean(out))


def flip(y_tr, rate, seed):
    """Shuffle the labels of a random `rate` fraction of the training items among themselves.
    Class counts are unchanged (uniform flips would flood the rare classes, which are rarer in
    AI-centric, and penalise that domain artificially). Some items draw their own class back, so
    the share of changed labels is a little below `rate`; it is reported in the output."""
    rng = np.random.RandomState(seed)
    y = y_tr.copy()
    pick = np.where(rng.rand(len(y)) < rate)[0]
    y[pick] = y[rng.permutation(pick)]
    return y


def layer_job(X, y, matched_idx):
    """All variants for one domain x layer. X/y: full domain; matched_idx: one index array per
    matched subsample (same class counts in every domain)."""
    X = X.astype(np.float32)
    tr, te = split(y, SEED)
    f_ctrl = controls(X, y)
    sel = lambda f, c: (f - c) / (1 - c)
    rows = []
    f = fit_f1(X, y[tr], y, SEED, 2000, tr, te)
    rows.append(dict(variant="clean", n=len(y), macro_f1=f, control_macro_f1=f_ctrl, selectivity=sel(f, f_ctrl)))
    for k, r in enumerate(NOISE):
        y_noisy = flip(y[tr], r, SEED + k)
        f = fit_f1(X, y_noisy, y, SEED, 2000, tr, te)
        rows.append(dict(variant=f"noise_{int(r * 100)}", n=len(y), macro_f1=f, control_macro_f1=f_ctrl,
                         selectivity=sel(f, f_ctrl), changed=float((y_noisy != y[tr]).mean())))
    for s, idx in enumerate(matched_idx):
        Xm, ym = X[idx], y[idx]
        trm, tem = split(ym, SEED)
        fm, cm = fit_f1(Xm, ym[trm], ym, SEED, 2000, trm, tem), controls(Xm, ym)
        rows.append(dict(variant="matched", subsample=s, n=len(ym), macro_f1=fm, control_macro_f1=cm,
                         selectivity=sel(fm, cm)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True, help="<out>/<model> directory written by extract_activations.py")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--matched-min", type=int, default=30,
                    help="keep a class in the matched set only if every domain has this many responses")
    ap.add_argument("--matched-seeds", type=int, default=5, help="number of matched subsamples")
    args = ap.parse_args()
    root = Path(args.acts)
    meta = json.loads((root / "meta.json").read_text())
    layers = meta["layers_kept"]
    out = root / "robustness"
    out.mkdir(exist_ok=True)

    data = {}
    for dom in DOMAINS:
        got = load(root / "P" / dom)
        if got is None:
            print(f"  {dom}: no P activations, skipped", flush=True)
            continue
        acts, _, labels = got
        counts = pd.Series(labels).value_counts()
        ok = np.isin(labels, counts[counts >= MIN_CLASS].index)
        data[dom] = (acts[ok], labels[ok])

    # matched subsamples: classes with >= --matched-min responses in every domain; per class,
    # n_c = the smallest count over domains, drawn at random in each domain
    shared = [c for c in sorted(set.intersection(*(set(np.unique(y)) for _, y in data.values())))
              if all((y == c).sum() >= args.matched_min for _, y in data.values())]
    n_c = {str(c): min(int((y == c).sum()) for _, y in data.values()) for c in shared}
    matched = {dom: [] for dom in data}
    for s in range(args.matched_seeds):
        rng = np.random.RandomState(SEED + s)
        for dom, (_, y) in data.items():
            idx = np.concatenate([rng.choice(np.where(y == c)[0], n_c[str(c)], replace=False) for c in shared])
            matched[dom].append(np.sort(idx))
    pd.DataFrame([{"label": c, "n_per_domain": n} for c, n in n_c.items()]).to_csv(out / "matched_counts.csv", index=False)
    print("matched class counts per domain:", n_c, "total", sum(n_c.values()), flush=True)

    rows = []
    for dom, (X, y) in data.items():
        print(f"  {dom}: {len(y)} responses (matched {len(matched[dom][0])} x {args.matched_seeds}), "
              f"{len(layers)} layers", flush=True)
        res = Parallel(n_jobs=args.n_jobs)(
            delayed(layer_job)(X[:, j, :], y, matched[dom]) for j in range(len(layers)))
        for k, rr in zip(layers, res):
            rows += [dict(domain=dom, layer=k, **r) for r in rr]
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    df = pd.DataFrame(rows)
    summary = df.groupby(["variant", "domain"])["selectivity"].mean().unstack("domain")
    order = ["clean"] + [f"noise_{int(r * 100)}" for r in NOISE] + ["matched"]
    summary = summary.reindex([v for v in order if v in summary.index])
    summary.to_csv(out / "summary.csv")
    print(f"\n{meta['model']} - prompt read-out, mean selectivity over layers {layers[0]}-{layers[-1]}")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
