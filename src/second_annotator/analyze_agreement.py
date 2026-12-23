"""Agreement analyses for the second-annotator (Haiku 5.5) run.

A. Calibration (132 expert-annotated AI-centric responses, Ekman + GoEmotions)
   Every judge vs the expert reference: the seven panel judges (recomputed, as
   a check that the point estimates reproduce Table 4 / annotator_vs_human.csv)
   plus Haiku 5.5 under the production and the panel template. Uses exactly the
   label rules of src/nlp/robust_annotators_performance_analysis.py
   (lower-cased label strings, no vocabulary filtering, merge on response_text).

B. Corpus (sampled responses of the 7 models x 3 domains x 3 taxonomies)
   Haiku 5.5 vs GPT-5-mini per (model, domain, taxonomy) and pooled per
   (domain, taxonomy). Labels normalised to each taxonomy's vocabulary for
   both judges.

Metrics: primary-label exact agreement, Cohen's kappa and Krippendorff's alpha
(nominal) on the primary label; Krippendorff's alpha with MASI distance and mean
Jaccard on the label sets. 95% percentile bootstrap CIs over items.

Outputs: data/06_second_annotator/results/
  calibration_agreement.csv, calibration_haiku_vs_gpt5mini.csv,
  corpus_agreement.csv, corpus_agreement_pooled.csv,
  corpus_confusion_primary.csv, corpus_label_distribution.csv, coverage.csv

Run from the repository root:
  python -m src.second_annotator.analyze_agreement            # full files
  python -m src.second_annotator.analyze_agreement --pilot    # pilot_*.jsonl files
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.second_annotator.common import (ANNOT_DIR, RESULTS_DIR, ROOT, SAMPLES_DIR, TAXONOMIES,
                                         extract_json_object)

N_BOOT = 1000
RNG_SEED = 42


# ---------------------------------------------------------------------------
# Metrics (vectorised over items; sets encoded as bitmasks)
# ---------------------------------------------------------------------------
def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.array([bin(int(v)).count("1") for v in x.ravel()]).reshape(x.shape)


def encode(sets_a: list[list[str]], sets_b: list[list[str]]):
    """Encode paired label lists. Returns primary-label ids, set ids, MASI matrix over unique sets."""
    vocab = sorted({l for s in sets_a + sets_b for l in s})
    bit = {l: 1 << i for i, l in enumerate(vocab)}
    if len(vocab) > 62:
        raise ValueError("too many labels for int64 bitmasks")
    masks_a = np.array([sum(bit[l] for l in set(s)) for s in sets_a], dtype=np.int64)
    masks_b = np.array([sum(bit[l] for l in set(s)) for s in sets_b], dtype=np.int64)
    uniq, inv = np.unique(np.concatenate([masks_a, masks_b]), return_inverse=True)
    n = len(sets_a)
    sid_a, sid_b = inv[:n], inv[n:]
    u, v = uniq[:, None], uniq[None, :]
    inter, union = _popcount(u & v), _popcount(u | v)
    subset = ((u & v) == u) | ((u & v) == v)
    m = np.where(u == v, 1.0, np.where(subset, 0.67, np.where(inter > 0, 0.33, 0.0)))
    masi = 1.0 - (inter / np.maximum(union, 1)) * m
    jac = inter / np.maximum(union, 1)
    lab = {l: i for i, l in enumerate(vocab)}
    prim_a = np.array([lab[s[0]] for s in sets_a])
    prim_b = np.array([lab[s[0]] for s in sets_b])
    return prim_a, prim_b, sid_a, sid_b, masi, jac, len(vocab), len(uniq)


def _metrics(idx, prim_a, prim_b, sid_a, sid_b, masi, jac, n_lab, n_uniq) -> dict:
    pa, pb, sa, sb = prim_a[idx], prim_b[idx], sid_a[idx], sid_b[idx]
    n = len(idx)
    agree = float(np.mean(pa == pb))
    ca, cb = np.bincount(pa, minlength=n_lab) / n, np.bincount(pb, minlength=n_lab) / n
    pe = float(ca @ cb)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else np.nan
    # Krippendorff nominal, two coders, no missing values
    nc = np.bincount(np.concatenate([pa, pb]), minlength=n_lab).astype(float)
    big_n = 2 * n
    denom = big_n ** 2 - float(nc @ nc)
    a_nom = 1 - (big_n - 1) * 2 * float(np.sum(pa != pb)) / denom if denom > 0 else np.nan
    # Krippendorff MASI: D_exp over all pairs of distinct annotations (exact)
    d_obs = float(np.mean(masi[sa, sb]))
    c = np.bincount(np.concatenate([sa, sb]), minlength=n_uniq).astype(float)
    d_exp = float(c @ masi @ c) / (big_n * (big_n - 1))
    a_masi = 1 - d_obs / d_exp if d_exp > 0 else np.nan
    return dict(primary_agreement=agree, kappa_primary=kappa, alpha_nominal=a_nom, alpha_masi=a_masi,
                jaccard=float(np.mean(jac[sa, sb])))


def agreement(sets_a: list[list[str]], sets_b: list[list[str]], n_boot: int = N_BOOT) -> dict:
    keep = [i for i, (a, b) in enumerate(zip(sets_a, sets_b)) if a and b]
    sets_a, sets_b = [sets_a[i] for i in keep], [sets_b[i] for i in keep]
    n = len(sets_a)
    if n < 5:
        keys = ["primary_agreement", "kappa_primary", "alpha_nominal", "alpha_masi", "jaccard"]
        return {"n": n, **{k: np.nan for k in keys}, **{f"{k}_{s}": np.nan for k in keys for s in ("lo", "hi")}}
    enc = encode(sets_a, sets_b)
    out = {"n": n, **_metrics(np.arange(n), *enc)}
    rng = np.random.default_rng(RNG_SEED)
    boots = [_metrics(rng.integers(0, n, n), *enc) for _ in range(n_boot)]
    for k in ["primary_agreement", "kappa_primary", "alpha_nominal", "alpha_masi", "jaccard"]:
        vals = np.array([b[k] for b in boots], dtype=float)
        out[f"{k}_lo"], out[f"{k}_hi"] = np.nanpercentile(vals, [2.5, 97.5])
    # direction-specific: is A's primary label inside B's set, and vice versa
    out["a_primary_in_b_set"] = float(np.mean([a[0] in b for a, b in zip(sets_a, sets_b)]))
    out["b_primary_in_a_set"] = float(np.mean([b[0] in a for a, b in zip(sets_a, sets_b)]))
    out["mean_labels_a"] = float(np.mean([len(a) for a in sets_a]))
    out["mean_labels_b"] = float(np.mean([len(b) for b in sets_b]))
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_annotations(name: str) -> pd.DataFrame:
    path = ANNOT_DIR / name
    if not path.exists():
        raise SystemExit(f"{path} not found")
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(recs)
    return df.drop_duplicates("task_id", keep="last")


def table4_parse(value) -> list[str]:
    """Label parsing of robust_annotators_performance_analysis.parse_labels_robust."""
    if isinstance(value, list):
        return [str(v).strip().strip("'\"").lower() for v in value if str(v).strip()]
    if not isinstance(value, str) or value.strip() == "":
        return []
    cleaned = value.strip().strip("[]\"'")
    if not cleaned:
        return []
    return [l.strip().strip("'\"").lower() for l in cleaned.split(",") if l.strip()]


def haiku_raw_labels(content: str) -> list[str]:
    obj = extract_json_object(content) or {}
    return table4_parse(obj.get("emotions") if isinstance(obj.get("emotions"), list) else [])


# ---------------------------------------------------------------------------
# A. Calibration
# ---------------------------------------------------------------------------
def calibration(cal_file: str) -> None:
    manual = pd.read_csv(ROOT / "data" / "04_annotated" / "anotacion_manual_generated_responses - Sheet1.csv")
    panel = pd.read_csv(ROOT / "data" / "04_annotated" / "models_annotations_final.csv").rename(columns={"model": "annotator"})
    panel = panel[panel.annotator != "monologg/bert-base-cased"]
    hum_col = {"ekman_basic_emotions": "ekman_manual_label", "go_emotions": "go_emotions_manual_label"}
    pan_col = {"ekman_basic_emotions": "ekman_labels", "go_emotions": "go_emotions_labels"}
    rows = []

    merged = pd.merge(manual, panel, on="response_text")  # same merge as the Table 4 script
    for judge, g in merged.groupby("annotator"):
        for tax in hum_col:
            r = agreement([table4_parse(v) for v in g[pan_col[tax]]], [table4_parse(v) for v in g[hum_col[tax]]])
            rows.append(dict(judge=judge, template="panel (original run)", taxonomy=tax, **r))

    hk = load_annotations(cal_file)
    hk = hk[hk.status == "ok"].copy()
    hk["raw"] = hk.content.map(haiku_raw_labels)
    for template, g in hk.groupby("template"):
        for tax in hum_col:
            gg = g[g.taxonomy == tax].merge(manual, left_on="item_id", right_on="id")
            r = agreement(gg.raw.tolist(), [table4_parse(v) for v in gg[hum_col[tax]]])
            rows.append(dict(judge="anthropic/claude-haiku-5.5", template=template, taxonomy=tax, **r))

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "calibration_agreement.csv", index=False)

    # check against the stored Table 4 values
    ref = pd.read_csv(ROOT / "figures" / "inter_rater_agreement" / "annotator_vs_human.csv")
    ref["taxonomy"] = ref.taxonomy.map({"ekman": "ekman_basic_emotions", "go_emotions": "go_emotions"})
    chk = res[res.template == "panel (original run)"].merge(ref, left_on=["judge", "taxonomy"],
                                                            right_on=["rater_b", "taxonomy"], suffixes=("", "_ref"))
    chk["d_masi"] = (chk.alpha_masi - chk.alpha_masi_ref).abs()
    chk["d_nom"] = (chk.alpha_nominal - chk.alpha_nominal_ref).abs()
    print("\n[A] reproduction of Table 4 point estimates (max abs diff): "
          f"alpha_masi {chk.d_masi.max():.4f}, alpha_nominal {chk.d_nom.max():.4f} over {len(chk)} judge x taxonomy cells")

    cols = ["judge", "template", "taxonomy", "n", "kappa_primary", "kappa_primary_lo", "kappa_primary_hi",
            "primary_agreement", "alpha_masi", "alpha_masi_lo", "alpha_masi_hi"]
    print("\n[A] Judge vs experts (132 AI-centric responses)")
    print(res[cols].sort_values(["taxonomy", "kappa_primary"], ascending=[True, False]).round(3).to_string(index=False))

    # Haiku vs GPT-5-mini on the same 132 items (GPT-5-mini panel-template labels)
    gpt = merged[merged.annotator == "openai/gpt-5-mini"].drop_duplicates("id")
    rows = []
    for template, g in hk.groupby("template"):
        for tax in hum_col:
            gg = g[g.taxonomy == tax].merge(gpt, left_on="item_id", right_on="id")
            r = agreement(gg.raw.tolist(), [table4_parse(v) for v in gg[pan_col[tax]]])
            rows.append(dict(judge_a=f"haiku-5.5 ({template})", judge_b="gpt-5-mini (panel run)", taxonomy=tax, **r))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "calibration_haiku_vs_gpt5mini.csv", index=False)


# ---------------------------------------------------------------------------
# B. Corpus
# ---------------------------------------------------------------------------
def corpus(corpus_file: str) -> None:
    sample = pd.read_csv(SAMPLES_DIR / "corpus_sample.csv", keep_default_na=False)
    long = sample.melt(id_vars=["source_model", "domain", "prompt_key"],
                       value_vars=[f"gpt_{t}" for t in TAXONOMIES], var_name="taxonomy", value_name="gpt")
    long["taxonomy"] = long.taxonomy.str.replace("gpt_", "", regex=False)
    long = long[long.gpt != "[]"]
    long["gpt"] = long.gpt.map(json.loads)

    hk = load_annotations(corpus_file)
    cov = (hk.groupby(["source_model", "domain", "taxonomy"]).status.value_counts().unstack(fill_value=0)
           .join(long.groupby(["source_model", "domain", "taxonomy"]).size().rename("expected")))
    cov.to_csv(RESULTS_DIR / "coverage.csv")
    hk = hk[hk.status == "ok"][["source_model", "domain", "prompt_key", "taxonomy", "labels"]]
    df = long.merge(hk, on=["source_model", "domain", "prompt_key", "taxonomy"])
    print(f"\n[B] paired annotations: {len(df)} of {len(long)} expected")

    rows, conf, dist = [], [], []
    for (m, d, t), g in df.groupby(["source_model", "domain", "taxonomy"]):
        r = agreement(g.labels.tolist(), g.gpt.tolist())
        rows.append(dict(source_model=m, domain=d, taxonomy=t, **r))
        c = pd.crosstab(g.gpt.str[0].rename("gpt5mini"), g.labels.str[0].rename("haiku")).stack().rename("count").reset_index()
        conf.append(c.assign(source_model=m, domain=d, taxonomy=t))
        for judge, col in [("gpt-5-mini", "gpt"), ("haiku-5.5", "labels")]:
            vc = g[col].str[0].value_counts(normalize=True).rename("share").reset_index().rename(columns={col: "label"})
            dist.append(vc.assign(judge=judge, source_model=m, domain=d, taxonomy=t))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "corpus_agreement.csv", index=False)
    pd.concat(conf).to_csv(RESULTS_DIR / "corpus_confusion_primary.csv", index=False)
    pd.concat(dist).to_csv(RESULTS_DIR / "corpus_label_distribution.csv", index=False)

    pooled = []
    for scope, sub in [("all 7 models", df), ("Llama-2 + Qwen2.5", df[df.source_model.isin(["Llama-2-7b-chat-hf", "Qwen2.5-14B-Instruct"])])]:
        for (d, t), g in sub.groupby(["domain", "taxonomy"]):
            pooled.append(dict(scope=scope, domain=d, taxonomy=t, **agreement(g.labels.tolist(), g.gpt.tolist())))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(RESULTS_DIR / "corpus_agreement_pooled.csv", index=False)

    for t in TAXONOMIES:
        sub = res[res.taxonomy == t]
        if sub.empty:
            continue
        print(f"\n[B] Cohen's kappa (primary label), Haiku 5.5 vs GPT-5-mini, {t}")
        print(sub.pivot(index="source_model", columns="domain", values="kappa_primary").round(3).to_string())
    cols = ["scope", "domain", "taxonomy", "n", "kappa_primary", "kappa_primary_lo", "kappa_primary_hi",
            "alpha_masi", "alpha_masi_lo", "alpha_masi_hi"]
    print("\n[B] Pooled per domain")
    print(pooled[[c for c in cols if c in pooled]].round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="analyse pilot_*.jsonl instead of the full files")
    ap.add_argument("--only", choices=["calibration", "corpus"])
    args = ap.parse_args()
    global RESULTS_DIR
    if args.pilot:
        RESULTS_DIR = RESULTS_DIR / "pilot"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "pilot_" if args.pilot else ""
    if args.only in (None, "calibration") and (ANNOT_DIR / f"{prefix}calibration.jsonl").exists():
        calibration(f"{prefix}calibration.jsonl")
    if args.only in (None, "corpus") and (ANNOT_DIR / f"{prefix}corpus.jsonl").exists():
        corpus(f"{prefix}corpus.jsonl")


if __name__ == "__main__":
    main()
