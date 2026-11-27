"""exp2: empirical security check of the stego texts produced in exp1 (CPU only).

    python -m analysis.security [--results results/raw]

Provable security means P_s == P_c, i.e. no detector can beat chance. We test this
with three increasingly strong steganalysers, each comparing stego texts of one
method against cover texts (ordinary random sampling) from the *same prompts*:

1. Per-token statistics. Under faithful sampling the surprisal s_t = -log2 p(x_t)
   satisfies E[s_t - H_t] = 0 (H_t = entropy of the step distribution). We
   report the mean of (s - H) and a two-sample KS test of per-token surprisal
   (stego vs cover).
2. Model-aware feature detector (white-box, strongest): per-text features computed
   with the generating model itself (surprisal mean/std/quantiles, mean of s-H,
   top-1 rate, mean log-rank, mean entropy) + logistic regression, 5-fold
   GroupKFold by prompt.
3. Text-only detector (black-box): character 1-4-gram TF-IDF + logistic
   regression, same CV.

A detection accuracy near 0.5 is consistent with P_s == P_c; the insecure HC
baseline is the positive control.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.common import load, sumdir  # noqa: E402


def text_features(r):
    s = np.asarray(r["surprisal"]); e = np.asarray(r["entropy"]); rk = np.asarray(r["rank"])
    return [s.mean(), s.std(), np.quantile(s, 0.1), np.quantile(s, 0.5), np.quantile(s, 0.9),
            (s - e).mean(), (rk == 0).mean(), np.log2(rk + 1).mean(), e.mean()]


def cv_detect(Xa, Xb, groups_a, groups_b, kind="feat", folds=5, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = np.array([0] * len(Xa) + [1] * len(Xb))
    groups = np.array(list(groups_a) + list(groups_b))
    if kind == "feat":
        X = np.vstack([np.asarray(Xa), np.asarray(Xb)])
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    else:
        X = np.array(list(Xa) + list(Xb), dtype=object)
        mk = lambda: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2,
                                                   sublinear_tf=True, max_features=50000),
                                   LogisticRegression(max_iter=2000, C=1.0))
    k = min(folds, len(set(groups)))
    if k < 2:
        return np.nan, np.nan
    accs, scores, ys = [], np.zeros(len(y)), y
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        clf = mk().fit(X[tr], y[tr])
        accs.append((clf.predict(X[te]) == y[te]).mean())
        scores[te] = clf.predict_proba(X[te])[:, 1]
    try:
        auc = roc_auc_score(ys, scores)
    except ValueError:
        auc = np.nan
    return float(np.mean(accs)), float(auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/raw")
    a = ap.parse_args()
    recs = [r for r in load("exp1", a.results) if "fatal_error" not in r and "surprisal" in r]
    df = pd.DataFrame(recs)
    rows, tok_rows = [], []
    for (model, top_p), g in df.groupby(["model", "top_p"]):
        cover = g[g.method == "random"]
        if cover.empty:
            continue
        cov_s = np.concatenate(cover["surprisal"].values)
        for method, gm in g.groupby("method"):
            s = np.concatenate(gm["surprisal"].values)
            e = np.concatenate(gm["entropy"].values)
            ks = stats.ks_2samp(s, cov_s) if method != "random" else None
            row = {"model": model, "top_p": top_p, "method": method, "n_texts": len(gm),
                   "n_tokens": len(s), "mean_surprisal": s.mean(), "mean_entropy": e.mean(),
                   "mean_s_minus_H": (s - e).mean(),
                   "s_minus_H_tstat": stats.ttest_1samp(s - e, 0).statistic,
                   "ks_stat_vs_cover": ks.statistic if ks else np.nan,
                   "ks_p_vs_cover": ks.pvalue if ks else np.nan}
            if method != "random":
                common = sorted(set(gm.prompt_id) & set(cover.prompt_id))
                ca = cover.set_index("prompt_id").loc[common]
                cb = gm.set_index("prompt_id").loc[common]
                fa = [text_features(r) for _, r in ca.iterrows()]
                fb = [text_features(r) for _, r in cb.iterrows()]
                row["n_pairs"] = len(common)
                row["feat_acc"], row["feat_auc"] = cv_detect(fa, fb, common, common, "feat")
                row["text_acc"], row["text_auc"] = cv_detect(list(ca["text"]), list(cb["text"]), common, common, "text")
            rows.append(row)
            # binned per-token data for plotting
            hist, edges = np.histogram(s, bins=np.linspace(0, 20, 41), density=True)
            for h, lo in zip(hist, edges[:-1]):
                tok_rows.append({"model": model, "top_p": top_p, "method": method, "bin_lo": lo, "density": h})
    out = sumdir(a.results)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "exp2_security.csv"), index=False, float_format="%.4f")
    pd.DataFrame(tok_rows).to_csv(os.path.join(out, "exp2_surprisal_hist.csv"), index=False, float_format="%.5f")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    with open(os.path.join(out, "summary.md"), "a") as f:
        f.write("\n## exp2_security\n\n" + t.to_markdown(index=False, floatfmt=".4f") + "\n")


if __name__ == "__main__":
    main()
