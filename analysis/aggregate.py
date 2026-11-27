"""Aggregate raw JSONL records into CSV/Markdown tables.

    python -m analysis.aggregate [--results results/raw]

Writes results/summary/{exp1_main,exp3_ambiguity,exp4_watermark_detection,
exp4_watermark_robustness,exp4_stego_fragility,exp5_sweeps}.csv and a combined
summary.md.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.common import METHOD_ORDER, load, sumdir  # noqa: E402


def _ok(recs):
    return [r for r in recs if "fatal_error" not in r]


def exp1_table(res):
    recs = load("exp1", res)
    bad = [r for r in recs if "fatal_error" in r]
    rows = []
    df = pd.DataFrame(_ok(recs))
    if df.empty:
        return None, bad
    for (model, top_p, method), g in df.groupby(["model", "top_p", "method"]):
        toks = g["n_tokens"].sum()
        bits = g["bits_embedded"].sum()
        ent = g["entropy_sum"].sum()
        row = {
            "model": model, "top_p": top_p, "method": method, "n": len(g),
            "tokens_mean": g["n_tokens"].mean(),
            "entropy_per_token": ent / toks,
            "bits_per_token": bits / toks,
            "utilization": bits / ent if ent > 0 else np.nan,
            "ppl": float(2 ** (g["surprisal_sum"].sum() / toks)),
            "ms_per_token_total": 1000 * g["time_encode"].sum() / toks,
            "ms_per_token_model": 1000 * g["time_model_encode"].sum() / toks,
            "ms_per_token_method": 1000 * g["time_method_encode"].sum() / toks,
            "embed_bits_per_s": bits / g["time_encode"].sum() if bits else 0.0,
            "embed_bits_per_s_method_only": bits / g["time_method_encode"].sum() if bits else 0.0,
            "retok_mismatch_rate": g["retokenize_mismatch"].mean(),
            "hit_max_tokens": int(g.get("hit_max_tokens", pd.Series([False])).sum()),
        }
        if "success" in g and method != "random":
            row["success_rate"] = g["success"].mean()
            row["decode_bits_per_s"] = bits / g["time_decode"].sum() if bits else 0.0
            row["decode_errors"] = int(g["decode_error"].notna().sum())
        rows.append(row)
    t = pd.DataFrame(rows)
    t["method"] = pd.Categorical(t["method"], METHOD_ORDER)
    t = t.sort_values(["model", "top_p", "method"], ascending=[True, False, True])
    return t, bad


def exp3_table(res):
    recs = _ok(load("exp3", res))
    rows = []
    if not recs:
        return None
    df = pd.DataFrame(recs)
    for (model, top_p, method), g in df.groupby(["model", "top_p", "method"]):
        pl = pd.DataFrame(list(g["plain"]))
        sp = pd.DataFrame(list(g["syncpool"]))
        amb = pl["ambiguous"]
        rows.append({
            "model": model, "top_p": top_p, "method": method, "n": len(g),
            "plain_ambiguous_rate": amb.mean(),
            "plain_success_rate": pl["success"].mean(),
            "plain_success_rate_given_ambiguous": pl.loc[amb, "success"].mean() if amb.any() else np.nan,
            "plain_success_rate_given_unambiguous": pl.loc[~amb, "success"].mean() if (~amb).any() else np.nan,
            "plain_correct_prefix_frac_given_ambiguous":
                (pl.loc[amb, "correct_prefix_bits"] / pl.loc[amb, "bits_embedded"].clip(lower=1)).mean() if amb.any() else np.nan,
            "plain_bits_per_token": pl["bits_embedded"].sum() / pl["n_tokens"].sum(),
            "plain_utilization": pl["bits_embedded"].sum() / pl["entropy_sum"].sum(),
            "syncpool_success_rate": sp["success"].mean(),
            "syncpool_ids_recovered_rate": sp["ids_recovered"].mean(),
            "syncpool_ambiguous_rate": sp["ambiguous"].mean(),
            "syncpool_bits_per_token": sp["bits_embedded"].sum() / sp["n_tokens"].sum(),
            "syncpool_utilization": sp["bits_embedded"].sum() / sp["entropy_sum"].sum(),
            "syncpool_pool_entropy_frac": sp["pool_entropy_sum"].sum() / sp["entropy_sum"].sum(),
            "capacity_ratio_syncpool_vs_plain": (sp["bits_embedded"].sum() / sp["n_tokens"].sum()) /
                max(pl["bits_embedded"].sum() / pl["n_tokens"].sum(), 1e-9),
            "utf8_lossy_rate": 1 - sp["utf8_roundtrip_ok"].mean(),
            "syncpool_errors": int(sp["decode_error"].notna().sum()),
        })
    t = pd.DataFrame(rows)
    return t


def _auc(pos, neg):
    pos = np.asarray(pos); neg = np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().values
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def exp4_tables(res, conf_synthid=None):
    from stego.watermark.synthid import SynthID
    recs = _ok(load("exp4", res))
    wm_recs = [r for r in recs if r.get("job", "").startswith("synthid")]
    fr_recs = [r for r in recs if r.get("job", "").startswith("fragility")]
    det_rows, rob_rows, frag_rows = [], [], []
    if wm_recs:
        job = wm_recs[0]["job"]  # synthid_m30_n5_p1.0
        m = int(job.split("_")[1][1:]); ngram = int(job.split("_")[2][1:])
        key = (conf_synthid or {}).get("key", 20241023)
        wm = SynthID(10, key=key, m=m, ngram_len=ngram)
        lengths = [16, 32, 64, 100, 150, 200]
        for model in sorted({r["model"] for r in wm_recs}):
            rs = [r for r in wm_recs if r["model"] == model]
            for L in lengths:
                zw = [wm.score(r["prompt_tail"], r["wm_ids"][:L])["z"] for r in rs]
                zu = [wm.score(r["prompt_tail"], r["unwm_ids"][:L])["z"] for r in rs]
                thr = np.quantile(zu, 0.99)
                det_rows.append({"model": model, "length": L, "n": len(rs), "auc": _auc(zw, zu),
                                 "tpr_at_fpr1_empirical": float(np.mean(np.array(zw) > thr)),
                                 "tpr_at_z2.33": float(np.mean(np.array(zw) > 2.326)),
                                 "fpr_at_z2.33": float(np.mean(np.array(zu) > 2.326)),
                                 "z_wm_mean": float(np.mean(zw)), "z_unwm_mean": float(np.mean(zu))})
            ppl_w = 2 ** (np.sum([sum(r["wm_surprisal"]) for r in rs]) / np.sum([len(r["wm_surprisal"]) for r in rs]))
            ppl_u = 2 ** (np.sum([sum(r["unwm_surprisal"]) for r in rs]) / np.sum([len(r["unwm_surprisal"]) for r in rs]))
            det_rows.append({"model": model, "length": "ppl", "n": len(rs), "ppl_wm": ppl_w, "ppl_unwm": ppl_u})
            # robustness: random token substitutions on the watermarked text
            import random
            vocab_hi = max(max(r["wm_ids"]) for r in rs) + 1
            for rate in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
                zw, zu = [], []
                for r in rs:
                    rng = random.Random(r["seed"] ^ 0x77)
                    ids = list(r["wm_ids"])
                    for i in rng.sample(range(len(ids)), int(round(rate * len(ids)))):
                        ids[i] = rng.randrange(vocab_hi)
                    zw.append(wm.score(r["prompt_tail"], ids)["z"])
                    zu.append(wm.score(r["prompt_tail"], r["unwm_ids"])["z"])
                thr = np.quantile(zu, 0.99)
                rob_rows.append({"model": model, "rate": rate, "auc": _auc(zw, zu),
                                 "tpr_at_fpr1_empirical": float(np.mean(np.array(zw) > thr)),
                                 "tpr_at_z2.33": float(np.mean(np.array(zw) > 2.326))})
    for r in fr_recs:
        for e in r["edits"]:
            frag_rows.append({"model": r["model"], "method": r["method"], "rate": e["rate"],
                              "success": e["success"],
                              "correct_prefix_frac": e["correct_prefix_bits"] / max(r["bits_embedded"], 1),
                              "bit_agreement": e["bit_agreement"] / max(r["bits_embedded"], 1)})
    frag = pd.DataFrame(frag_rows)
    if not frag.empty:
        frag = frag.groupby(["model", "method", "rate"]).mean(numeric_only=True).reset_index()
    return pd.DataFrame(det_rows), pd.DataFrame(rob_rows), frag


def exp5_table(res):
    recs = _ok(load("exp5", res))
    if not recs:
        return None
    df = pd.DataFrame(recs)
    rows = []
    df["kw"] = df["method_kw"].apply(lambda d: ",".join(f"{k}={v}" for k, v in sorted(d.items())))
    for (model, sweep, method, kw, temp, top_p), g in df.groupby(["model", "sweep", "method", "kw", "temperature", "top_p"]):
        toks = g["n_tokens"].sum(); bits = g["bits_embedded"].sum(); ent = g["entropy_sum"].sum()
        rows.append({"model": model, "sweep": sweep, "method": method, "kw": kw, "temperature": temp,
                     "top_p": top_p, "n": len(g), "tokens_mean": g["n_tokens"].mean(),
                     "entropy_per_token": ent / toks, "bits_per_token": bits / toks,
                     "utilization": bits / ent, "success_rate": g["success"].mean(),
                     "ms_per_token_method": 1000 * g["time_method_encode"].sum() / toks,
                     "ms_per_token_total": 1000 * g["time_encode"].sum() / toks,
                     "hit_max_tokens": int(g["hit_max_tokens"].sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/raw")
    a = ap.parse_args()
    out = sumdir(a.results)
    md = ["# 实验汇总表 (自动生成)\n"]
    t1, bad = exp1_table(a.results)
    tables = {"exp1_main": t1, "exp3_ambiguity": exp3_table(a.results)}
    d, r, f = exp4_tables(a.results)
    tables.update({"exp4_watermark_detection": d, "exp4_watermark_robustness": r, "exp4_stego_fragility": f,
                   "exp5_sweeps": exp5_table(a.results)})
    for name, t in tables.items():
        if t is None or len(t) == 0:
            print(f"[skip] {name}: no data")
            continue
        t.to_csv(os.path.join(out, name + ".csv"), index=False, float_format="%.4f")
        md.append(f"\n## {name}\n\n" + t.to_markdown(index=False, floatfmt=".4f") + "\n")
        print(f"[ok] {name}: {len(t)} rows")
    if bad:
        md.append(f"\n## fatal errors in exp1: {len(bad)}\n")
        for b in bad[:20]:
            md.append(f"- {b.get('model')} {b.get('job')} prompt {b.get('prompt_id')}: {b.get('fatal_error')}\n")
    open(os.path.join(out, "summary.md"), "w").write("".join(md))
    print("wrote", os.path.join(out, "summary.md"))


if __name__ == "__main__":
    main()
