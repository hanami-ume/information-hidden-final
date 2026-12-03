"""Report figures (PNG, Chinese labels) from results/summary/*.csv and raw records.

    python -m analysis.plots [--results results/raw]

Run after analysis.aggregate and analysis.security. Figures go to figures/.
Colours follow the method (analysis.common.METHOD_COLOR) in every figure.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.common import (METHOD_COLOR, METHOD_LABEL, METHOD_ORDER, MODEL_LABEL, figdir, load,  # noqa: E402
                             setup_mpl, sumdir)

plt = setup_mpl()
SECURE = ["discop", "sparsamp", "ads"]


def _read(res, name):
    p = os.path.join(sumdir(res), name + ".csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _models(df):
    order = ["gpt2", "qwen0.5b", "qwen1.5b", "qwen7b"]
    return [m for m in order if m in set(df["model"])] + sorted(set(df["model"]) - set(order))


def _bar_label(ax, bars, fmt="{:.2f}"):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7, color="#444444")


def _grouped(ax, df, metric, methods, models, fmt="{:.2f}", label=True):
    w = 0.8 / len(methods)
    x = np.arange(len(models))
    for i, m in enumerate(methods):
        vals = [df[(df.model == mo) & (df.method == m)][metric].mean() for mo in models]
        bars = ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w * 0.92, color=METHOD_COLOR[m],
                      label=METHOD_LABEL[m], edgecolor="white", linewidth=1)
        if label:
            _bar_label(ax, bars, fmt)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in models])


# ------------------------------------------------------------------- exp1
def fig_capacity(res, out):
    t = _read(res, "exp1_main")
    if t is None:
        return
    for top_p in sorted(t.top_p.unique(), reverse=True):
        d = t[t.top_p == top_p]
        models = _models(d)
        methods = [m for m in ["hc", "discop", "sparsamp", "ads"] if m in set(d.method)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        _grouped(axes[0], d, "bits_per_token", methods, models)
        ent = [d[(d.model == mo)]["entropy_per_token"].mean() for mo in models]
        axes[0].scatter(np.arange(len(models)), ent, marker="_", s=900, color="#191919", zorder=5,
                        label="平均熵 (bit/token)")
        axes[0].set_ylabel("嵌入率 (bit/token)")
        axes[0].set_title("嵌入率与平均熵")
        _grouped(axes[1], d, "utilization", [m for m in methods if m != "hc"], models)
        axes[1].set_ylabel("熵利用率 (嵌入比特 / 熵)")
        axes[1].axhline(1.0, color="#9a9a9a", lw=1, ls="--")
        axes[1].set_title("熵利用率")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.06), fontsize=9)
        fig.suptitle(f"各方法的容量 (top-p = {top_p})", y=1.02)
        fig.savefig(os.path.join(out, f"exp1_capacity_p{top_p}.png"))
        plt.close(fig)


def fig_speed(res, out):
    t = _read(res, "exp1_main")
    if t is None:
        return
    for top_p in sorted(t.top_p.unique(), reverse=True):
        _fig_speed_one(t[t.top_p == top_p], top_p, out)


def _fig_speed_one(d, top_p, out):
    models = _models(d)
    methods = [m for m in ["random", "hc", "discop", "sparsamp", "ads"] if m in set(d.method)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    _grouped(axes[0], d, "ms_per_token_method", methods, models, fmt="{:.3g}")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("采样算法额外开销 (ms/token, 对数)")
    axes[0].set_title("隐写采样本身的耗时 (不含模型前向)")
    ref = [d[d.model == mo]["ms_per_token_model"].mean() for mo in models]
    axes[0].scatter(np.arange(len(models)), ref, marker="_", s=900, color="#191919", zorder=5, label="模型前向 (ms/token)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.06), fontsize=9)
    _grouped(axes[1], d, "embed_bits_per_s", [m for m in methods if m not in ("hc", "random")], models, fmt="{:.0f}")
    axes[1].set_ylabel("端到端嵌入速度 (bit/s)")
    axes[1].set_title("端到端嵌入速度 (含模型前向)")
    fig.suptitle(f"效率对比 (top-p = {top_p})", y=1.02)
    fig.savefig(os.path.join(out, f"exp1_speed_p{top_p}.png"))
    plt.close(fig)


# ------------------------------------------------------------------- exp2
def fig_security(res, out):
    sec = _read(res, "exp2_security")
    hist = _read(res, "exp2_surprisal_hist")
    if sec is None:
        return
    top_p = sec.top_p.max()
    s = sec[(sec.top_p == top_p) & (sec.method != "random")]
    models = _models(s)
    methods = [m for m in ["hc", "discop", "sparsamp", "ads"] if m in set(s.method)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, title in [(axes[0], "feat_acc", "模型感知特征检测器 (白盒)"),
                              (axes[1], "text_acc", "字符 n-gram 检测器 (黑盒)")]:
        _grouped(ax, s, metric, methods, models)
        ax.axhline(0.5, color="#191919", lw=1, ls="--")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("检测准确率 (5 折交叉验证)")
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.suptitle(f"隐写分析检测准确率 (0.5 = 随机猜测, top-p = {top_p})", y=1.02)
    fig.savefig(os.path.join(out, "exp2_detection.png"))
    plt.close(fig)
    if hist is not None:
        h = hist[hist.top_p == top_p]
        models = _models(h)
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), squeeze=False)
        for ax, mo in zip(axes[0], models):
            for m in ["random", "hc"] + SECURE:
                d = h[(h.model == mo) & (h.method == m)]
                if d.empty:
                    continue
                ax.plot(d.bin_lo + 0.25, d.density, color=METHOD_COLOR[m], label=METHOD_LABEL[m],
                        lw=2.6 if m == "random" else 1.6, ls="-" if m != "random" else (0, (4, 2)))
            ax.set_title(MODEL_LABEL.get(mo, mo))
            ax.set_xlabel("单 token 自信息 -log2 p (bit)")
            ax.set_xlim(0, 14)
        axes[0][0].set_ylabel("密度")
        axes[0][0].legend(fontsize=8)
        fig.suptitle("载密文本与载体文本的逐 token 自信息分布", y=1.03)
        fig.savefig(os.path.join(out, "exp2_surprisal_dist.png"))
        plt.close(fig)


# ------------------------------------------------------------------- exp3
def fig_ambiguity(res, out):
    t_all = _read(res, "exp3_ambiguity")
    if t_all is None:
        return
    for top_p in sorted(t_all.top_p.unique(), reverse=True):
        _fig_ambiguity_one(t_all[t_all.top_p == top_p], top_p, out)
    _fig_capacity_cost(t_all, out)


def _fig_ambiguity_one(t, top_p, out):
    models = _models(t)
    methods = [m for m in SECURE if m in set(t.method)]
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 3.6), squeeze=False)
    for ax, mo in zip(axes[0], models):
        d = t[t.model == mo]
        x = np.arange(len(methods))
        amb = [d[d.method == m]["plain_ambiguous_rate"].mean() for m in methods]
        pl = [d[d.method == m]["plain_success_rate"].mean() for m in methods]
        sp = [d[d.method == m]["syncpool_success_rate"].mean() for m in methods]
        b0 = ax.bar(x - 0.27, amb, 0.25, color="#c8c8c8", label="分词歧义率", edgecolor="white")
        b1 = ax.bar(x, pl, 0.25, color=[METHOD_COLOR[m] for m in methods], alpha=0.45,
                    label="直接重分词提取成功率", edgecolor="white", hatch="//")
        b2 = ax.bar(x + 0.27, sp, 0.25, color=[METHOD_COLOR[m] for m in methods],
                    label="SyncPool 提取成功率", edgecolor="white")
        for bb in (b0, b1, b2):
            _bar_label(ax, bb)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABEL[m] for m in methods])
        ax.set_ylim(0, 1.12)
        ax.set_title(MODEL_LABEL.get(mo, mo))
    axes[0][0].set_ylabel("比例")
    axes[0][0].legend(fontsize=8, loc="center left")
    fig.suptitle(f"分词歧义对提取的影响与 SyncPool 的修复效果 (top-p = {top_p})", y=1.03)
    fig.savefig(os.path.join(out, f"exp3_ambiguity_p{top_p}.png"))
    plt.close(fig)


def _fig_capacity_cost(t, out):
    """Capacity kept by SyncPool, one panel per top-p (models as series)."""
    tps = sorted(t.top_p.unique(), reverse=True)
    methods = [m for m in SECURE if m in set(t.method)]
    models = _models(t)
    fig, axes = plt.subplots(1, len(tps), figsize=(5.5 * len(tps), 3.6), squeeze=False, sharey=True)
    w = 0.8 / max(len(models), 1)
    for ax, tp in zip(axes[0], tps):
        for i, mo in enumerate(models):
            d = t[(t.model == mo) & (t.top_p == tp)]
            vals = [d[d.method == m]["capacity_ratio_syncpool_vs_plain"].mean() for m in methods]
            bars = ax.bar(np.arange(len(methods)) + (i - (len(models) - 1) / 2) * w, vals, w * 0.92,
                          color=["#257de0", "#f47230", "#00b894", "#6a4ce2"][i % 4],
                          label=MODEL_LABEL.get(mo, mo), edgecolor="white")
            _bar_label(ax, bars)
        ax.axhline(1, color="#191919", lw=1, ls="--")
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels([METHOD_LABEL[m] for m in methods])
        ax.set_ylim(0, 1.15)
        ax.set_title(f"top-p = {tp}")
    axes[0][0].set_ylabel("嵌入率之比 (SyncPool / 原方法)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.suptitle("SyncPool 的容量代价", y=1.03)
    fig.savefig(os.path.join(out, "exp3_capacity_cost.png"))
    plt.close(fig)


# ------------------------------------------------------------------- exp4
def fig_watermark(res, out):
    det = _read(res, "exp4_watermark_detection")
    rob = _read(res, "exp4_watermark_robustness")
    frag = _read(res, "exp4_stego_fragility")
    if det is None:
        return
    d = det[det.length != "ppl"].copy()
    d["length"] = d["length"].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for mo, g in d.groupby("model"):
        axes[0].plot(g.length, g["tpr_at_fpr1_empirical"], marker="o", ms=6, color="#257de0", label="TPR @ FPR=1%")
        axes[0].plot(g.length, g["auc"], marker="s", ms=6, color="#00b894", label="AUC")
    axes[0].set_xlabel("文本长度 (token)")
    axes[0].set_ylabel("检测性能")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("SynthID 水印检测性能随长度变化")
    axes[0].legend(fontsize=8)
    if rob is not None:
        for mo, g in rob.groupby("model"):
            axes[1].plot(g.rate, g["tpr_at_fpr1_empirical"], marker="o", ms=6, color="#257de0", label="水印: 检出率 (TPR@1%FPR)")
    if frag is not None and len(frag):
        for m, g in frag.groupby("method"):
            axes[1].plot(g.rate, g["success"], marker="^", ms=6, color=METHOD_COLOR.get(m, "#666"),
                         label=f"隐写 {METHOD_LABEL.get(m, m)}: 提取成功率", ls="--")
            axes[1].plot(g.rate, g["correct_prefix_frac"], marker="v", ms=5, color=METHOD_COLOR.get(m, "#666"),
                         label=f"隐写 {METHOD_LABEL.get(m, m)}: 正确前缀比例", ls=":", lw=1.4)
    axes[1].set_xlabel("随机替换的 token 比例")
    axes[1].set_ylabel("比例")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].set_title("同一扰动下: 水印 vs 隐写")
    axes[1].legend(fontsize=7, loc="center right")
    fig.suptitle("同一保分布采样机制的两种用途", y=1.02)
    fig.savefig(os.path.join(out, "exp4_watermark_vs_stego.png"))
    plt.close(fig)


# ------------------------------------------------------------------- exp5
def fig_sweeps(res, out):
    t = _read(res, "exp5_sweeps")
    if t is None:
        return
    import re

    def val(kw, key):
        m = re.search(key + r"=([0-9.]+)", str(kw))
        return float(m.group(1)) if m else np.nan
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    a = t[t.sweep == "ads_length"].copy()
    if len(a):
        a["L"] = a.kw.apply(lambda k: val(k, "length"))
        a = a.sort_values("L")
        ax = axes[0]
        ax.plot(a.L, a.utilization, marker="o", ms=7, color=METHOD_COLOR["ads"], label="熵利用率")
        ax.set_xlabel("ADS 初始长度 L (候选数 2^L)")
        ax.set_ylabel("熵利用率", color="#333")
        ax.set_ylim(0, 1.05)
        for x, y, ms in zip(a.L, a.utilization, a.ms_per_token_method):
            ax.annotate(f"{ms:.1f} ms/tok", (x, y), xytext=(0, -14), textcoords="offset points",
                        ha="center", fontsize=7, color="#555")
        ax.set_title("ADS: 候选列表规模的影响")
    s = t[t.sweep == "sparsamp_block"].copy()
    if len(s):
        s["B"] = s.kw.apply(lambda k: val(k, "block_size"))
        s = s.sort_values("B")
        ax = axes[1]
        ax.plot(s.B, s.utilization, marker="o", ms=7, color=METHOD_COLOR["sparsamp"], label="熵利用率")
        for x, y, tk in zip(s.B, s.utilization, s.tokens_mean):
            ax.annotate(f"{tk:.0f} tok", (x, y), xytext=(0, -14), textcoords="offset points",
                        ha="center", fontsize=7, color="#555")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("SparSamp 分组长度 l_m (bit)")
        ax.set_ylabel("熵利用率")
        ax.set_ylim(0, 1.05)
        ax.set_title("SparSamp: 消息分组长度的影响")
    te = t[t.sweep == "temperature"]
    if len(te):
        ax = axes[2]
        for m, g in te.groupby("method"):
            g = g.sort_values("temperature")
            ax.plot(g.temperature, g.bits_per_token, marker="o", ms=7, color=METHOD_COLOR[m], label=METHOD_LABEL[m])
        g0 = te.groupby("temperature")["entropy_per_token"].mean()
        ax.plot(g0.index, g0.values, color="#191919", ls="--", lw=1.2, label="平均熵")
        ax.set_xlabel("采样温度")
        ax.set_ylabel("嵌入率 (bit/token)")
        ax.legend(fontsize=8)
        ax.set_title("温度 (熵) 对嵌入率的影响")
    fig.suptitle("参数扫描", y=1.02)
    fig.savefig(os.path.join(out, "exp5_sweeps.png"))
    plt.close(fig)

    dv = t[t.sweep == "discop_variant"]
    if len(dv):
        fig, ax = plt.subplots(figsize=(5, 3.4))
        ms = [m for m in ["discop_base", "discop"] if m in set(dv.method)]
        bars = ax.bar([METHOD_LABEL[m] for m in ms], [dv[dv.method == m].utilization.mean() for m in ms],
                      color=[METHOD_COLOR[m] for m in ms], width=0.5, edgecolor="white")
        _bar_label(ax, bars)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("熵利用率")
        ax.set_title("Discop 递归 (Huffman 二叉分解) 的作用")
        fig.savefig(os.path.join(out, "exp5_discop_variant.png"))
        plt.close(fig)


def fig_entropy_vs_bits(res, out):
    """Per-text scatter: total entropy vs embedded bits (exp1, main model)."""
    recs = [r for r in load("exp1", res) if "fatal_error" not in r and r.get("method") in SECURE]
    if not recs:
        return
    df = pd.DataFrame(recs)
    top_p = df.top_p.max()
    df = df[df.top_p == top_p]
    models = _models(df)
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), squeeze=False)
    for ax, mo in zip(axes[0], models):
        d = df[df.model == mo]
        for m in SECURE:
            g = d[d.method == m]
            ax.scatter(g.entropy_sum, g.bits_embedded, s=10, alpha=0.6, color=METHOD_COLOR[m],
                       label=METHOD_LABEL[m], edgecolors="none")
        lim = max(d.entropy_sum.max(), d.bits_embedded.max()) * 1.05
        ax.plot([0, lim], [0, lim], color="#9a9a9a", lw=1, ls="--", label="理论上界 (= 熵)")
        ax.set_xlabel("单条文本累计熵 (bit)")
        ax.set_title(MODEL_LABEL.get(mo, mo))
    axes[0][0].set_ylabel("嵌入比特数")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"每条载密文本的嵌入量与熵 (top-p = {top_p})", y=1.03)
    fig.savefig(os.path.join(out, "exp1_entropy_vs_bits.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/raw")
    a = ap.parse_args()
    out = figdir(a.results)
    for f in [fig_capacity, fig_speed, fig_entropy_vs_bits, fig_security, fig_ambiguity, fig_watermark, fig_sweeps]:
        try:
            f(a.results, out)
            print("[ok]", f.__name__)
        except Exception as e:  # keep going; report at the end
            import traceback
            traceback.print_exc()
            print("[fail]", f.__name__, e)
    print("figures in", out)


if __name__ == "__main__":
    main()
