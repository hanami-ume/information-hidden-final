"""Shared loading / styling for the analysis scripts (no GPU needed)."""
from __future__ import annotations

import glob
import gzip
import json
import os
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METHOD_LABEL = {
    "random": "随机采样(载体)",
    "hc": "HC(非安全基线)",
    "discop": "Discop",
    "discop_base": "Discop(无递归)",
    "sparsamp": "SparSamp",
    "ads": "ADS",
}
# Colour follows the entity (method), never its rank. Light-mode reference palette
# (dataviz skill): blue, orange, aqua for the three PSS methods; red for the
# insecure baseline; neutral gray for the cover.
METHOD_COLOR = {
    "random": "#8a8a8a",
    "hc": "#ec4647",
    "discop": "#257de0",
    "discop_base": "#6a4ce2",
    "sparsamp": "#f47230",
    "ads": "#00b894",
}
METHOD_ORDER = ["random", "hc", "discop", "discop_base", "sparsamp", "ads"]
MODEL_LABEL = {"gpt2": "GPT-2", "qwen0.5b": "Qwen2.5-0.5B-Instruct",
               "qwen1.5b": "Qwen2.5-1.5B-Instruct", "qwen7b": "Qwen2.5-7B-Instruct"}


def load(exp: str, results_dir: str = "results/raw", model: str = "*") -> List[Dict]:
    recs = []
    for path in sorted(glob.glob(os.path.join(ROOT, results_dir, exp, model, "*.jsonl.gz"))):
        try:
            with gzip.open(path, "rt") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    r.setdefault("model", os.path.basename(os.path.dirname(path)))
                    recs.append(r)
        except (EOFError, OSError):
            pass
    # de-duplicate (model, job, prompt_id) keeping the last record
    seen = {}
    for r in recs:
        seen[(r.get("model"), r.get("job"), r.get("prompt_id"))] = r
    return list(seen.values())


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    extra = os.environ.get("PSS_CJK_FONT")  # path to a .otf/.ttf/.ttc CJK font file
    if extra and os.path.exists(extra):
        font_manager.fontManager.addfont(extra)
        cands_extra = [font_manager.FontProperties(fname=extra).get_name()]
    else:
        cands_extra = []
    cands = ["Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
             "SimHei", "Microsoft YaHei", "PingFang SC"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    fams = cands_extra + [c for c in cands if c in have] + ["DejaVu Sans"]
    if len(fams) == 1:
        print("[warn] no CJK font found: Chinese labels will render as boxes. "
              "Install fonts-noto-cjk or set PSS_CJK_FONT=/path/to/NotoSansCJK.ttc")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": fams,
        "axes.unicode_minus": False,
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.labelcolor": "#333333", "text.color": "#191919",
        "legend.frameon": False, "font.size": 10,
        "lines.linewidth": 2.0,
    })
    return plt


def figdir(results_dir: str) -> str:
    d = os.path.join(ROOT, "figures" if results_dir == "results/raw" else os.path.join(results_dir, "figures"))
    os.makedirs(d, exist_ok=True)
    return d


def sumdir(results_dir: str) -> str:
    d = os.path.join(ROOT, "results", "summary") if results_dir == "results/raw" else os.path.join(ROOT, results_dir, "summary")
    os.makedirs(d, exist_ok=True)
    return d
