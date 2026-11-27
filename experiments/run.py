"""Experiment runner.

    python -m experiments.run --config configs/full.yaml --exp exp1 [--models qwen1.5b] [--shard 0/4]

Experiments (see AGENT.md for the full protocol):
  exp1  capacity / speed / extraction correctness of random, hc, discop, sparsamp, ads
        (its texts and per-token traces are also the input of the security analysis)
  exp3  tokenisation ambiguity: naive text-level extraction vs SyncPool
  exp4  SynthID watermark (detection vs length, robustness) + stego fragility under edits
  exp5  parameter sweeps: SparSamp block size, ADS length, temperature, Discop base vs recursive
(exp2, the security analysis, needs no GPU: ``python -m analysis.security``.)

Output: results/raw/<exp>/<model>/<job>.shard<i>of<n>.jsonl.gz, one JSON record per
prompt; reruns skip prompts already present (resumable).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
import traceback
from typing import Dict, Iterable, List

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stego import pipeline as P  # noqa: E402
from stego.lm import LM, SamplingConfig  # noqa: E402


# ----------------------------------------------------------------- helpers
def load_prompts(path: str, n: int) -> List[dict]:
    out = []
    with open(os.path.join(ROOT, path)) as f:
        for line in f:
            out.append(json.loads(line))
            if len(out) >= n:
                break
    return out


def sample_seed(model: str, pid: int, salt: str = "") -> int:
    h = hashlib.sha256(f"{model}|{pid}|{salt}".encode()).hexdigest()
    return int(h[:8], 16)


def message_bits(seed: int, n: int = 20000) -> str:
    """Uniform pseudo-random bits standing in for an encrypted secret message."""
    rng = random.Random(seed ^ 0xA5A5A5A5)
    return format(rng.getrandbits(n), "0%db" % n)


def job_path(out_dir, exp, model, tag, shard):
    i, n = shard
    d = os.path.join(ROOT, out_dir, exp, model)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{tag}.shard{i}of{n}.jsonl.gz")


def done_ids(path) -> set:
    s = set()
    if os.path.exists(path):
        try:
            with gzip.open(path, "rt") as f:
                for line in f:
                    try:
                        s.add(json.loads(line)["prompt_id"])
                    except Exception:
                        pass
        except (EOFError, OSError):  # truncated last member after a crash
            pass
    return s


def append(path, rec):
    with gzip.open(path, "at") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def r4(xs: Iterable[float]):
    return [round(float(x), 4) for x in xs]


def tagify(method, kw, cfg: SamplingConfig, extra=""):
    parts = [method] + [f"{k}{v}" for k, v in sorted(kw.items())] + \
        [f"p{cfg.top_p}", f"t{cfg.temperature}"]
    if extra:
        parts.append(extra)
    return "_".join(parts)


class Ctx:
    def __init__(self, conf, args):
        self.conf = conf
        self.args = args
        self.shard = tuple(int(x) for x in args.shard.split("/"))
        self._lm = None
        self._lm_name = None

    def lm(self, name) -> LM:
        if self._lm_name != name:
            self._lm = None
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            m = self.conf["models"][name]
            print(f"[load] {name}: {m['path']}", flush=True)
            self._lm = LM(m["path"], device=self.args.device, dtype=m.get("dtype", "float32"),
                          chat=m.get("chat"))
            self._lm_name = name
        return self._lm

    def prompts(self, model, n):
        ps = load_prompts(self.conf["models"][model]["prompts"], n)
        i, k = self.shard
        return [p for j, p in enumerate(ps) if j % k == i]


def _stego_record(lm, mname, model, method, kw, cfg, pr, n_tokens, max_tokens, decode=True):
    seed = sample_seed(model, pr["id"])
    bits = message_bits(seed)
    pids = lm.encode_prompt(pr["prompt"])
    e = P.encode(lm, pids, method, bits, seed, cfg, n_tokens, max_tokens, kw)
    rec = {"model": model, "method": method, "method_kw": kw, "top_p": cfg.top_p,
           "temperature": cfg.temperature, "prompt_id": pr["id"], "seed": seed,
           "prompt_len": len(pids)}
    rec.update({k: v for k, v in e.items() if k not in ("surprisal", "entropy", "rank")})
    rec["surprisal"] = r4(e["surprisal"]); rec["entropy"] = r4(e["entropy"]); rec["rank"] = e["rank"]
    text = lm.decode(e["ids"])
    rec["text"] = text
    rec["retokenize_mismatch"] = lm.retokenize(text) != e["ids"]
    if decode and method != "random":
        d = P.decode_ids(lm, pids, method, e["ids"], seed, cfg, kw)
        nb = e["bits_embedded"]
        rec["decoded_bits_len"] = len(d["bits"])
        rec["success"] = (len(d["bits"]) >= nb) and d["bits"][:nb] == bits[:nb]
        rec["time_decode"] = d["time_decode"]
        rec["time_model_decode"] = d["time_model_decode"]
        rec["decode_error"] = d["error"]
    return rec, bits, pids


def _run_jobs(ctx: Ctx, exp, jobs):
    """jobs: list of (model, tag, n_prompts, fn(pr)->rec)."""
    out_dir = ctx.conf.get("output_dir", "results/raw")
    for model, tag, n_prompts, fn in jobs:
        path = job_path(out_dir, exp, model, tag, ctx.shard)
        prompts = ctx.prompts(model, n_prompts)
        done = done_ids(path)
        todo = [p for p in prompts if p["id"] not in done]
        print(f"[{exp}] {model} {tag}: {len(todo)} to do ({len(done)} done) -> {os.path.relpath(path, ROOT)}", flush=True)
        if not todo or ctx.args.dry:
            continue
        t0 = time.time()
        for k, pr in enumerate(todo):
            try:
                rec = fn(pr)
            except Exception as e:
                rec = {"model": model, "prompt_id": pr["id"], "fatal_error": repr(e),
                       "traceback": traceback.format_exc()[-1500:]}
                print("  ERROR", pr["id"], repr(e), flush=True)
            rec["job"] = tag
            append(path, rec)
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                el = time.time() - t0
                print(f"  {k+1}/{len(todo)}  {el/(k+1):.1f}s/prompt  eta {(len(todo)-k-1)*el/(k+1)/60:.1f} min", flush=True)


# ----------------------------------------------------------------- experiments
def exp1(ctx: Ctx):
    c = ctx.conf["exp1"]
    jobs = []
    for model in ctx.models(c["models"]):
        for top_p in c["top_p"]:
            cfg = SamplingConfig(top_p=top_p, temperature=c.get("temperature", 1.0))
            for method, spec in c["methods"].items():
                spec = dict(spec or {})
                n_prompts = spec.get(f"n_prompts_p{top_p}", spec.get("n_prompts", c["n_prompts"]))
                kw = {k: v for k, v in spec.items() if not k.startswith("n_prompts")}
                tag = tagify(method, kw, cfg)

                def fn(pr, model=model, method=method, kw=kw, cfg=cfg):
                    lm = ctx.lm(model)
                    rec, _, _ = _stego_record(lm, model, model, method, kw, cfg, pr,
                                              c["n_tokens"], c["max_tokens"])
                    return rec
                jobs.append((model, tag, n_prompts, fn))
    _run_jobs(ctx, "exp1", jobs)


def exp3(ctx: Ctx):
    c = ctx.conf["exp3"]
    jobs = []
    for model in ctx.models(c["models"]):
        for top_p in c["top_p"]:
            cfg = SamplingConfig(top_p=top_p)
            for method, kw in c["methods"].items():
                kw = dict(kw or {})
                tag = tagify(method, kw, cfg)

                def fn(pr, model=model, method=method, kw=kw, cfg=cfg):
                    lm = ctx.lm(model)
                    seed = sample_seed(model, pr["id"])
                    bits = message_bits(seed)
                    pids = lm.encode_prompt(pr["prompt"])
                    rec = {"model": model, "method": method, "method_kw": kw, "top_p": cfg.top_p,
                           "prompt_id": pr["id"], "seed": seed}
                    # (a) plain sampler, receiver only gets the text
                    e = P.encode(lm, pids, method, bits, seed, cfg, c["n_tokens"], c["max_tokens"], kw)
                    text = lm.decode(e["ids"])
                    ids2 = lm.retokenize(text)
                    nb = e["bits_embedded"]
                    d = P.decode_ids(lm, pids, method, ids2, seed, cfg, kw)
                    # bits recovered before the first wrong bit
                    good = 0
                    for a, b in zip(d["bits"], bits[:nb]):
                        if a != b:
                            break
                        good += 1
                    first_div = next((i for i, (a, b) in enumerate(zip(e["ids"], ids2)) if a != b),
                                     None if len(ids2) == len(e["ids"]) else min(len(ids2), len(e["ids"])))
                    rec["plain"] = {
                        "n_tokens": e["n_tokens"], "bits_embedded": nb, "entropy_sum": e["entropy_sum"],
                        "ambiguous": ids2 != e["ids"], "n_tokens_retok": len(ids2),
                        "first_divergence": first_div,
                        "success": len(d["bits"]) >= nb and d["bits"][:nb] == bits[:nb],
                        "correct_prefix_bits": good, "decode_error": d["error"],
                        "utf8_roundtrip_ok": text.encode("utf-8") == b"".join(lm.token_bytes[t] for t in e["ids"]),
                        "text": text,
                    }
                    # (b) SyncPool wrapper, receiver only gets the text
                    e2 = P.encode(lm, pids, method, bits, seed, cfg, c["n_tokens"], c["max_tokens"], kw, syncpool=True)
                    text2 = lm.decode(e2["ids"])
                    data = text2.encode("utf-8")
                    d2 = P.decode_text_syncpool(lm, pids, method, data, seed, cfg, kw)
                    nb2 = e2["bits_embedded"]
                    rec["syncpool"] = {
                        "n_tokens": e2["n_tokens"], "bits_embedded": nb2, "entropy_sum": e2["entropy_sum"],
                        "pool_entropy_sum": e2["pool_entropy_sum"],
                        "ambiguous": lm.retokenize(text2) != e2["ids"],
                        "success": len(d2["bits"]) >= nb2 and d2["bits"][:nb2] == bits[:nb2],
                        "ids_recovered": d2["ids"] == e2["ids"], "decode_error": d2["error"],
                        "utf8_roundtrip_ok": data == b"".join(lm.token_bytes[t] for t in e2["ids"]),
                        "surprisal": r4(e2["surprisal"]),
                        "time_encode": e2["time_encode"], "time_decode": d2["time_decode"],
                        "text": text2,
                    }
                    return rec
                n_prompts = c.get(f"n_prompts_p{top_p}", c["n_prompts"])
                jobs.append((model, tag, n_prompts, fn))
    _run_jobs(ctx, "exp3", jobs)


def exp4(ctx: Ctx):
    from stego.watermark.synthid import SynthID
    c = ctx.conf["exp4"]
    jobs = []
    for model in ctx.models(c["models"]):
        cfg = SamplingConfig(top_p=c.get("top_p", 1.0))
        wcfg = c["synthid"]

        def fn_wm(pr, model=model, cfg=cfg):
            lm = ctx.lm(model)
            wm = SynthID(lm.vocab_size, key=wcfg["key"], m=wcfg["m"], ngram_len=wcfg["ngram_len"])
            seed = sample_seed(model, pr["id"], "wm")
            pids = lm.encode_prompt(pr["prompt"])
            g = P.generate_watermarked(lm, pids, wm, seed, cfg, c["n_tokens"])
            u = P.encode(lm, pids, "random", "", seed, cfg, c["n_tokens"], c["n_tokens"])
            rec = {"model": model, "prompt_id": pr["id"], "seed": seed, "prompt_tail": pids[-8:],
                   "wm_ids": g["ids"], "wm_surprisal": r4(g["surprisal"]),
                   "unwm_ids": u["ids"], "unwm_surprisal": r4(u["surprisal"]),
                   "wm_text": lm.decode(g["ids"]), "unwm_text": lm.decode(u["ids"])}
            return rec

        jobs.append((model, f"synthid_m{wcfg['m']}_n{wcfg['ngram_len']}_p{cfg.top_p}", c["n_prompts"], fn_wm))

        # stego fragility: decode after random token substitutions
        for method, kw in c["stego_methods"].items():
            kw = dict(kw or {})

            def fn_st(pr, model=model, method=method, kw=kw, cfg=cfg):
                lm = ctx.lm(model)
                rec, bits, pids = _stego_record(lm, model, model, method, kw, cfg, pr,
                                                c["n_tokens"], c["n_tokens"] * 5, decode=False)
                nb = rec["bits_embedded"]
                rng = random.Random(rec["seed"] ^ 0x77)
                res = []
                for rate in c["edit_rates"]:
                    ids = list(rec["ids"])
                    k = int(round(rate * len(ids)))
                    for i in rng.sample(range(len(ids)), k):
                        ids[i] = rng.randrange(len(lm.tokenizer))
                        while lm.token_bytes[ids[i]] is None:
                            ids[i] = rng.randrange(len(lm.tokenizer))
                    d = P.decode_ids(lm, pids, method, ids, rec["seed"], cfg, kw)
                    good = 0
                    for a, b in zip(d["bits"], bits[:nb]):
                        if a != b:
                            break
                        good += 1
                    agree = sum(a == b for a, b in zip(d["bits"][:nb], bits[:nb]))
                    res.append({"rate": rate, "n_edits": k,
                                "success": len(d["bits"]) >= nb and d["bits"][:nb] == bits[:nb],
                                "correct_prefix_bits": good, "bit_agreement": agree,
                                "decoded_len": len(d["bits"]), "error": d["error"]})
                rec = {k2: rec[k2] for k2 in ("model", "method", "method_kw", "top_p", "prompt_id", "seed",
                                              "n_tokens", "bits_embedded")}
                rec["edits"] = res
                return rec
            jobs.append((model, "fragility_" + tagify(method, kw, cfg), c["n_prompts_fragility"], fn_st))
    _run_jobs(ctx, "exp4", jobs)


def exp5(ctx: Ctx):
    c = ctx.conf["exp5"]
    jobs = []
    for model in ctx.models(c["models"]):
        settings = []
        for sw in c["sweeps"]:
            for val in sw["values"]:
                kw = dict(sw.get("base_kw", {}) or {})
                temp = sw.get("temperature", 1.0)
                if sw["param"] == "temperature":
                    temp = val
                elif sw["param"] != "none":
                    kw[sw["param"]] = val
                for method in sw["methods"]:
                    kwm = dict(kw)
                    kwm.update((sw.get("method_kw", {}) or {}).get(method, {}) or {})
                    cfg = SamplingConfig(top_p=sw.get("top_p", 1.0), temperature=temp)
                    settings.append((sw["name"], method, kwm, cfg))
        seen = set()
        for name, method, kw, cfg in settings:
            tag = tagify(method, kw, cfg, name)
            if tag in seen:
                continue
            seen.add(tag)

            def fn(pr, model=model, method=method, kw=kw, cfg=cfg, name=name):
                lm = ctx.lm(model)
                rec, _, _ = _stego_record(lm, model, model, method, kw, cfg, pr, c["n_tokens"], c["max_tokens"])
                rec["sweep"] = name
                for k in ("surprisal", "rank"):
                    rec.pop(k, None)
                return rec
            jobs.append((model, tag, c["n_prompts"], fn))
    _run_jobs(ctx, "exp5", jobs)


EXPS = {"exp1": exp1, "exp3": exp3, "exp4": exp4, "exp5": exp5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "full.yaml"))
    ap.add_argument("--exp", required=True, choices=list(EXPS) + ["all"])
    ap.add_argument("--models", default=None, help="comma-separated subset of the config's models")
    ap.add_argument("--shard", default="0/1", help="i/n: process prompts with index %% n == i")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dry", action="store_true", help="only list jobs")
    args = ap.parse_args()
    conf = yaml.safe_load(open(args.config))
    ctx = Ctx(conf, args)
    subset = args.models.split(",") if args.models else None
    ctx.models = lambda ms: [m for m in ms if subset is None or m in subset]
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in (EXPS if args.exp == "all" else [args.exp]):
        if name in conf:
            EXPS[name](ctx)


if __name__ == "__main__":
    main()
