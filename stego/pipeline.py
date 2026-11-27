"""Generation loops: token-level encode/decode, text-level (SyncPool) decode,
watermark generation. Every function returns plain dicts that are written to
JSONL by the experiment scripts."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence

import torch

from . import methods as M
from .lm import LM, SamplingConfig, entropy_bits
from .syncpool import SyncPoolReceiver, SyncPoolSender, build_pools


def _surprisal(p: torch.Tensor, pos: int) -> float:
    return -math.log2(max(float(p[pos]), 1e-300))


def encode(lm: LM, prompt_ids: Sequence[int], method: str, bits: str, seed: int,
           cfg: SamplingConfig, n_tokens: int, max_tokens: int, method_kw: Optional[dict] = None,
           syncpool: bool = False, keep_trace: bool = True) -> Dict:
    method_kw = method_kw or {}
    enc, _ = M.make(method, bits, seed, **method_kw)
    sender = SyncPoolSender(enc, lm.token_bytes, seed) if syncpool else None
    st = lm.stepper(prompt_ids, cfg)
    ids: List[int] = []
    surpr, ents, ranks, pool_ents = [], [], [], []
    t_method = 0.0
    t0 = time.perf_counter()
    while True:
        p, cand = st.probs()
        tm = time.perf_counter()
        if sender is not None:
            pool_p, _ = build_pools(cand, p, lm.token_bytes)
            pool_ents.append(entropy_bits(pool_p))
            pos = sender.step(p, cand)
        else:
            pos = enc.step(p)
        t_method += time.perf_counter() - tm
        tok = int(cand[pos])
        ids.append(tok)
        if keep_trace:
            surpr.append(_surprisal(p, pos))
            ents.append(entropy_bits(p))
            ranks.append(pos)
        st.feed(tok)
        if len(ids) >= n_tokens and enc.can_stop():
            break
        if len(ids) >= max_tokens:
            break
    t_total = time.perf_counter() - t0
    rec = {
        "n_tokens": len(ids),
        "bits_embedded": enc.n_embedded,
        "ids": ids,
        "time_encode": t_total,
        "time_model_encode": st.model_time,
        "time_method_encode": t_method,
        "hit_max_tokens": len(ids) >= max_tokens and not enc.can_stop(),
    }
    if keep_trace:
        rec.update({"surprisal": surpr, "entropy": ents, "rank": ranks,
                    "entropy_sum": sum(ents), "surprisal_sum": sum(surpr)})
        if syncpool:
            rec["pool_entropy"] = pool_ents
            rec["pool_entropy_sum"] = sum(pool_ents)
    return rec


def decode_ids(lm: LM, prompt_ids: Sequence[int], method: str, ids: Sequence[int], seed: int,
               cfg: SamplingConfig, method_kw: Optional[dict] = None) -> Dict:
    """Token-level extraction: the receiver is handed the exact id sequence."""
    dec = M.make_decoder(method, seed, **(method_kw or {}))
    st = lm.stepper(prompt_ids, cfg)
    t0 = time.perf_counter()
    err = None
    for tok in ids:
        p, cand = st.probs()
        where = (cand == tok).nonzero()
        if len(where) == 0:
            err = "token_outside_candidates"
            break
        try:
            dec.step(p, int(where[0].item()))
        except Exception as e:  # decoder desynchronised
            err = type(e).__name__
            break
        st.feed(tok)
    return {"bits": dec.bits(), "time_decode": time.perf_counter() - t0,
            "time_model_decode": st.model_time, "error": err}


def decode_text_syncpool(lm: LM, prompt_ids: Sequence[int], method: str, data: bytes, seed: int,
                         cfg: SamplingConfig, method_kw: Optional[dict] = None,
                         max_steps: int = 100000) -> Dict:
    """Text-level extraction with SyncPool. ``data`` = bytes of the received text."""
    dec = M.make_decoder(method, seed, **(method_kw or {}))
    rcv = SyncPoolReceiver(dec, lm.token_bytes, seed)
    st = lm.stepper(prompt_ids, cfg)
    pos_b = 0
    ids = []
    err = None
    t0 = time.perf_counter()
    while pos_b < len(data) and len(ids) < max_steps:
        p, cand = st.probs()
        try:
            j = rcv.step(p, cand, data[pos_b:])
        except Exception as e:
            err = type(e).__name__ + ":" + str(e)[:80]
            break
        tok = int(cand[j])
        b = lm.token_bytes[tok]
        if not data[pos_b:].startswith(b):
            err = "inner_pick_mismatch"
            break
        pos_b += len(b)
        ids.append(tok)
        st.feed(tok)
    return {"bits": dec.bits(), "ids": ids, "time_decode": time.perf_counter() - t0, "error": err}


def decode_text_naive(lm: LM, prompt_ids, method, text: str, seed, cfg, method_kw=None) -> Dict:
    """Text-level extraction without disambiguation: re-tokenise and decode."""
    ids2 = lm.retokenize(text)
    out = decode_ids(lm, prompt_ids, method, ids2, seed, cfg, method_kw)
    out["ids"] = ids2
    return out


def generate_watermarked(lm: LM, prompt_ids: Sequence[int], wm, seed: int, cfg: SamplingConfig,
                         n_tokens: int) -> Dict:
    from .watermark.synthid import WatermarkSampler
    smp = WatermarkSampler(wm, seed)
    st = lm.stepper(prompt_ids, cfg)
    ctx = list(prompt_ids)
    ids, surpr = [], []
    for _ in range(n_tokens):
        p, cand = st.probs()
        pos = smp.step(ctx, p, cand)
        tok = int(cand[pos])
        ids.append(tok)
        surpr.append(_surprisal(p, pos))
        ctx.append(tok)
        st.feed(tok)
    return {"ids": ids, "surprisal": surpr, "n_tokens": len(ids)}


def score_ids(lm: LM, prompt_ids, ids, cfg: SamplingConfig) -> Dict:
    """Surprisal of an arbitrary id sequence under the (truncated) model distribution
    (tokens outside the nucleus get the full-softmax probability)."""
    st = lm.stepper(prompt_ids, SamplingConfig(temperature=cfg.temperature, top_p=1.0))
    s = []
    for tok in ids:
        p, cand = st.probs()
        where = (cand == tok).nonzero()
        pr = float(p[int(where[0])]) if len(where) else 1e-12
        s.append(-math.log2(max(pr, 1e-300)))
        st.feed(tok)
    return {"surprisal": s}
