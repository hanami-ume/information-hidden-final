"""Equivalence of our step-level ports with the official artifacts.

* SparSamp: run the official ``encode_spar``/``decode_spar``
  (third_party/sparsamp_official) and our ``SparSampEncoder/Decoder`` on the
  same model, prompt, message and seed; token ids and bits must match.
* ADS: execute the official notebook's ``ADSStega`` class and drive our
  ``ADSEncoder/Decoder`` with the same per-step distributions and the same
  (global) torch generator; token ids and decoded bits must match.

The official code samples from the raw softmax (no special-token masking), so
both sides here use that same distribution. Run: ``python -m tests.test_equivalence --model <path>``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stego.methods.ads import ADSDecoder, ADSEncoder  # noqa: E402
from stego.methods.sparsamp import SparSampDecoder, SparSampEncoder  # noqa: E402


def load_official_sparsamp():
    d = os.path.join(ROOT, "third_party", "sparsamp_official")
    sys.path.insert(0, d)
    import utils as off_utils  # type: ignore
    import sparsamp as off  # type: ignore
    # limit_past() slices legacy tuple caches; with transformers>=4.4x DynamicCache it
    # is a no-op for short sequences (<1022 tokens), so we bypass it.
    off_utils.limit_past = lambda past: past
    sys.path.pop(0)
    return off, off_utils


def test_sparsamp(model, tok, device, n_tokens=40, block_size=32, top_p=1.0, seed=42, prompt="This movie was"):
    off, off_utils = load_official_sparsamp()
    rng = random.Random(1)
    bits = "".join(rng.choice("01") for _ in range(4096))
    ctx = tok.encode(prompt, return_tensors="pt").to(device)
    ids_off, msg_off, *_ = off.encode_spar(model, ctx, bits, n_tokens, device=device,
                                          block_size=block_size, top_p=top_p, random_seed=seed)
    dec_off = off.decode_spar(model, ids_off, ctx, device=device, block_size=block_size,
                              top_p=top_p, random_seed=seed)
    # ours, driven by the official distribution function
    enc = SparSampEncoder(bits, seed, block_size=block_size)
    past, prev, ids = None, ctx, []
    while True:
        probs, indices, past = off_utils.get_probs_past(model, prev, past, device, top_p)
        pos = enc.step(probs.to(torch.float64))
        ids.append(int(indices[pos]))
        if len(ids) >= n_tokens and enc.can_stop():
            break
        prev = torch.tensor([ids[-1]], device=device).unsqueeze(0)
    dec = SparSampDecoder(seed, block_size=block_size)
    past, prev = None, ctx
    for t in ids:
        probs, indices, past = off_utils.get_probs_past(model, prev, past, device, top_p)
        dec.step(probs.to(torch.float64), int(torch.where(indices == t)[0][0]))
        prev = torch.tensor([t], device=device).unsqueeze(0)
    res = {
        "same_tokens": ids == ids_off,
        "same_bits_encoder": bits[:enc.n_embedded] == "".join(msg_off),
        "same_bits_decoder": dec.bits() == "".join(dec_off),
        "n_tokens": len(ids), "n_bits": enc.n_embedded,
    }
    return res


def load_official_ads():
    nb = json.load(open(os.path.join(ROOT, "third_party", "ads_official", "ADS.ipynb")))
    src = "".join(nb["cells"][3]["source"])  # helper functions + ADSStega class
    ns = {"torch": torch}
    exec(src, ns)
    return ns["ADSStega"]


class _TokCompat:
    """transformers>=5 returns a BatchEncoding from apply_chat_template(return_tensors=...);
    the notebook (written for 4.46) expects a tensor. Nothing else is changed."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, k):
        return getattr(self._tok, k)

    def apply_chat_template(self, *a, **kw):
        out = self._tok.apply_chat_template(*a, **kw)
        return out if torch.is_tensor(out) else out["input_ids"]


def test_ads(model, tok, device, n_tokens=40, length=9, seed=42, prompt="What is Steganography?"):
    ADSStega = load_official_ads()
    tok = _TokCompat(tok)
    rng = random.Random(2)
    bits = "".join(rng.choice("01") for _ in range(4096))
    record, out_ids, total_len, bit_index, _, _ = ADSStega.Encode(
        model, tok, prompt, bits, seed=seed, max_new_tokens=n_tokens, temperature=1.0, length=length)
    _, _, dbit_index, _, dbits = ADSStega.Decode(
        model, tok, prompt, out_ids[0], seed=seed, max_new_tokens=n_tokens, temperature=1.0, length=length)
    msgs = [{"role": "user", "content": prompt}]
    prompt_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(prompt_ids):
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = prompt_ids.to(device)
    off_new = out_ids[0, prompt_ids.shape[1]:].tolist()

    def run(decoder_ids=None):
        torch.manual_seed(seed)
        if decoder_ids is None:
            m = ADSEncoder(bits, seed, length=length, generator=torch.default_generator)
        else:
            m = ADSDecoder(seed, length=length, generator=torch.default_generator)
        past, x, ids = None, prompt_ids, []
        with torch.no_grad():
            for i in range(n_tokens):
                out = model(x, past_key_values=past)
                past = out.past_key_values
                probs = torch.softmax(out.logits[0, -1, :], dim=-1)
                if decoder_ids is None:
                    t = m.step(probs)
                else:
                    t = decoder_ids[i]
                    m.step(probs, t)
                ids.append(int(t))
                x = torch.tensor([[int(t)]], device=device)
        return m, ids

    enc, ids = run()
    dec, _ = run(off_new)
    return {
        "same_tokens": ids == off_new,
        "same_bits_encoder": enc.n_embedded == bit_index,
        "same_bits_decoder": dec.bits() == dbits,
        "decoded_is_prefix": bits.startswith(dec.bits()),
        "n_tokens": len(ids), "n_bits": enc.n_embedded,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsamp_model", default="openai-community/gpt2")
    ap.add_argument("--ads_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_tokens", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "equivalence.json"))
    a = ap.parse_args()
    report = {}
    for name, path, fn, kws in [("sparsamp", a.sparsamp_model, test_sparsamp,
                                 [dict(top_p=1.0, block_size=32), dict(top_p=0.95, block_size=64)]),
                                ("ads", a.ads_model, test_ads, [dict(length=9), dict(length=12)])]:
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path).to(a.device).eval()
        for kw in kws:
            r = fn(model, tok, a.device, n_tokens=a.n_tokens, **kw)
            key = name + "_" + "_".join(f"{k}{v}" for k, v in kw.items())
            report[key] = r
            print(key, r)
        del model
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=2)
    ok = all(v for r in report.values() for k, v in r.items() if k.startswith("same") or k.startswith("decoded"))
    print("ALL EQUIVALENT" if ok else "MISMATCH FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
