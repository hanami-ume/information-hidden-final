"""Language-model wrapper shared by every steganography / watermark method.

All methods in this project only need one primitive: *give me the next-token
distribution, then let me feed back the token I picked*. ``Stepper`` provides
exactly that with an incremental KV cache. The sender and the receiver call the
model in the same order with the same inputs, so they see bit-identical
distributions on the same hardware; this is the synchronisation assumption that
every provably secure steganography (PSS) scheme relies on.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_DTYPES = {"float32": torch.float32, "fp32": torch.float32,
           "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
           "float16": torch.float16, "fp16": torch.float16}


def _bytes_to_unicode():
    """GPT-2 byte<->unicode table (byte-level BPE, also used by Qwen2/Llama-3)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


@dataclass
class SamplingConfig:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0


class LM:
    def __init__(self, path: str, device: str = "auto", dtype: str = "float32",
                 chat: Optional[bool] = None, mask_special: bool = True):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.path = path
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=_DTYPES[dtype]) \
            if _supports_dtype_kw() else AutoModelForCausalLM.from_pretrained(path, torch_dtype=_DTYPES[dtype])
        self.model.to(self.device).eval()
        has_template = getattr(self.tokenizer, "chat_template", None) is not None
        self.chat = has_template if chat is None else (chat and has_template)
        self.vocab_size = self.model.get_output_embeddings().weight.shape[0]
        # Tokens that can never be sampled: special tokens (EOS etc.) and the
        # padding rows of the output matrix beyond len(tokenizer). Masking EOS
        # gives every method the same fixed-length generation task; the cover
        # (random sampling) baseline uses the very same masked distribution.
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        if mask_special:
            for t in self.tokenizer.all_special_ids:
                if t is not None and t < self.vocab_size:
                    mask[t] = True
            for t in getattr(self.tokenizer, "added_tokens_decoder", {}) or {}:
                if t < self.vocab_size:
                    mask[t] = True
            mask[len(self.tokenizer):] = True
        self.banned = mask.to(self.device)
        self._token_bytes: Optional[List[Optional[bytes]]] = None

    # ------------------------------------------------------------------ prompts
    def encode_prompt(self, prompt: str) -> List[int]:
        if self.chat:
            msgs = [{"role": "user", "content": prompt}]
            out = self.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            if isinstance(out, dict) or hasattr(out, "input_ids"):
                out = out["input_ids"]
            if hasattr(out, "tolist"):
                out = out.tolist()
            if out and isinstance(out[0], list):
                out = out[0]
            return list(out)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        bos = self.tokenizer.bos_token_id
        if bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)

    def retokenize(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    # ------------------------------------------------------------- token bytes
    @property
    def token_bytes(self) -> List[Optional[bytes]]:
        """Raw byte string of every token id (None for special/unusable ids)."""
        if self._token_bytes is None:
            dec = {v: k for k, v in _bytes_to_unicode().items()}
            toks = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
            out: List[Optional[bytes]] = []
            banned = self.banned.cpu()
            for i, t in enumerate(toks):
                if t is None or banned[i]:
                    out.append(None)
                    continue
                try:
                    out.append(bytes(dec[c] for c in t))
                except KeyError:  # not a byte-level token (e.g. sentencepiece)
                    out.append(t.encode("utf-8"))
            out += [None] * (self.vocab_size - len(out))
            self._token_bytes = out
        return self._token_bytes

    def stepper(self, prompt_ids: Sequence[int], cfg: SamplingConfig) -> "Stepper":
        return Stepper(self, prompt_ids, cfg)


def _supports_dtype_kw() -> bool:
    import transformers
    major = int(transformers.__version__.split(".")[0])
    return major >= 5


class Stepper:
    """Incremental next-token distribution with a KV cache.

    ``probs()`` returns (p, ids): ``p`` is a float64 CPU tensor sorted in
    descending order (after temperature / top-k / top-p truncation and
    renormalisation) and ``ids`` the matching token ids. ``feed(tok)`` appends
    the chosen token.
    """

    def __init__(self, lm: LM, prompt_ids: Sequence[int], cfg: SamplingConfig):
        self.lm = lm
        self.cfg = cfg
        self.past = None
        self.pending = torch.tensor([list(prompt_ids)], dtype=torch.long, device=lm.device)
        self.model_time = 0.0

    @torch.no_grad()
    def logits(self) -> torch.Tensor:
        t0 = time.perf_counter()
        out = self.lm.model(input_ids=self.pending, past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        logits = out.logits[0, -1, :].float()
        if self.lm.device.type == "cuda":
            torch.cuda.synchronize()
        self.model_time += time.perf_counter() - t0
        return logits

    @torch.no_grad()
    def probs(self):
        logits = self.logits()
        return dist_from_logits(logits, self.lm.banned, self.cfg)

    def feed(self, tok: int):
        self.pending = torch.tensor([[int(tok)]], dtype=torch.long, device=self.lm.device)


def dist_from_logits(logits: torch.Tensor, banned: torch.Tensor, cfg: SamplingConfig):
    logits = logits.double()
    logits = logits.masked_fill(banned, float("-inf"))
    if cfg.temperature != 1.0:
        logits = logits / cfg.temperature
    probs = F.softmax(logits, dim=-1)
    probs, ids = torch.sort(probs, descending=True, stable=True)
    k = int((probs > 0).sum().item())
    if cfg.top_k and cfg.top_k > 0:
        k = min(k, cfg.top_k)
    if 0 < cfg.top_p < 1.0:
        cum = probs[:k].cumsum(0)
        k = min(k, int((cum < cfg.top_p).sum().item()) + 1)
    if k < len(probs):
        probs = probs[:k]
        probs = probs / probs.sum()
    return probs.cpu(), ids[:k].cpu()


def entropy_bits(p: torch.Tensor) -> float:
    p = p[p > 0]
    return float(-(p * torch.log2(p)).sum().item())


def log2(x: float) -> float:
    return math.log2(x) if x > 0 else float("-inf")
