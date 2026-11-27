"""Reference samplers: plain random sampling (cover) and HC (insecure baseline).

* ``random``: ordinary ancestral sampling. Embeds nothing; it is the *cover*
  distribution P_c every secure method must be indistinguishable from.
* ``hc``: Huffman coding over the top-2^k candidates (RNN-Stega, Yang et al.,
  TIFS 2019). The message bits walk down a Huffman tree, so the chosen token is
  determined by the message rather than drawn from P_c. It is high-capacity but
  *not* distribution preserving; we include it as the negative control for the
  security experiments.
"""
from __future__ import annotations

import torch

from .base import Decoder, Encoder, HuffmanTree


class RandomEncoder(Encoder):
    name = "random"

    def __init__(self, bits: str, seed: int, **kw):
        super().__init__(bits, seed)
        self.g = torch.Generator().manual_seed(seed)

    def step(self, p):
        return int(torch.multinomial(p.double(), 1, generator=self.g).item())

    @property
    def n_embedded(self):
        return 0


class RandomDecoder(Decoder):
    def step(self, p, pos):
        pass

    def bits(self):
        return ""


class HCEncoder(Encoder):
    name = "hc"

    def __init__(self, bits: str, seed: int, k: int = 3, **kw):
        super().__init__(bits, seed)
        self.k = k
        self.ptr = 0

    def step(self, p):
        m = min(len(p), 2 ** self.k)
        top = torch.topk(p.double(), m)
        sub = top.values / top.values.sum()
        tree = HuffmanTree(sub)
        node = tree.root
        while not tree.is_leaf(node):
            b = self.bits[self.ptr] if self.ptr < len(self.bits) else "0"
            self.ptr += 1
            node = tree.left[node] if b == "0" else tree.right[node]
        return int(top.indices[node].item())

    @property
    def n_embedded(self):
        return self.ptr


class HCDecoder(Decoder):
    def __init__(self, seed: int, k: int = 3, **kw):
        super().__init__(seed)
        self.k = k
        self._bits = []

    def step(self, p, pos):
        m = min(len(p), 2 ** self.k)
        top = torch.topk(p.double(), m)
        where = (top.indices == pos).nonzero()
        if len(where) == 0:
            raise ValueError("token outside HC candidate set")
        tree = HuffmanTree(top.values / top.values.sum())
        for _, child in tree.path(int(where[0].item())):
            self._bits.append(str(child))

    def bits(self):
        return "".join(self._bits)
