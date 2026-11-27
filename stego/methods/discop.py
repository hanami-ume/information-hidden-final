"""Discop (Ding et al., IEEE S&P 2023): "distribution copies".

Our own re-implementation from the paper (the official repo is used only as the
conceptual reference; it is the baseline that the sample report already
reproduced).

Base variant: draw a shared pseudo-random r in [0,1). The 2^n *copies* of the
distribution are the rotations r + k/2^n (mod 1), k = 0..2^n-1, each mapped to a
token through the CDF. Choose the largest n for which all copies hit different
tokens; the next n message bits pick the copy. Because every rotation of a
uniform r is itself uniform, the chosen token is distributed exactly as P_c
(given uniformly random, i.e. encrypted, message bits).

Recursive variant (the paper's main method): decompose the token choice into
binary decisions along a Huffman tree; at every internal node with child
probabilities (q, 1-q) use two copies r and r+1/2. If they land in different
children one bit is embedded, which happens with probability 2*min(q, 1-q).
"""
from __future__ import annotations

import random

import torch

from .base import Decoder, Encoder, HuffmanTree


def _pick(cum, x: float) -> int:
    i = int(torch.searchsorted(cum, torch.tensor([x], dtype=cum.dtype), right=True).item())
    return min(i, len(cum) - 1)


def _base_copies(p: torch.Tensor, r: float, max_bits: int):
    """Return (n, tokens_of_copies) for the largest disjoint set of 2^n copies."""
    cum = p.double().cumsum(0)
    best_n, best = 0, [_pick(cum, r)]
    n = 1
    while n <= max_bits and 2 ** n <= len(p):
        toks = [_pick(cum, (r + k / 2 ** n) % 1.0) for k in range(2 ** n)]
        if len(set(toks)) < len(toks):
            break
        best_n, best = n, toks
        n += 1
    return best_n, best


class DiscopEncoder(Encoder):
    name = "discop"

    def __init__(self, bits: str, seed: int, recursive: bool = True, max_bits: int = 16, **kw):
        super().__init__(bits, seed)
        self.rng = random.Random(seed)
        self.recursive = recursive
        self.max_bits = max_bits
        self.ptr = 0

    def _next_bits(self, n):
        s = self.bits[self.ptr:self.ptr + n].ljust(n, "0")
        self.ptr += n
        return s

    def step(self, p):
        if not self.recursive:
            r = self.rng.random()
            n, toks = _base_copies(p, r, self.max_bits)
            if n == 0:
                return toks[0]
            return toks[int(self._next_bits(n), 2)]
        tree = HuffmanTree(p)
        node = tree.root
        while not tree.is_leaf(node):
            l, rgt = tree.left[node], tree.right[node]
            q = tree.w[l] / tree.w[node]
            r = self.rng.random()
            c0 = 0 if r < q else 1
            c1 = 0 if (r + 0.5) % 1.0 < q else 1
            if c0 != c1:
                b = self._next_bits(1)
                child = c0 if b == "0" else c1
            else:
                child = c0
            node = l if child == 0 else rgt
        return node

    @property
    def n_embedded(self):
        return self.ptr


class DiscopDecoder(Decoder):
    def __init__(self, seed: int, recursive: bool = True, max_bits: int = 16, **kw):
        super().__init__(seed)
        self.rng = random.Random(seed)
        self.recursive = recursive
        self.max_bits = max_bits
        self._bits = []

    def step(self, p, pos):
        if not self.recursive:
            r = self.rng.random()
            n, toks = _base_copies(p, r, self.max_bits)
            if n == 0:
                return
            if pos not in toks:
                raise ValueError("token not reachable by any copy")
            self._bits.append(format(toks.index(pos), "0%db" % n))
            return
        tree = HuffmanTree(p)
        for node, child in tree.path(pos):
            q = tree.w[tree.left[node]] / tree.w[node]
            r = self.rng.random()
            c0 = 0 if r < q else 1
            c1 = 0 if (r + 0.5) % 1.0 < q else 1
            if c0 != c1:
                self._bits.append("0" if child == c0 else "1")

    def bits(self):
        return "".join(self._bits)
