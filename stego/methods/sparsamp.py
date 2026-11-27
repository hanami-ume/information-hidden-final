"""SparSamp (Wang et al., USENIX Security 2025): efficient PSS via sparse sampling.

Step-level port of the official artifact (third_party/sparsamp_official/
sparsamp.py, Zenodo 10.5281/zenodo.15025436). The arithmetic is kept
line-for-line; ``tests/test_equivalence.py`` checks that our port produces the
same tokens and bits as the official functions.

Idea: a message block m (block_size bits) is read as an integer k in
[0, n) with n = 2^block_size. The n candidate "sampling points" are
r_k = (k/n + r) mod 1, where r is a shared pseudo-random number. Sampling the
token at r_m is exactly ordinary inverse-CDF sampling (r_m is uniform), so the
distribution is preserved. After the token is chosen, only the points that fall
into that token's interval remain possible (n shrinks to n'), and they are
re-indexed 0..n'-1. When n reaches 1 the receiver knows the whole block. Each
step costs O(1) extra work beyond the model call, which is SparSamp's selling
point compared with Discop's copies.
"""
from __future__ import annotations

import random
from math import ceil

import torch

from .base import Decoder, Encoder


def _bounds(cum: torch.Tensor, v: int):
    lower = cum[v - 1].item() if v > 0 else 0.0
    upper = cum[v].item() if v < len(cum) - 1 else 1.0
    return lower, upper


def _func_mrn(k_m, n_m, r):
    res = (k_m / n_m) + r
    if res >= 1:
        res = res - 1
    return res


class SparSampEncoder(Encoder):
    name = "sparsamp"

    def __init__(self, bits: str, seed: int, block_size: int = 32, **kw):
        super().__init__(bits, seed)
        self.rng = random.Random(seed)
        self.bs = block_size
        self.m_index = 0
        self.n_m = 2 ** block_size
        self.k_m = int(self._block(0), 2)
        self.blocks_done = 0
        self._boundary = True

    def _block(self, i):
        return self.bits[i:i + self.bs].ljust(self.bs, "0")

    def step(self, p):
        r = self.rng.random()
        cum = p.to(torch.float64).cumsum(0)
        r_i_m = _func_mrn(self.k_m, self.n_m, r)
        nz = (cum > r_i_m).nonzero()
        token_index = int(nz[0].item()) if len(nz) else len(cum) - 1
        se0, se1 = _bounds(cum, token_index)
        temp0 = ceil((se0 - r) * self.n_m)
        temp1 = ceil((se1 - r) * self.n_m)
        if self.k_m + r * self.n_m >= self.n_m:
            self.k_m = self.k_m - self.n_m - temp0
        else:
            self.k_m = self.k_m - temp0
        self.n_m = temp1 - temp0
        self._boundary = False
        if self.n_m == 1:  # block fully determined
            self.blocks_done += 1
            self.m_index += self.bs
            self.n_m = 2 ** self.bs
            self.k_m = int(self._block(self.m_index), 2)
            self._boundary = True
        return token_index

    @property
    def n_embedded(self):
        return self.blocks_done * self.bs

    def can_stop(self):
        return self._boundary


class SparSampDecoder(Decoder):
    def __init__(self, seed: int, block_size: int = 32, **kw):
        super().__init__(seed)
        self.rng = random.Random(seed)
        self.bs = block_size
        self.n_m = 2 ** block_size
        self.n_arr, self.t0_arr = [], []
        self.msg = []

    def step(self, p, pos):
        r = self.rng.random()
        cum = p.to(torch.float64).cumsum(0)
        se0, se1 = _bounds(cum, pos)
        temp0 = ceil((se0 - r) * self.n_m)
        temp1 = ceil((se1 - r) * self.n_m)
        self.n_m = temp1 - temp0
        self.t0_arr.append(temp0)
        self.n_arr.append(self.n_m)
        if self.n_m == 1:
            count = len(self.t0_arr) - 2
            k_m = self.t0_arr[count + 1]
            while count >= 0:
                n_new = self.n_arr[count]
                k_m = self.t0_arr[count] + ((k_m + n_new) % n_new)
                count -= 1
            k_m = (k_m + 2 ** self.bs) % 2 ** self.bs
            self.msg.append(format(k_m, "0%db" % self.bs))
            self.t0_arr, self.n_arr = [], []
            self.n_m = 2 ** self.bs

    def bits(self):
        return "".join(self.msg)
