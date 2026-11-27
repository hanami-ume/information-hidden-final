"""ADS: Adaptive Dynamic Sampling (Pang & Bai, USENIX Security 2026).

Step-level port of the official notebook (third_party/ads_official/ADS.ipynb,
Zenodo 10.5281/zenodo.18152848); ``tests/test_equivalence.py`` checks it
against the notebook's ``ADSStega.Encode/Decode``.

Idea: keep a list of candidate message values (initially all 2^L values of the
next L message bits). At each step draw ``len(list)`` i.i.d. samples from P_c
with a shared PRNG; candidate j "owns" sample j. The true message value picks its
sample as the output token, so the output is one i.i.d. draw from P_c and the
distribution is preserved. Only candidates whose sample equals the emitted token
survive. Whenever all survivors share a common bit prefix, those bits are
decided (embedded). When the list gets small it is *dynamically* doubled by
appending one more message bit, so the method adapts the number of bits per
token to the step's entropy without any explicit coding tree.

Implementation notes (kept from the official code): the prefix helper
``num_same_from_beg`` never returns the very last bit of a fully-identical
string; the 2^59 cap prevents int64 overflow. We use an explicit CPU
``torch.Generator`` (official code: the global CUDA generator) so the receiver
can replay the draws on any device.
"""
from __future__ import annotations

import torch

from .base import Decoder, Encoder


def msb_bits2int(bits):
    res = 0
    for i, bit in enumerate(bits[::-1]):
        res += bit * (2 ** i)
    return res


def num_same_from_beg(bits1, bits2):
    assert len(bits1) == len(bits2)
    i = 0
    for i in range(len(bits1)):
        if bits1[i] != bits2[i]:
            break
    return bits1[:i]


def msb_int2bits(inp, num_bits):
    if num_bits == 0:
        return []
    strlist = ("{0:0%db}" % num_bits).format(inp)
    return [int(s) for s in strlist]


class _ADSState:
    def __init__(self, seed: int, length: int, generator=None):
        self.L = length
        self.total_length = length
        self.record = torch.arange(2 ** length, dtype=torch.long)
        self.bit_index = 0
        if generator is None:
            generator = torch.Generator().manual_seed(int(seed))
        self.g = generator
        self.curve = []

    def sample(self, p):
        return torch.multinomial(p, num_samples=len(self.record), replacement=True, generator=self.g).cpu()

    def update(self, sample_index, x):
        self.record = self.record[torch.where(sample_index == x)[0]]
        self.curve.append(len(self.record))
        enc = num_same_from_beg(msb_int2bits(int(self.record.min()), self.total_length),
                                msb_int2bits(int(self.record.max()), self.total_length))
        bits = "".join(str(b) for b in enc)
        self.bit_index += len(bits)
        self.record = self.record - msb_bits2int([int(b) for b in bits] + [0] * (self.total_length - len(bits)))
        self.total_length -= len(bits)
        while len(self.record) <= 2 ** (self.L - 1) and int(self.record.max()) < 2 ** (60 - 1):
            self.record = torch.cat((self.record * 2, self.record * 2 + 1), dim=-1)
            self.total_length += 1
        return bits


class ADSEncoder(Encoder):
    name = "ads"

    def __init__(self, bits: str, seed: int, length: int = 9, generator=None, **kw):
        super().__init__(bits, seed)
        self.s = _ADSState(seed, length, generator)

    def step(self, p):
        s = self.s
        chunk = self.bits[s.bit_index:s.bit_index + s.total_length].ljust(s.total_length, "0")
        selection = torch.where(s.record == msb_bits2int([int(i) for i in chunk]))[0]
        sample_index = s.sample(p)
        x = int(sample_index[selection].item())
        s.update(sample_index, x)
        return x

    @property
    def n_embedded(self):
        return self.s.bit_index


class ADSDecoder(Decoder):
    def __init__(self, seed: int, length: int = 9, generator=None, **kw):
        super().__init__(seed)
        self.s = _ADSState(seed, length, generator)
        self._bits = []

    def step(self, p, pos):
        sample_index = self.s.sample(p)
        self._bits.append(self.s.update(sample_index, int(pos)))

    def bits(self):
        return "".join(self._bits)
