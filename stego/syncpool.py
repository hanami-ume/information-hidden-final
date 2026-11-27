"""SyncPool (Qi et al., IEEE TDSC 2024): provably secure disambiguation.

Our own implementation from the paper (the official GitHub repo was not
reachable from the build environment; the algorithm is short).

Problem. The sender emits token ids t_1..t_n but transmits *text*. The receiver
re-tokenises the text and may get a different id sequence (e.g. "Ġun"+"able"
vs "Ġunable"), so the sampler state desynchronises and extraction fails.
Classical fixes delete ambiguous candidates, which changes P_c and breaks
provable security.

SyncPool. At every step, group the candidate tokens into *ambiguity pools*:
tokens whose byte strings are prefixes of one another fall into the same pool
(connected components of the prefix relation; with sorted byte strings each
pool is a minimal "root" token plus all candidates that extend it). The
steganographic sampler embeds bits by choosing a *pool* from the pool-level
distribution P(pool) = sum of its members' probabilities. A token inside the
pool is then drawn with a shared PRNG proportional to the members'
probabilities; this inner draw carries no message, it only keeps sender and
receiver synchronised. The overall token distribution is unchanged, so any PSS
sampler stays provably secure. The cost is capacity: the entropy inside pools
is spent on synchronisation instead of payload.

Receiver. Given the remaining bytes of the text, exactly one pool contains a
token that is a prefix of the remaining bytes: if two candidates are both
prefixes of the same byte string, one is a prefix of the other, so they belong
to the same pool. The sampler decoder thus learns the pool, the shared PRNG
replays the inner draw (yielding the sender's exact token), and the receiver
advances by that token's bytes.
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import torch


def build_pools(ids: torch.Tensor, p: torch.Tensor, token_bytes: Sequence[Optional[bytes]]):
    """Return (pool_probs[float64], members: List[List[pos]]), pools sorted by prob desc.

    ``ids``/``p`` are the candidate token ids/probabilities (positions 0..k-1).
    """
    pos_list = list(range(len(ids)))
    tb = [token_bytes[int(i)] for i in ids.tolist()]
    order = sorted(pos_list, key=lambda j: tb[j])
    pools: List[List[int]] = []
    root: Optional[bytes] = None
    for j in order:
        b = tb[j]
        if root is not None and b.startswith(root):
            pools[-1].append(j)
        else:
            pools.append([j])
            root = b
    pp = p.double()
    probs = [float(pp[m].sum()) for m in pools]
    # deterministic order: probability desc, then smallest member position
    idx = sorted(range(len(pools)), key=lambda i: (-probs[i], min(pools[i])))
    pools = [sorted(pools[i]) for i in idx]
    pool_p = torch.tensor([probs[i] for i in idx], dtype=torch.float64)
    pool_p = pool_p / pool_p.sum()
    return pool_p, pools


class SyncPoolSender:
    def __init__(self, inner_encoder, token_bytes, seed: int):
        self.inner = inner_encoder
        self.tb = token_bytes
        self.rng = random.Random(seed ^ 0x5F3759DF)
        self.pool_entropy = 0.0  # entropy spent on synchronisation

    def step(self, p: torch.Tensor, ids: torch.Tensor) -> int:
        pool_p, pools = build_pools(ids, p, self.tb)
        j = self.inner.step(pool_p)
        return self._inner_pick(p, pools[j])

    def _inner_pick(self, p, members: List[int]) -> int:
        if len(members) == 1:
            return members[0]
        w = p.double()[members]
        w = w / w.sum()
        u = self.rng.random()
        cum = w.cumsum(0)
        k = int((cum > u).nonzero()[0].item()) if bool((cum > u).any()) else len(members) - 1
        return members[k]


class SyncPoolReceiver:
    """Text-level receiver. ``remaining`` is the byte string still to be parsed."""

    def __init__(self, inner_decoder, token_bytes, seed: int):
        self.inner = inner_decoder
        self.tb = token_bytes
        self.rng = random.Random(seed ^ 0x5F3759DF)

    def step(self, p: torch.Tensor, ids: torch.Tensor, remaining: bytes) -> int:
        pool_p, pools = build_pools(ids, p, self.tb)
        hit = None
        for j, members in enumerate(pools):
            for m in members:
                b = self.tb[int(ids[m])]
                if remaining.startswith(b):
                    if hit is not None and hit != j:
                        raise RuntimeError("two pools match the text; pools are not prefix-closed")
                    hit = j
                    break
        if hit is None:
            raise ValueError("no candidate token matches the remaining text")
        self.inner.step(pool_p, hit)
        members = pools[hit]
        if len(members) == 1:
            return members[0]
        w = p.double()[members]
        w = w / w.sum()
        u = self.rng.random()
        cum = w.cumsum(0)
        k = int((cum > u).nonzero()[0].item()) if bool((cum > u).any()) else len(members) - 1
        return members[k]
