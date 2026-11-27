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

import numpy as np
import torch


def build_pools_reference(ids: torch.Tensor, p: torch.Tensor, token_bytes: Sequence[Optional[bytes]]):
    """Straightforward O(k log k) construction by sorting candidate byte strings.

    Kept as the reference definition; ``PoolIndex.build`` is the fast version
    used in experiments, and ``tests/test_syncpool.py`` checks they agree.
    Returns (pool_probs[float64], members: List[List[pos]]), pools sorted by prob desc.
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
    idx = sorted(range(len(pools)), key=lambda i: (-probs[i], min(pools[i])))
    pools = [sorted(pools[i]) for i in idx]
    pool_p = torch.tensor([probs[i] for i in idx], dtype=torch.float64)
    pool_p = pool_p / pool_p.sum()
    return pool_p, pools


class PoolIndex:
    """Fast pool construction.

    Precomputes, for every vocabulary token, its *ancestors*: the vocabulary
    tokens whose bytes are proper prefixes of its bytes, shortest first. Within
    a candidate set, two candidates share a pool iff one is a prefix of the other,
    so the pool of candidate x is identified by the shortest candidate among
    {ancestors(x), x}. Per step this is one vectorised lookup.
    """

    def __init__(self, token_bytes: Sequence[Optional[bytes]]):
        self.tb = token_bytes
        V = len(token_bytes)
        self.by_bytes = {}
        for i, b in enumerate(token_bytes):
            if b:
                self.by_bytes.setdefault(b, i)
        anc = []
        dmax = 1
        for i, b in enumerate(token_bytes):
            a = []
            if b:
                for k in range(1, len(b)):
                    j = self.by_bytes.get(b[:k])
                    if j is not None and j != i:
                        a.append(j)
            anc.append(a)
            dmax = max(dmax, len(a))
        A = np.full((V, dmax + 1), -1, dtype=np.int64)
        for i, a in enumerate(anc):
            A[i, :len(a)] = a
            A[i, len(a)] = i  # the token itself closes the chain
        self.A = A
        self.max_len = max((len(b) for b in token_bytes if b), default=1)

    def build(self, ids: torch.Tensor, p: torch.Tensor):
        """Same contract as ``build_pools_reference`` but members are computed lazily:
        returns (pool_p, pools) where ``pools[j]`` is a list of positions."""
        ids_np = ids.numpy().astype(np.int64)
        V = self.A.shape[0]
        pos_of = np.full(V, -1, dtype=np.int64)
        pos_of[ids_np] = np.arange(len(ids_np))
        chain = self.A[ids_np]                       # [k, D]
        valid = chain >= 0
        is_cand = np.zeros_like(valid)
        is_cand[valid] = pos_of[chain[valid]] >= 0
        first = is_cand.argmax(axis=1)               # shortest candidate in the chain
        root_tok = chain[np.arange(len(ids_np)), first]
        root_pos = pos_of[root_tok]
        pp = p.double().numpy()
        uniq, inv = np.unique(root_pos, return_inverse=True)
        probs = np.bincount(inv, weights=pp, minlength=len(uniq))
        minpos = np.full(len(uniq), np.iinfo(np.int64).max)
        np.minimum.at(minpos, inv, np.arange(len(ids_np)))
        order = np.lexsort((minpos, -probs))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        pool_of_pos = rank[inv]
        pool_p = torch.from_numpy(probs[order] / probs.sum())
        return pool_p, _LazyPools(pool_of_pos)

    def matching_positions(self, ids: torch.Tensor, remaining: bytes) -> List[int]:
        """Positions of candidates whose bytes are a prefix of ``remaining``."""
        cand = set(ids.tolist())
        out = []
        idlist = None
        for k in range(1, min(len(remaining), self.max_len) + 1):
            j = self.by_bytes.get(remaining[:k])
            if j is not None and j in cand:
                if idlist is None:
                    idlist = {int(t): n for n, t in enumerate(ids.tolist())}
                out.append(idlist[j])
        return out


class _LazyPools:
    def __init__(self, pool_of_pos: np.ndarray):
        self.pool_of_pos = pool_of_pos

    def __getitem__(self, j: int) -> List[int]:
        return np.nonzero(self.pool_of_pos == j)[0].tolist()

    def __len__(self):
        return int(self.pool_of_pos.max()) + 1 if len(self.pool_of_pos) else 0


_INDEX_CACHE = {}


def get_index(token_bytes) -> PoolIndex:
    key = id(token_bytes)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = PoolIndex(token_bytes)
    return _INDEX_CACHE[key]


def build_pools(ids: torch.Tensor, p: torch.Tensor, token_bytes: Sequence[Optional[bytes]]):
    return get_index(token_bytes).build(ids, p)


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
        idx = get_index(self.tb)
        pool_p, pools = idx.build(ids, p)
        hits = {int(pools.pool_of_pos[m]) for m in idx.matching_positions(ids, remaining)}
        if not hits:
            raise ValueError("no candidate token matches the remaining text")
        if len(hits) > 1:
            raise RuntimeError("two pools match the text; pools are not prefix-closed")
        hit = hits.pop()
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
