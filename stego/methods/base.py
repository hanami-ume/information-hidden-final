"""Step-level interface shared by all steganographic samplers.

A sampler never looks at the language model. At every generation step it gets a
1-D probability tensor ``p`` (any order, any dtype) and returns the *position*
it chose inside ``p``. The decoder sees the same ``p`` and the observed position
and recovers bits. This separation lets one generation loop drive every method,
and lets SyncPool wrap any method by handing it a pool-level distribution
instead of a token-level one.
"""
from __future__ import annotations

from typing import List, Tuple

import torch


class Encoder:
    name = "base"

    def __init__(self, bits: str, seed: int, **kw):
        self.bits = bits
        self.seed = seed

    def step(self, p: torch.Tensor) -> int:
        raise NotImplementedError

    @property
    def n_embedded(self) -> int:
        """Number of message bits that are fully determined by the tokens so far."""
        raise NotImplementedError

    def can_stop(self) -> bool:
        """Whether generation may stop after the current token (SparSamp needs a block boundary)."""
        return True


class Decoder:
    def __init__(self, seed: int, **kw):
        self.seed = seed

    def step(self, p: torch.Tensor, pos: int) -> None:
        raise NotImplementedError

    def bits(self) -> str:
        raise NotImplementedError


# --------------------------------------------------------------------------
# Huffman tree for a probability vector (used by Discop's recursive variant and
# by the insecure HC baseline). O(n) two-queue construction on sorted weights.
# --------------------------------------------------------------------------
class HuffmanTree:
    """Nodes 0..n-1 are leaves (positions of ``p``), internal nodes follow; the
    root is the last node. ``left/right`` are child ids, ``w`` subtree weights."""

    def __init__(self, p: torch.Tensor):
        w = p.double().tolist()
        n = len(w)
        self.n_leaves = n
        order = sorted(range(n), key=lambda i: (w[i], i))  # ascending, deterministic
        self.w: List[float] = w[:]
        self.left: List[int] = [-1] * n
        self.right: List[int] = [-1] * n
        self.parent: List[int] = [-1] * n
        if n == 1:
            self.root = 0
            return
        q1 = order
        i1 = 0
        q2: List[int] = []
        i2 = 0

        def pop():
            nonlocal i1, i2
            if i1 < len(q1) and (i2 >= len(q2) or self.w[q1[i1]] <= self.w[q2[i2]]):
                i1 += 1
                return q1[i1 - 1]
            i2 += 1
            return q2[i2 - 1]

        for _ in range(n - 1):
            a = pop()
            b = pop()
            node = len(self.w)
            self.w.append(self.w[a] + self.w[b])
            # convention: heavier child on the left
            if self.w[a] >= self.w[b]:
                self.left.append(a); self.right.append(b)
            else:
                self.left.append(b); self.right.append(a)
            self.parent.append(-1)
            self.parent[a] = node
            self.parent[b] = node
            q2.append(node)
        self.root = len(self.w) - 1

    def is_leaf(self, node: int) -> bool:
        return node < self.n_leaves

    def path(self, leaf: int) -> List[Tuple[int, int]]:
        """[(internal_node, child_taken)] from root to ``leaf``; child 0=left, 1=right."""
        out = []
        node = leaf
        while self.parent[node] != -1:
            par = self.parent[node]
            out.append((par, 0 if self.left[par] == node else 1))
            node = par
        return out[::-1]
