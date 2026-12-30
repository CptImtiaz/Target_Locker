"""Distractor memory: embeddings of objects known *not* to be the target.

Filled from (a) candidates whose SAM2 re-initialisation failed verification and
(b) optionally the strong runner-up candidates seen in the same frame as a
confirmed re-acquisition (they co-exist with the target, so they are other
instances). In the first prototype the penalty was computed and then discarded by the
fusion step; here the per-candidate similarity is a fusion input, a learned-
fusion feature and an explicit abstention rule.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class DistractorMemory:
    def __init__(self, capacity: int = 16):
        self.bank = deque(maxlen=int(capacity))
        self.added = {"failed_reinit": 0, "runner_up": 0}

    def add(self, embedding: np.ndarray, source: str = "failed_reinit") -> None:
        self.bank.append(np.asarray(embedding, np.float32))
        self.added[source] = self.added.get(source, 0) + 1

    def similarity(self, emb: np.ndarray) -> np.ndarray:
        """Max cosine of each embedding to the bank; -1 when the bank is empty."""
        if len(emb) == 0:
            return np.zeros(0)
        if not self.bank:
            return -np.ones(len(emb))
        return (emb @ np.stack(self.bank).T).max(axis=1)

    def __len__(self):
        return len(self.bank)

    def summary(self) -> dict:
        return {"stored": len(self.bank), "added": dict(self.added)}
