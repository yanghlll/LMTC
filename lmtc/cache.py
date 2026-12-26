import copy

import numpy as np
import torch

from .codec import D, G, RESIDUAL, SEG_GROUPS, SPAN_MAX, TEXT, plan, quantize_keys, quantize_values, value_phase


class LMTCCache:
    def __init__(self, codebook, labels, pos, residual=RESIDUAL):
        self.cb, self.residual = codebook, residual
        self.labels = np.asarray(labels, np.int64)
        self.pos = np.asarray(pos, np.int64)
        self.phase = value_phase(self.pos, self.labels)
        self.T = len(self.labels)
        self.suffix = np.zeros((0, 3), np.int64)
        self.cursor, self.committed = None, 0
        self.pending, self.segment = [[] for _ in range(3)], [None] * 3

    def fork(self, suffix):
        other = copy.copy(self)
        other.pending = [list(p) for p in self.pending]
        other.segment = copy.deepcopy(self.segment)
        other.suffix = np.asarray(suffix, np.int64)
        return other

    def positions(self, tokens):
        known = np.concatenate([self.pos, self.suffix])
        extra = np.maximum(tokens - len(known) + 1, 0)
        return known[np.minimum(tokens, len(known) - 1)] + np.where(extra[..., None] > 0, known[-1].max() - known[-1] + extra[..., None], 0)

    def commit(self, cache, m, tokens, ref):
        n = len(tokens)
        pos = self.positions(tokens)
        phase = np.where(tokens < self.T, self.phase[np.minimum(tokens, self.T - 1)], 0)
        ref = np.broadcast_to(ref[:, None], pos.shape).copy()
        index, pos, ref, phase = (torch.from_numpy(x).to(self.cb.inv.device) for x in (tokens.reshape(-1), pos, ref, phase))
        for layer, (K, V) in enumerate(zip(cache.key_cache, cache.value_cache)):
            shape = (K.shape[1], n, G, D)
            k = quantize_keys(self.cb, layer, m, K[0][:, index].view(shape), pos, ref)
            v = quantize_values(V[0][:, index].view(shape), phase)
            K[0, :, index] = k.flatten(1, 2).to(K.dtype)
            V[0, :, index] = v.flatten(1, 2).to(V.dtype)
        self.committed += n * G

    @torch.no_grad()
    def process(self, cache):
        n = cache.key_cache[0].shape[2]
        if self.cursor is None:
            groups, segments, _ = plan(self.labels, self.pos, self.residual, self.cb.protect)
            for m in range(3):
                own = [s for s in segments if s["m"] == m]
                if own:
                    self.commit(cache, m, groups[m], np.repeat([s["ref"] for s in own], [s["count"] for s in own], 0))
                    self.segment[m] = [own[-1]["ref"], own[-1]["hi"], own[-1]["count"]]
            self.cursor = max(0, n - self.residual)
        while self.cursor < n - self.residual:
            t = self.cursor
            self.cursor += 1
            if t in self.cb.protect:
                continue
            m = int(self.labels[t]) if t < self.T else TEXT
            self.pending[m].append(t)
            if len(self.pending[m]) < G:
                continue
            tokens = np.asarray(self.pending[m])
            self.pending[m] = []
            p = self.positions(tokens)
            lo, hi = p.min(0), p.max(0)
            if (hi - lo).max() > SPAN_MAX:
                continue
            s = self.segment[m]
            if s and s[2] < SEG_GROUPS and (lo >= s[0]).all() and (np.maximum(s[1], hi) - s[0]).max() <= SPAN_MAX:
                self.segment[m] = [s[0], np.maximum(s[1], hi), s[2] + 1]
            else:
                self.segment[m] = [lo, hi, 1]
            self.commit(cache, m, tokens[None], self.segment[m][0][None])
