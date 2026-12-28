import math

import numpy as np
import torch
from transformers.cache_utils import Cache

from .build import load_kernel
from .codec import D, G, RESIDUAL, SECTIONS, SEG_GROUPS, SPAN_MAX, TEXT, Codebook, cos_sin, plan, rotate, value_phase

NEVER = 2 ** 31 - 1
RECORD = 384


def compact(mask):
    order = torch.argsort((~mask).int(), dim=-1, stable=True)
    count = mask.sum(-1)
    return torch.where(torch.arange(D) < count[..., None], order, -1), count


def pack_fragments(B):
    hi = B.to(torch.bfloat16)
    lo = (B - hi.float()).to(torch.bfloat16)
    lane = torch.arange(32)
    r = 16 * torch.arange(B.shape[-2] // 16)[:, None, None] + 2 * (lane % 4)
    n = 8 * torch.arange(B.shape[-1] // 8)[:, None] + lane // 4

    def pack(x, row):
        a, b = (x[..., row + i, n].view(torch.int16).int() & 0xFFFF for i in (0, 1))
        return a | (b << 16)
    return torch.stack([pack(x, row) for x in (hi, lo) for row in (r, r + 8)], -1).contiguous().view(torch.float32)


def fragments(matrix, columns):
    B = torch.zeros(*matrix.shape[:2], 80, 112)
    picked = torch.gather(matrix, 2, columns.clamp(min=0)[..., None].expand_as(matrix)) * (columns >= 0)[..., None]
    B[..., :matrix.shape[-1], :] = picked[..., :112, :].transpose(-1, -2)
    return pack_fragments(B)


class PackedCodebook:
    def __init__(self, path, device="cuda"):
        cb = Codebook(path, "cpu", torch.float64)
        self.cb, self.device, self.repeat = cb, device, cb.config["repeat"]
        nf = len(cb.fast)
        self.bits, order = torch.sort(cb.bits, dim=-1, descending=True, stable=True)
        active, slow = self.bits > 0, order >= nf
        self.active = active.sum(-1)
        self.offset = torch.cumsum(self.bits, -1) - self.bits
        self.stride = self.bits.sum(-1) + self.active
        if (self.stride != RECORD).any():
            raise ValueError("the kernel expects exactly three bits per scalar")
        self.kind = slow.long()
        self.index = torch.where(slow, order - nf, cb.fast[order.clamp(max=nf - 1)])
        self.natural = order
        rows = self.index.clamp(max=len(cb.slow) - 1)[..., None].expand(-1, -1, -1, -1, len(cb.slow))
        used = (active & slow)[..., None]
        fact = (torch.gather(cb.F, 3, rows) * used).float()
        pact = (torch.gather(cb.P.transpose(-1, -2), 3, rows) * used).float()
        slow_map, slow_count = compact(active & slow)
        fast_map, fast_count = compact(active & ~slow)
        slot = (self.bits | self.kind << 4 | self.index << 8 | self.offset << 16) * active
        ints = [x.int().contiguous().to(device) for x in (slot, self.active, slow_map, slow_count, fast_map, fast_count)]
        self.slot, self.kact, self.slow_map, self.slow_count, self.fast_map, self.fast_count = ints
        shifted = [rotate(cb.mu.double(), cos_sin(torch.full((3,), 64 * w + 31.5, dtype=torch.float64), cb.inv)) for w in range(4)]
        self.mu, self.fact = torch.cat([cb.mu, *shifted], 1).float().contiguous().to(device), fact.contiguous().to(device)
        self.p_frag = torch.stack([fragments(x, c) for x, c in zip(pact, slow_map)]).to(device)
        self.f_frag = torch.stack([fragments(x, c) for x, c in zip(fact, slow_map)]).to(device)
        delta = torch.arange(256, dtype=torch.float64)[:, None] * cb.inv
        self.trig = torch.stack([torch.cos(delta), torch.sin(delta)], -1).float().contiguous().to(device)
        half = (torch.arange(32, dtype=torch.float64)[:, None] + 0.5) * cb.inv
        self.trig_frag = torch.cat([pack_fragments(x.float().T) for x in (torch.cos(half), torch.sin(half))]).to(device)
        self.kernel = load_kernel(self.repeat, cb.heads)
        self.kernel.set_constants(cb.slow.int(), cb.fast.int())

    def layer(self, l):
        return self.slot[l], self.kact[l], self.mu[l], self.fact[l], self.p_frag[l], self.slow_map[l], self.slow_count[l]


def is_1d(p):
    return bool((p == p[..., :1]).all())


def schedule(labels, pos, groups, segments, tail, steps, residual, protect):
    T = len(labels)
    slot_of = {int(t): i for i, t in enumerate(tail)}
    segments = [dict(m=s["m"], start=s["start"], ref=s["ref"], hi=s["hi"], first=-1, steps=[-1] * s["count"],
                     tokens=list(groups[s["m"]][s["start"]:s["start"] + s["count"]])) for s in segments]
    for s in segments:
        s["flat"] = is_1d(pos[np.stack(s["tokens"])])
    last = {s["m"]: s for s in segments}
    count, pending = [len(g) for g in groups], [[] for _ in range(3)]
    live, free, released, size = set(range(len(tail))), [], [], len(tail)
    events, new_slots, live_lists = [], [], []
    for step in range(steps + 1):
        free += released
        released = []
        if free:
            slot = free.pop(0)
        else:
            slot, size = size, size + 1
        slot_of[T + step] = slot
        live.add(slot)
        new_slots.append(slot)
        live_lists.append(sorted(live))
        leaving = T + step - residual
        if step == steps:
            break
        if leaving < 0 or leaving in protect:
            continue
        m = int(labels[leaving]) if leaving < T else TEXT
        pending[m].append(leaving)
        if len(pending[m]) < G:
            continue
        tokens = np.asarray(pending[m])
        pending[m] = []
        p = pos[tokens]
        lo, hi = p.min(0), p.max(0)
        if (hi - lo).max() > SPAN_MAX:
            continue
        s = last.get(m)
        if (s and len(s["steps"]) < SEG_GROUPS and s["flat"] == is_1d(p) and (lo >= s["ref"]).all()
                and (np.maximum(s["hi"], hi) - s["ref"]).max() <= SPAN_MAX):
            s["steps"].append(step)
            s["tokens"].append(tokens)
            s["hi"] = np.maximum(s["hi"], hi)
        else:
            s = last[m] = dict(m=m, start=count[m], ref=lo, hi=hi, first=step, steps=[step], tokens=[tokens], flat=is_1d(p))
            segments.append(s)
        released = [slot_of[int(t)] for t in tokens]
        live -= set(released)
        events.append(dict(step=step, m=m, group=count[m], segment=next(i for i, x in enumerate(segments) if x is s),
                           slots=released, pos=p, tokens=tokens))
        count[m] += 1
    return segments, events, count, new_slots, live_lists, size + 1


class PackedLMTCCache(Cache):
    def __init__(self, codebook, labels, pos, steps, suffix=None, batch=1, residual=RESIDUAL):
        super().__init__()
        self.book, self.batch, self.steps, self.decoded, self.auto = codebook, batch, steps, 0, True
        cb, device, H = codebook.cb, codebook.device, codebook.cb.heads
        labels, pos = np.asarray(labels, np.int64), np.asarray(pos, np.int64)
        self.T = T = len(labels)
        known = pos if suffix is None else np.concatenate([pos, np.asarray(suffix, np.int64)])
        extra = known[-1 if suffix is not None else slice(None)].max() + 1 + np.arange(max(0, T + steps + 1 - len(known)))
        self.pos = pos = np.concatenate([known, np.repeat(extra[:, None], 3, 1)])
        phase = np.concatenate([value_phase(pos[:T], labels), np.zeros(len(pos) - T, np.int64)])
        groups, prefix, tail = plan(labels, pos[:T], residual, cb.protect)
        segments, events, count, new_slots, live, self.capacity = schedule(
            labels, pos, groups, prefix, tail, steps, residual, cb.protect)
        self.events, self.live_lists, self.groups = events, live, groups
        self.prefix_groups = [len(g) for g in groups]
        self.caps = [max(1, n) for n in count]
        inv = cb.inv.numpy()

        def tensor(x, dtype=torch.int32):
            return torch.from_numpy(np.ascontiguousarray(x)).to(device, dtype)

        def trig(p):
            a = p[..., SECTIONS] * inv
            return np.stack([np.cos(a), np.sin(a)], -1)

        rows, refs, encode = [], [], []
        meta = [np.zeros((c, G), np.int64) for c in self.caps]
        self.group_pos = [np.zeros((c, G, 3), np.int64) for c in self.caps]
        self.group_ref = [np.zeros((c, 3), np.int64) for c in self.caps]
        self.group_phase = [np.zeros((c, G), np.int64) for c in self.caps]
        for i, s in enumerate(segments):
            m, tokens = s["m"], np.stack(s["tokens"])
            own = slice(s["start"], s["start"] + len(tokens))
            delta = pos[tokens] - s["ref"]
            rows.append([m, s["start"], len(tokens), int(s["flat"]), *delta.max((0, 1)), s["first"],
                         *s["steps"], *[NEVER] * (SEG_GROUPS - len(tokens))])
            refs.append(s["ref"])
            sign = phase[tokens]
            meta[m][own] = delta[..., 0] | delta[..., 1] << 8 | delta[..., 2] << 16 | np.where(sign < 0, 1, 2 * sign) << 24
            self.group_pos[m][own], self.group_ref[m][own], self.group_phase[m][own] = pos[tokens], s["ref"], sign
            encode += [[m, s["start"] + j, i, 0] for j, step in enumerate(s["steps"]) if step < 0]
        if not rows:
            rows, refs = [[0, 0, 0, 1, 0, 0, 0, NEVER] + [NEVER] * SEG_GROUPS], [np.zeros(3, np.int64)]
        encode.sort()
        self.work = np.asarray(encode, np.int64).reshape(-1, 4)
        self.work[:, 3] = G * np.arange(len(encode))
        self.work = tensor(self.work)
        self.work_tokens = tensor(np.concatenate([g.reshape(-1) for g in groups]))
        self.tokens = [tensor(x.reshape(-1)) for x in meta]
        self.segments, self.segment_trig = tensor(rows), tensor(trig(np.stack(refs)), torch.float32)
        self.prefix_trig = tensor(trig(pos[:T]), torch.float32)
        self.tail = tensor(tail, torch.int64)
        n = len(rows)
        processors = torch.cuda.get_device_properties(device).multi_processor_count
        self.per_split = max(1, math.ceil(batch * H * n / (8 * processors)))
        self.group_split = 2 if self.per_split == 1 and batch * H * n * 2 <= 6 * processors else 1
        self.splits = math.ceil(n / self.per_split) * self.group_split
        self.table = max(r[4] + 1 if r[3] else r[4] + r[5] + r[6] + 3 for r in rows) | 1
        if self.table > 513:
            raise ValueError("segment position span exceeds the kernel table")
        self.new_slot = tensor(new_slots)
        self.live = tensor(np.concatenate(live))
        self.live_offset = tensor(np.cumsum([0] + [len(x) for x in live] + [0]))
        self.tail_splits = max(1, math.ceil(max(map(len, live)) / 128))
        shape = (batch * H, self.splits + self.tail_splits, codebook.repeat)
        self.partial = torch.empty(*shape, D, device=device)
        self.log_sum = torch.empty(shape, device=device)
        self.counter = torch.zeros(batch * H, dtype=torch.int32, device=device)
        self.step = torch.zeros(1, dtype=torch.int32, device=device)
        commit_at = np.full(steps + 1, -1)
        commit_at[[e["step"] for e in events]] = np.arange(len(events))
        blank = [dict(m=0, group=0, segment=0, slots=[0] * G, pos=np.zeros((G, 3), np.int64))]
        listed = events or blank
        self.commit = (tensor(commit_at), tensor([[e["m"], e["group"], e["segment"], 0] for e in listed]),
                       tensor([e["slots"] for e in listed]), tensor(trig(np.stack([e["pos"] for e in listed])), torch.float32))
        self.stride = codebook.stride.transpose(1, 2).tolist()
        self.offset = [[c * o for c, row in zip(self.caps, s) for o in np.cumsum([0] + row[:-1]).tolist()] for s in self.stride]
        self.stride = [sum(s, []) for s in self.stride]
        self.K, self.V, self.tail_K, self.tail_V = [], [], [], []
        for l in range(cb.layers):
            words = codebook.stride[l].sum(0).tolist()
            self.K.append([torch.empty(batch, w * c, dtype=torch.int32, device=device) for w, c in zip(words, self.caps)])
            self.V.append([torch.empty(batch, H, c, RECORD, dtype=torch.int32, device=device) for c in self.caps])
            self.tail_K.append(torch.empty(batch, H, self.capacity, D, dtype=torch.bfloat16, device=device))
            self.tail_V.append(torch.empty(batch, H, self.capacity, D, dtype=torch.bfloat16, device=device))
        self.encoded = False

    def __len__(self):
        return self.book.cb.layers

    def get_seq_length(self, layer=0):
        return self.T + self.decoded if self.encoded else 0

    def get_max_cache_shape(self, layer=0):
        return None

    def arguments(self, l):
        return (self.K[l], self.offset[l], self.stride[l], self.V[l], self.caps, self.tokens, *self.book.layer(l),
                self.tail_K[l], self.tail_V[l], self.segments, self.segment_trig, self.book.trig, self.book.trig_frag, self.step, self.new_slot)

    def encode(self, l, K, V):
        K, V, book = K.contiguous(), V.contiguous(), self.book
        book.kernel.encode(*self.arguments(l), K, V, self.work, self.work_tokens, self.prefix_trig,
                           book.f_frag[l], book.fast_map[l], book.fast_count[l])
        n = len(self.tail)
        self.tail_K[l][0, :, :n], self.tail_V[l][0, :, :n] = K[:, self.tail], V[:, self.tail]
        if self.batch > 1:
            for x in (*self.K[l], *self.V[l], self.tail_K[l], self.tail_V[l]):
                x[1:] = x[:1]
        self.encoded = l == len(self) - 1

    def update(self, K, V, layer, cache_kwargs=None):
        if K.shape[0] != 1 or K.shape[2] != self.T:
            raise ValueError("prefill must contain exactly the planned prefix")
        self.encode(layer, K[0], V[0])
        return K, V

    def attend(self, q, k, v, l):
        if l == 0 and self.auto:
            if self.decoded > self.steps:
                raise RuntimeError("decode capacity exhausted")
            self.step.fill_(self.decoded)
            self.decoded += 1
        out = torch.empty_like(q)
        self.book.kernel.attn(q.contiguous(), k.contiguous(), v.contiguous(), *self.arguments(l), self.splits, self.per_split,
                              self.table, self.partial, self.log_sum, self.counter, out, self.live, self.live_offset,
                              self.tail_splits, self.group_split, *self.commit)
        return out

    def storage_bytes(self):
        tensors = [x for l in range(len(self)) for x in (*self.K[l], *self.V[l], self.tail_K[l], self.tail_V[l])]
        tensors += [*self.tokens, self.segments, self.segment_trig, self.new_slot, *self.commit]
        return sum(x.numel() * x.element_size() for x in tensors)

    def reconstruct(self, l, b=0):
        step, cb, book, device = int(self.step), self.book.cb, self.book, self.book.device
        keys, values = [], []
        for m in range(3):
            n = self.prefix_groups[m] + sum(e["m"] == m and e["step"] < step for e in self.events)
            if n:
                pos = torch.from_numpy(self.group_pos[m][:n]).to(device)
                ref = torch.from_numpy(self.group_ref[m][:n]).to(device)[:, None].expand_as(pos)
                sign = torch.from_numpy(self.group_phase[m][:n]).to(device)
                keys.append(torch.stack([decode_keys(self, l, h, m, b, n, pos, ref) for h in range(cb.heads)]))
                values.append(torch.stack([decode_values(x[:n], sign) for x in self.V[l][m][b]]))
        live = torch.as_tensor(self.live_lists[step], device=device)
        keys.append(self.tail_K[l][b][:, live].double())
        values.append(self.tail_V[l][b][:, live].double())
        return torch.cat(keys, 1), torch.cat(values, 1)


def unpack_scale(word):
    return ((word & 0xFFFF).int() << 16).view(torch.float32).double(), ((word >> 16).int() << 16).view(torch.float32).double()


def decode_keys(cache, l, h, m, b, n, pos, ref):
    cb, book, device = cache.book.cb, cache.book, cache.book.device
    cell, heads = (l, h, m), cb.heads
    stride, k = int(book.stride[cell]), int(book.active[cell])
    start = cache.offset[l][m * heads + h]
    words = cache.K[l][m][b, start:start + n * stride].view(n, stride).long() & 0xFFFFFFFF
    t = torch.arange(G, device=device)
    z = torch.zeros(n, G, D, dtype=torch.float64, device=device)
    for j in range(k):
        bits = int(book.bits[cell][j])
        bit = bits * (4 * (t % 8) + t // 8)
        at, shift = int(book.offset[cell][j]) + bit // 32, bit % 32
        code = (words[:, at] >> shift | words[:, (at + 1).clamp(max=stride - 1)] << (32 - shift)) & ((1 << bits) - 1)
        scale, zero = unpack_scale(words[:, stride - k + j])
        z[..., int(book.natural[cell][j])] = zero[:, None] + scale[:, None] * code
    inv, nf = cb.inv.to(device), len(cb.fast)
    fast, slow = cb.fast.to(device), cb.slow.to(device)
    local = torch.zeros_like(z)
    local[..., slow] = z[..., nf:] @ cb.P[cell].to(device).T
    out = rotate(cb.mu[cell].to(device).expand(n, G, D), cos_sin(pos, inv)) + rotate(local, cos_sin(ref, inv))
    out[..., fast] += z[..., :nf]
    return out.flatten(0, 1)


def decode_values(words, sign):
    n, device = len(words), words.device
    words = words.long() & 0xFFFFFFFF
    t, c = torch.arange(G, device=device)[:, None], torch.arange(D, device=device)
    word = (c // 16 * 8 + c % 8) * 4 + t % 8 // 2
    shift = 16 * (t % 2) + 8 * (t // 16) + 2 * (2 * (c // 8 % 2) + t // 8 % 2)
    code = words[:, word] >> shift & 3
    scale, zero = unpack_scale(words[:, 256:].view(n, G, 4).repeat_interleave(32, -1))
    return (zero + scale * (0.25 * sign[..., None] + code)).flatten(0, 1)
