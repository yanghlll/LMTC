import sys
import tempfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lmtc import Codebook, LMTCCache
from lmtc.codec import D
from lmtc.packed import PackedCodebook, PackedLMTCCache
from lmtc.stats import build_codebook

STEPS = 200


def request(rng, media):
    labels, pos, t = [np.zeros(40, int)], [np.repeat(np.arange(40)[:, None], 3, 1)], 40
    for _ in range(media):
        h, w = np.divmod(np.arange(150), 15)
        labels += [np.full(150, 2), np.ones(50, int)]
        pos += [np.stack([np.full(150, t), t + h, t + w], 1), np.repeat(t + np.arange(50)[:, None], 3, 1)]
        t += 50
    return np.concatenate(labels), np.concatenate(pos)


def bf16_normal(rng, *shape):
    return torch.from_numpy(rng.standard_normal(shape)).to(torch.bfloat16)


def compare(packed, state, original, l, step, K, V):
    order = [np.concatenate([packed.groups[m].reshape(-1), *[e["tokens"] for e in packed.events if e["m"] == m and e["step"] < step]])
             for m in range(3)]
    order = torch.from_numpy(np.concatenate(order).astype(np.int64)).cuda()
    if len(order):
        n = len(order)
        dense_K, dense_V = (x[l][0][:, order].double() for x in (state.key_cache, state.value_cache))
        exact = original[1][:, order].double()
        K_error = (K[:, :n] - dense_K).abs() / dense_K.square().mean().sqrt()
        V_error = ((V[:, :n] - exact).abs() - (dense_V - exact).abs()).abs() / exact.square().mean().sqrt()
        assert K_error.median() < 0.002 and (K_error > 0.03).double().mean() < 0.005, (step, l, K_error.max())
        assert V_error.max() < 0.03, (step, l, V_error.max())


def check(path, repeat, heads, protect, media):
    rng = np.random.default_rng(0)
    scale = np.exp(rng.normal(size=(heads, D, 1)))
    mix = [m @ m.transpose(0, 2, 1) / D for m in (rng.normal(size=(heads, D, D)) * scale for _ in range(2))]
    keys = [[rng.normal(size=(600, heads, D)) * np.exp(rng.normal(size=D)) + rng.normal(size=D) for _ in range(3)] for _ in range(2)]
    torch.save(build_codebook(mix, keys, 1e6, protect, repeat), path)
    labels, pos = request(rng, media)
    T = len(labels)
    prefix = [(bf16_normal(rng, heads, T, D).cuda(), bf16_normal(rng, heads, T, D).cuda()) for _ in range(2)]
    suffix = pos[-1].max() + 1 + np.repeat(np.r_[0, 0, np.arange(1, 30)][:, None], 3, 1)
    packed = PackedLMTCCache(PackedCodebook(path), labels, pos, STEPS, suffix)
    for l, (K, V) in enumerate(prefix):
        packed.update(K[None], V[None], l)
    state = SimpleNamespace(key_cache=[K[None].clone() for K, _ in prefix], value_cache=[V[None].clone() for _, V in prefix])
    dense = LMTCCache(Codebook(path, dtype=torch.float64), labels, pos)
    dense.process(state)
    dense = dense.fork(suffix)
    history = [([], []) for _ in prefix]
    for step in range(STEPS):
        new = [[bf16_normal(rng, 1, heads, D).cuda() for _ in range(2)] for _ in prefix]
        for l, (k, v) in enumerate(new):
            q = bf16_normal(rng, 1, heads * repeat, D).cuda()
            out = packed.attend(q, k, v, l)
            history[l][0].append(k.transpose(0, 1))
            history[l][1].append(v.transpose(0, 1))
            state.key_cache[l] = torch.cat([state.key_cache[l], k[:, :, None]], 2)
            state.value_cache[l] = torch.cat([state.value_cache[l], v[:, :, None]], 2)
            if step % 40 == 0 or step == STEPS - 1:
                K, V = packed.reconstruct(l)
                query = q.double().view(heads, repeat, D)
                expected = (torch.softmax(query @ K.transpose(1, 2) / D ** 0.5, -1) @ V).view(-1, D)
                error = (out[0].double() - expected).norm(dim=-1) / expected.norm(dim=-1)
                assert error.max() < 0.02, (step, l, error.max())
                compare(packed, state, [torch.cat([x, *y], 1) for x, y in zip(prefix[l], history[l])], l, step, K, V)
        dense.process(state)
    committed = 32 * (sum(packed.prefix_groups) + len(packed.events))
    assert committed == dense.committed and (media == 0 or committed > 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        for (repeat, heads, protect), media in product([(7, 4, (2,)), (8, 2, (0, 2))], map(int, sys.argv[1:] or (0, 1, 40))):
            check(Path(folder) / "codebook.pt", repeat, heads, protect, media)
            print(f"repeat={repeat} heads={heads} media={media} passed", flush=True)
