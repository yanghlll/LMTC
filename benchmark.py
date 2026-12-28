import argparse
import gc
import json
import statistics
import time

import numpy as np
import torch
from flash_attn import flash_attn_with_kvcache
from transformers.cache_utils import Cache

from evaluation.benchmarks import BENCHMARKS
from evaluation.model import load_model
from lmtc.codec import cos_sin, rotate
from lmtc.decode import fused_decoding
from lmtc.packed import PackedCodebook, PackedLMTCCache

WARMUP = 16


class FlashCache(Cache):
    def __init__(self, layers, batch, steps):
        super().__init__()
        self.K, self.V = [], []
        for K, V in layers:
            for x, store in ((K, self.K), (V, self.V)):
                buffer = torch.empty(batch, x.shape[1] + steps, x.shape[0], x.shape[2], dtype=torch.bfloat16, device="cuda")
                buffer[:, :x.shape[1]] = x.cuda().transpose(0, 1)
                store.append(buffer)
        self.T = self.K[0].shape[1] - steps
        self.length = torch.full((batch,), self.T, dtype=torch.int32, device="cuda")

    def get_seq_length(self, layer=0):
        return self.T

    def set_step(self, step):
        self.length.fill_(self.T + step)

    def attend(self, q, k, v, l):
        return flash_attn_with_kvcache(q[:, None], self.K[l], self.V[l], k=k[:, None], v=v[:, None], cache_seqlens=self.length)

    def storage_bytes(self):
        return sum(2 * x.numel() for x in self.K + self.V)


class Workload:
    def __init__(self, model, video):
        protocol = {**BENCHMARKS["omnivideobench"], "max_patches": 128}
        request = model.prepare(dict(video=video), "Describe the video.", protocol)
        n = request.split
        raw = []
        hooks = [layer.self_attn.k_proj.register_forward_hook(lambda _, a, out: raw.append(out[0].float().cpu())) for layer in model.layers]
        cache = model.prefill(request)
        for hook in hooks:
            hook.remove()
        self.labels, self.pos = request.labels[:n], request.pos[:, :n].T.numpy()
        self.inv = model.lm.model.rotary_emb.inv_freq.double().cpu()
        self.raw = [k.view(n, -1, 128).transpose(0, 1) for k in raw]
        self.K, self.V = [k[0].cpu() for k in cache.key_cache], [v[0].cpu() for v in cache.value_cache]
        self.first = int(np.flatnonzero(self.labels)[0])
        self.shift = int(self.pos.max() - self.pos[self.first].min()) + 1

    def extend(self, context):
        n, media = len(self.labels), np.arange(self.first, len(self.labels))
        copies = max(0, context - n) // len(media) + 1
        source = np.concatenate([np.arange(n), np.tile(media, copies)])[:context]
        copy = np.concatenate([np.zeros(n, int), np.repeat(np.arange(1, copies + 1), len(media))])[:context]
        pos = self.pos[source] + copy[:, None] * self.shift
        cs = cos_sin(torch.from_numpy(pos), self.inv)

        def layers():
            for raw, K, V in zip(self.raw, self.K, self.V):
                moved = rotate(raw[:, source].double(), cs).to(torch.bfloat16)
                yield torch.where(torch.from_numpy(copy > 0)[None, :, None], moved, K[:, source]), V[:, source]
        return self.labels[source], pos, layers()


def build(method, book, work, context, batch, steps):
    labels, pos, layers = work.extend(context)
    if method == "bf16":
        return FlashCache(layers, batch, steps), int(pos.max()) + 1
    cache = PackedLMTCCache(book, labels, pos, steps, batch=batch)
    for l, (K, V) in enumerate(layers):
        cache.encode(l, K.cuda(), V.cuda())
    cache.auto = False
    cache.set_step = cache.step.fill_
    return cache, int(pos.max()) + 1


def measure(model, method, book, work, context, batch, steps):
    cache, start = build(method, book, work, context, batch, WARMUP + steps)
    lm = model.lm
    tokens = torch.randint(1000, 100000, (WARMUP + steps, batch, 1), generator=torch.Generator().manual_seed(0)).cuda()
    embeds = lm.get_input_embeddings()(tokens)
    x, at = embeds[0].clone(), torch.tensor([context], device="cuda")
    shape = (3, batch, 1) if model.config.rope_scaling else (batch, 1)
    pos = torch.full(shape, start, device="cuda")

    def forward():
        return lm(inputs_embeds=x, past_key_values=cache, use_cache=True, cache_position=at, position_ids=pos).logits

    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    with fused_decoding(lm):
        with torch.cuda.stream(stream):
            for _ in range(2):
                cache.set_step(0)
                forward()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            forward()
    for i in range(WARMUP + steps):
        if i == WARMUP:
            torch.cuda.synchronize()
            begin = time.perf_counter()
        x.copy_(embeds[i])
        at.fill_(context + i)
        pos.fill_(start + i)
        cache.set_step(i)
        graph.replay()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - begin) / steps, cache.storage_bytes()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--codebook", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384, 65536, 131072, 262144])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    model, book = load_model(args.model), PackedCodebook(args.codebook)
    work = Workload(model, args.video)
    for context in args.contexts:
        for method in ("bf16", "lmtc"):
            runs = []
            for _ in range(args.repeats):
                runs.append(measure(model, method, book, work, context, args.batch, args.steps))
                gc.collect()
                torch.cuda.empty_cache()
            latency = statistics.median(r[0] for r in runs)
            print(json.dumps(dict(method=method, context=context, batch=args.batch, latency_ms=round(latency, 3),
                                  tokens_per_second=round(1000 * args.batch / latency, 2), kv_gib=round(runs[0][1] / 2 ** 30, 3))), flush=True)


if __name__ == "__main__":
    main()
