import argparse

import torch

from evaluation.benchmarks import BENCHMARKS
from evaluation.model import generate_packed as run_packed
from evaluation.model import load_model
from lmtc import Codebook, LMTCCache
from lmtc.packed import PackedCodebook

PROTOCOL = {**BENCHMARKS["omnivideobench"], "max_patches": 128}


@torch.inference_mode()
def generate_packed(model, codebook, video, prompt, max_new_tokens=512):
    request = model.prepare(dict(video=video), prompt, PROTOCOL)
    return model.decode(run_packed(model, codebook, request, *model.suffix(request, prompt), max_new_tokens))


@torch.inference_mode()
def generate_dense(model, codebook, video, prompt, max_new_tokens=512):
    request = model.prepare(dict(video=video), prompt, PROTOCOL)
    ids, pos = model.suffix(request, prompt)
    n = request.split
    cache = model.prefill(request)
    lmtc = LMTCCache(codebook, request.labels[:n], request.pos[:, :n].T)
    lmtc.process(cache)
    return model.decode(model.generate(ids, pos, cache, max_new_tokens, lmtc.fork(pos.T)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--codebook", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompt", default="Describe this video and what can be heard in it.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    model = load_model(args.model)
    run, codebook = (generate_dense, Codebook) if args.dense else (generate_packed, PackedCodebook)
    print(run(model, codebook(args.codebook), args.video, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
