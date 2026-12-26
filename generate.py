import argparse

import torch

from evaluation.benchmarks import BENCHMARKS
from evaluation.qwen import QwenOmni
from lmtc.decode import fused_decoding
from lmtc.packed import PackedCodebook, PackedLMTCCache


@torch.inference_mode()
def generate(model, book, item, prompt, protocol, max_new_tokens):
    request = model.prepare(item, prompt, protocol)
    ids, pos = model.suffix(request, prompt)
    n = request.split
    cache = PackedLMTCCache(book, request.labels[:n], request.pos[:, :n].T, len(ids) + max_new_tokens, pos.T)
    model.prefill(request, cache)
    with fused_decoding(model.thinker):
        for i in range(len(ids) - 1):
            model.forward(ids[i:i + 1], pos[:, i:i + 1], cache)
        out = model.generate(ids[-1:], pos[:, -1:], cache, max_new_tokens)
    return model.tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--codebook", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--prompt", default="Describe this video and what can be heard in it.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    protocol = {**BENCHMARKS["omnivideobench"], "max_patches": 128}
    model, book = QwenOmni(args.model), PackedCodebook(args.codebook)
    print(generate(model, book, dict(video=args.video), args.prompt, protocol, args.max_new_tokens))


if __name__ == "__main__":
    main()
