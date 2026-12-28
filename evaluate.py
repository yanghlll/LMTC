import argparse
import json
from pathlib import Path

import torch

from evaluation.benchmarks import BENCHMARKS, load
from evaluation.model import generate_packed, load_model, share
from lmtc import Codebook, LMTCCache


@torch.inference_mode()
def answer(model, codebook, item, protocol, packed=False):
    questions = item["questions"]
    request = model.prepare(item, questions[0]["prompt"], protocol)
    prefix = model.prefill(request)
    base = None
    if codebook and not packed:
        base = LMTCCache(codebook, request.labels[:request.split], request.pos[:, :request.split].T)
        base.process(prefix)
    for q in questions:
        ids, pos = model.suffix(request, q["prompt"])
        if packed:
            out = generate_packed(model, codebook, request, ids, pos, protocol["max_new_tokens"], prefix)
        else:
            out = model.generate(ids, pos, share(prefix), protocol["max_new_tokens"], base and base.fork(pos.T))
        text = model.decode(out)
        yield dict(id=q["id"], answer=q["answer"], prediction=protocol["parse"](text, q["options"]), text=text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--codebook")
    parser.add_argument("--cache", choices=("dense", "packed"), default="dense")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    packed = args.cache == "packed"
    if packed and not args.codebook:
        parser.error("--cache packed needs --codebook")
    protocol, items = BENCHMARKS[args.benchmark], load(args.benchmark, args.data)
    items = items[args.shard::args.num_shards][:args.limit]
    done = {json.loads(line)["id"] for line in args.output.open()} if args.output.exists() else set()
    model = load_model(args.model)
    if packed:
        from lmtc.packed import PackedCodebook
        codebook = PackedCodebook(args.codebook)
    else:
        codebook = Codebook(args.codebook) if args.codebook else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as f:
        for item in items:
            if all(q["id"] in done for q in item["questions"]):
                continue
            rows = [r for r in answer(model, codebook, item, protocol, packed) if r["id"] not in done]
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            f.flush()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
