import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluation.benchmarks import QWEN
from evaluation.media import UNIT, read_audio, smart_resize
from evaluation.qwen import QwenOmni
from lmtc.stats import build_codebook, weight_metric

CLIPS = ("0QdEYUt4LL8", "AiZKoCH3n7U", "02XbmweOzOY", "WkBkvlUoZpU")
DESCRIBE = ("Describe this video and its audio in as much detail as possible: the setting, every person and object, what "
            "each person does and says, how the scene changes over time, and the sounds and music you hear.")
EVENTS = ("What are the main events in this video? Explain them in the order in which they happen, and say what can be "
          "heard at each moment.")
CHOICE = "{}\nOptions:\n{}\nAnswer with the option letter, then explain your choice."
SECONDS, MAX_NEW_TOKENS, SINK_RATIO = 30.0, 512, 10.0


def read_clip(path):
    import decord
    reader = decord.VideoReader(str(path), num_threads=1)
    native = reader.get_avg_fps()
    stop = min(len(reader), int(SECONDS * native))
    index = np.arange(0, stop, max(1, round(native / 2)))
    index = index[:len(index) // 2 * 2]
    frames = reader.get_batch(index).asnumpy()
    size = smart_resize(*frames.shape[1:3], 128 * UNIT, 128 * UNIT)
    h, w = smart_resize(*size, 128 * UNIT, 768 * UNIT)
    if frames.shape[1:3] != (h, w):
        frames = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])
    duration = stop / native
    return frames, read_audio(str(path), duration), len(index) / duration


def first_questions(rows):
    chosen = {}
    for i in np.random.RandomState(0).permutation(len(rows)):
        chosen.setdefault(rows[i]["video_id"], rows[i])
    return chosen


@torch.inference_mode()
def collect(model, root):
    chosen = first_questions(json.loads((root / "qa.json").read_text()))
    heads = model.thinker.config.text_config.num_key_value_heads
    keys, norms, sinks = [[] for _ in model.layers], [], set()
    samples = [[[] for _ in range(3)] for _ in model.layers]
    hooks = [layer.self_attn.k_proj.register_forward_hook(lambda _, a, out, store=store: store.append(out[0].float().cpu()))
             for layer, store in zip(model.layers, keys)]
    hooks += [layer.register_forward_pre_hook(lambda _, args: norms.append(args[0][0].float().norm(dim=-1).cpu())) for layer in model.layers]

    def take(labels):
        for store, target in zip(keys, samples):
            k = torch.cat(store).view(len(labels), heads, -1)
            for m in range(3):
                target[m].append(k[torch.from_numpy(labels == m)])
            store.clear()

    for clip in CLIPS:
        frames, wav, fps = read_clip(root / "Videos" / clip / f"{clip}_video.mp4")
        row = chosen[clip]
        for prompt in (DESCRIBE, CHOICE.format(row["Question"], "\n".join(row["Choice"])), EVENTS):
            text = model.render(["video"], prompt, QWEN, None)
            request = model.encode(text, dict(videos=[frames], audio=[wav]), True, fps)
            norms.clear()
            cache = model.prefill(request)
            if prompt is DESCRIBE:
                size = torch.stack(norms)
                labels = request.labels[:request.split].copy()
                lead = int(np.flatnonzero(labels)[0])
                ratio = (size[:, :lead] / size.median(1, keepdim=True)[0]).amax(0)
                protect = tuple(torch.nonzero(ratio > SINK_RATIO).flatten().tolist())
                sinks.add(protect)
                labels[list(protect)] = -1
                take(labels)
            for store in keys:
                store.clear()
            ids, pos = model.suffix(request, prompt)
            out = model.generate(ids, pos, cache, MAX_NEW_TOKENS)
            take(np.zeros(len(ids) + len(out), np.int64))
    for hook in hooks:
        hook.remove()
    if len(sinks) != 1:
        raise RuntimeError(f"calibration clips disagree on the protected tokens: {sinks}")
    return [[torch.cat(x).double().numpy() for x in layer] for layer in samples], sinks.pop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--daily-omni", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = QwenOmni(args.model)
    config = model.thinker.config.text_config
    keys, protect = collect(model, args.daily_omni)
    heads = config.num_key_value_heads
    metrics = []
    for layer in model.layers:
        q = layer.self_attn.q_proj
        W, b, gamma = (x.detach().float().cpu().numpy().astype(np.float64) for x in (q.weight, q.bias, layer.input_layernorm.weight))
        metrics.append(weight_metric(W, b, gamma, heads))
    codebook = build_codebook(metrics, keys, config.rope_theta, protect, config.num_attention_heads // heads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(codebook, args.output)
    print("protected tokens", protect)


if __name__ == "__main__":
    main()
