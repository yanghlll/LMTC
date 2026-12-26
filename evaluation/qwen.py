import tempfile
from dataclasses import dataclass

import numpy as np
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from transformers.cache_utils import DynamicCache

from lmtc.codec import AUDIO, VIDEO

from .media import has_audio, read_audio, read_audio_polyphase, read_image, read_video

CHUNK = 16384
TAIL = "<|im_end|>\n<|im_start|>assistant\n"


@dataclass
class Request:
    ids: torch.Tensor
    pos: torch.Tensor
    labels: np.ndarray
    split: int
    body: int
    inputs: dict


def chunked(forward):
    def run(x):
        if x.shape[1] <= 2 * CHUNK:
            return forward(x)
        out = torch.empty_like(x)
        for i in range(0, x.shape[1], CHUNK):
            out[:, i:i + CHUNK] = forward(x[:, i:i + CHUNK])
        return out
    return run


def share(cache):
    return DynamicCache.from_legacy_cache(tuple(zip(cache.key_cache, cache.value_cache)))


def from_bytes(read, data):
    with tempfile.NamedTemporaryFile(suffix=data[1]) as f:
        f.write(data[0])
        f.flush()
        return read(f.name)


class QwenOmni:
    def __init__(self, path, device="cuda:0"):
        self.device = device
        self.processor = Qwen2_5OmniProcessor.from_pretrained(path)
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2", device_map=device)
        model.disable_talker()
        self.thinker = model.eval().thinker
        self.thinker.lm_head.register_forward_pre_hook(lambda _, args: (args[0][:, -1:],))
        self.layers = self.thinker.model.layers
        for layer in self.layers:
            layer.mlp.forward = chunked(layer.mlp.forward)
        self.tok = self.processor.tokenizer
        self.eos = {self.tok.eos_token_id, *self.tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])}

    def render(self, kinds, prompt, system, user_prefix):
        content = [{"type": k, k: ""} for k in kinds] + [{"type": "text", "text": prompt}]
        if user_prefix:
            content.insert(0, {"type": "text", "text": user_prefix})
        messages = [{"role": "user", "content": content}]
        if system is not None:
            messages.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return text[0] if isinstance(text, list) else text

    def media(self, item, protocol):
        if "audios" in item:
            wavs = [read_audio_polyphase(p) for p in item["audios"]]
            return ["audio"] * len(wavs), dict(audio=wavs), False
        if "image" in item:
            return ["image", "audio"], dict(images=[from_bytes(read_image, item["image"])], audio=[from_bytes(read_audio, item["audio"])]), False
        path = str(item["video"])
        frames, duration = read_video(path, protocol["max_patches"], protocol["total_patches"], protocol["decoder_threads"])
        if "audio" in item:
            return ["video", "audio"], dict(videos=[frames], audio=[read_audio(item["audio"])]), False
        if not has_audio(path):
            return ["video"], dict(videos=[frames]), False
        wav = read_audio(path, None if protocol["full_audio"] else duration)
        if protocol["repeat_audio"]:
            return ["video", "audio"], dict(videos=[frames], audio=[wav, wav]), True
        return ["video"], dict(videos=[frames], audio=[wav]), True

    def prepare(self, item, prompt, protocol):
        kinds, media, interleaved = self.media(item, protocol)
        text = self.render(kinds, prompt, protocol["system"], protocol["user_prefix"])
        return self.encode(text, media, interleaved, 2.0, protocol["truncate_audio"], protocol["closed_prefix"])

    def encode(self, text, media, interleaved, fps, truncate_audio=True, closed_prefix=False):
        extra = dict(audio_kwargs=dict(truncation=truncate_audio)) if "audio" in media else {}
        if "videos" in media:
            extra["fps"] = fps
        inputs = dict(self.processor(text=text, return_tensors="pt", padding=True, use_audio_in_video=interleaved, **media, **extra))
        ids = inputs.pop("input_ids")[0]
        inputs.pop("attention_mask")
        c = self.thinker.config
        lengths = inputs["feature_attention_mask"].sum(-1) if "feature_attention_mask" in inputs else None
        pos, _ = self.thinker.get_rope_index(
            ids[None], inputs.get("image_grid_thw"), inputs.get("video_grid_thw"), torch.ones_like(ids)[None],
            interleaved, lengths, inputs.get("video_second_per_grid"))
        labels = np.zeros(len(ids), np.int64)
        labels[(ids == c.audio_token_id).numpy()] = AUDIO
        labels[((ids == c.video_token_id) | (ids == c.image_token_id)).numpy()] = VIDEO
        body = int(torch.nonzero((ids == c.vision_end_token_id) | (ids == c.audio_end_token_id))[-1]) + 1
        split = body if closed_prefix else int(np.flatnonzero(labels)[-1]) + 1
        inputs = {k: v.to(self.device, torch.bfloat16 if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
        inputs["use_audio_in_video"] = interleaved
        return Request(ids, pos[:, 0], labels, split, body, inputs)

    def forward(self, ids, pos, cache, **inputs):
        n = cache.get_seq_length() + len(ids)
        return self.thinker(input_ids=ids[None].to(self.device), position_ids=pos[:, None].to(self.device), past_key_values=cache,
                            attention_mask=torch.ones(1, n, dtype=torch.long, device=self.device), use_cache=True, **inputs).logits[0, -1]

    def prefill(self, request, cache=None):
        cache, n = DynamicCache() if cache is None else cache, request.split
        self.forward(request.ids[:n], request.pos[:, :n], cache, **request.inputs)
        return cache

    def suffix(self, request, prompt):
        tail = self.tok(prompt + TAIL, add_special_tokens=False, return_tensors="pt").input_ids[0]
        head = slice(request.split, request.body)
        start = request.pos[:, request.body:request.body + 1]
        return torch.cat([request.ids[head], tail]), torch.cat([request.pos[:, head], start + torch.arange(len(tail))], 1)

    def generate(self, ids, pos, cache, max_new_tokens, compress=None):
        out = []
        while True:
            token = int(self.forward(ids, pos, cache).argmax())
            if compress:
                compress.process(cache)
            if token in self.eos or len(out) == max_new_tokens:
                return out
            out.append(token)
            ids, pos = torch.tensor([token]), pos[:, -1:].amax(0, keepdim=True).expand(3, 1) + 1
