import math
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import soundfile
import torch
from PIL import Image
from torch.utils._pytree import tree_map
from transformers import AutoModel, AutoProcessor
from transformers.cache_utils import DynamicCache

from lmtc.codec import AUDIO, TEXT, VIDEO

from .media import RATE, has_audio, read_audio, read_audio_polyphase, read_image, read_video
from .model import OmniModel, from_bytes

FRAMES, VISION_BATCH, STFT_RATE = 128, 32, 100
SYSTEM = "You are a helpful assistant."


@dataclass
class Request:
    embeds: torch.Tensor
    pos: torch.Tensor
    labels: np.ndarray
    split: int
    text: str
    span: tuple
    stripped: bool
    head: list


class OmniVinci(OmniModel):
    def __init__(self, path, device="cuda:0"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map=device,
                                               low_cpu_mem_usage=True).to(device).eval()
        self.loader = sys.modules[type(self.processor).__module__.rsplit(".", 1)[0] + ".media"]
        self.lm, self.tok = self.model.llm, self.model.tokenizer
        self.config, self.layers = self.lm.config, self.lm.model.layers
        self.lm.lm_head.register_forward_pre_hook(lambda _, args: (args[0][:, -1:],))
        self.eos = {self.tok.eos_token_id, *self.tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])}
        tower = self.model.get_vision_tower()
        encode = tower.forward_feature
        tower.forward_feature = lambda images: torch.cat([encode(x) for x in images.split(VISION_BATCH)])

    def aligned_video(self, path, protocol):
        frames, times, duration = read_video(path, protocol["max_patches"], protocol["total_patches"], protocol["decoder_threads"])
        frames = [Image.fromarray(x) for x in frames.permute(0, 2, 3, 1).to(torch.uint8).numpy()]
        info = dict(video_path=path, has_audio=has_audio(path), video_duration=duration, audio_info=None,
                    video_frame_times=times, expected_frame_count=len(frames))
        if not info["has_audio"]:
            return frames, None, info
        sound = self.loader.Sound(dict(sample=read_audio(path), sample_rate=RATE))
        wav, audio = self.loader._load_speech(sound, self.processor.config)
        seconds, stop = self.processor.config.interleaved_video_segment_duration, audio["audio_end_sample_sec"]
        starts = [i * seconds for i in range(math.ceil(max(duration, stop) / seconds))]
        info.update(audio_info=audio,
                    segment_vis_indices_list=[[i for i, t in enumerate(times) if s <= t < s + seconds] for s in starts],
                    segment_aud_indices_list=[[round(s * STFT_RATE), round(min(s + seconds, stop) * STFT_RATE)] if s < stop else []
                                              for s in starts])
        return frames, wav, info

    def process(self, item, prompt, protocol):
        native, load = protocol["native_media"], self.loader
        for config in (self.model.config, self.processor.config):
            config.num_video_frames = FRAMES
            config.load_audio_in_video = "video" in item
            config.audio_chunk_length = "max_3600" if native else "max_300" if protocol["truncate_audio"] else "max"
        self.config._attn_implementation = "sdpa" if native else "flash_attention_2"
        extract = load._extract_video
        with tempfile.TemporaryDirectory() as folder:
            if "audios" in item:
                parts = []
                for i, path in enumerate(item["audios"]):
                    parts.append(load.Sound(f"{folder}/{i}.wav"))
                    soundfile.write(parts[-1].path, read_audio_polyphase(path), RATE)
            elif "image" in item:
                sample = dict(sample=from_bytes(read_audio, item["audio"]), sample_rate=RATE)
                parts = [from_bytes(read_image, item["image"]), load.Sound(sample)]
            else:
                parts = [load.Video(str(item["video"]))]
                if not native:
                    extract = lambda video, _: self.aligned_video(video.path, protocol)
            user = [protocol["user_prefix"]] if protocol["user_prefix"] else []
            conversation = [{"from": "human", "value": user + parts + [prompt]}]
            if not native:
                conversation.insert(0, {"from": "system", "value": [protocol["system"] or SYSTEM]})
            with patch.object(load, "_extract_video", extract):
                inputs = self.processor([conversation])
        media = inputs.media
        if not native:
            media.update({k: [x.to(torch.bfloat16) for x in media[k]] for k in ("image", "video") if k in media})
        if len(media.get("sound", [])) > 1:
            media["audio_info"] = [[info] for info in media["audio_info"][0]]
        return inputs, tree_map(lambda x: x.to(self.device) if torch.is_tensor(x) else x, media)

    def video_labels(self, info, video, sound):
        if not info["has_audio"]:
            return [VIDEO] * video
        separator = [TEXT] * len(self.model.encoders["video"].embed_tokens("\n"))
        stft = info["audio_info"]["new_audio_chunk_length"] * STFT_RATE
        labels, seen, heard = [], 0, 0
        for frames, samples in zip(info["segment_vis_indices_list"], info["segment_aud_indices_list"]):
            if frames:
                end = min(video, math.ceil((frames[-1] + 1) * (video / info["expected_frame_count"])))
                labels += [VIDEO] * (end - seen)
                seen = end
            labels += separator
            if samples:
                end = min(sound, math.ceil(samples[-1] * (sound / stft)))
                labels += [AUDIO] * (end - heard)
                heard = end
            labels += separator
        return labels

    def expand(self, inputs, media):
        lengths = {}
        hooks = [encoder.register_forward_hook(lambda _, a, out, name=name: lengths.update({name: [len(x) for x in out]}))
                 for name, encoder in self.model.encoders.items()]
        embeds = self.model._embed(inputs.input_ids.to(self.device), media, inputs.media_config, None,
                                   inputs.attention_mask.to(self.device))[0]
        for hook in hooks:
            hook.remove()
        names = {i: name for name, i in self.tok.media_token_ids.items()}
        videos = media["video_info"][0] if "video_info" in media else []
        sounds = iter(lengths.get("sound", []))
        labels = []
        for token in inputs.input_ids[0].tolist():
            name = names.get(token)
            if name == "video":
                labels += self.video_labels(videos[0], lengths["video"][0], lengths.get("sound", [0])[0])
            elif name == "image":
                labels += [VIDEO] * lengths["image"].pop(0)
            elif name == "sound":
                labels += [] if videos else [AUDIO] * next(sounds)
            else:
                labels.append(TEXT)
        if len(labels) != embeds.shape[1]:
            raise RuntimeError(f"{len(labels)} labels for {embeds.shape[1]} tokens")
        return embeds, np.asarray(labels, np.int64)

    def tokenize(self, text):
        encoded = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return encoded["input_ids"], encoded["offset_mapping"]

    def prepare(self, item, prompt, protocol):
        inputs, media = self.process(item, prompt, protocol)
        embeds, labels = self.expand(inputs, media)
        original = inputs.input_ids[0].tolist()
        text = self.tok.decode(original, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        prompt = unicodedata.normalize("NFC", prompt)
        stripped = prompt not in text
        prompt = prompt.strip() if stripped else prompt
        begin = text.rindex(prompt)
        ids, offsets = self.tokenize(text)
        if ids != original:
            raise RuntimeError("the rendered conversation does not tokenize to the processor's input")
        first = next(i for i, (_, end) in enumerate(offsets) if end > begin)
        pos = torch.arange(len(labels)).expand(3, -1)
        return Request(embeds, pos, labels, len(labels) - len(ids) + first, text, (begin, begin + len(prompt)),
                       stripped, ids[:first])

    def prepare_clip(self, path, prompt):
        return self.prepare(dict(video=path), prompt, dict(native_media=True, user_prefix=None))

    def forward(self, ids, pos, cache, embeds=None):
        ids = None if ids is None else ids[None].to(self.device)
        n = cache.get_seq_length() + pos.shape[1]
        return self.lm(input_ids=ids, inputs_embeds=embeds, position_ids=pos[:1].to(self.device), past_key_values=cache,
                        attention_mask=torch.ones(1, n, dtype=torch.long, device=self.device), use_cache=True).logits[0, -1]

    def prefill(self, request, cache=None):
        cache, n = DynamicCache() if cache is None else cache, request.split
        self.forward(None, request.pos[:, :n], cache, request.embeds[:, :n])
        return cache

    def suffix(self, request, prompt):
        prompt, (begin, end) = unicodedata.normalize("NFC", prompt), request.span
        prompt = prompt.strip() if request.stripped else prompt
        ids = self.tokenize(request.text[:begin] + prompt + request.text[end:])[0]
        n = len(request.head)
        if ids[:n] != request.head:
            raise RuntimeError("the question changed the tokens of the shared prefix")
        ids = torch.tensor(ids[n:])
        return ids, (request.split + torch.arange(len(ids))).expand(3, -1)
