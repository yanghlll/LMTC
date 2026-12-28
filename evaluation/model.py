import tempfile

import torch
from transformers.cache_utils import DynamicCache


def share(cache):
    return DynamicCache.from_legacy_cache(tuple(zip(cache.key_cache, cache.value_cache)))


def from_bytes(read, data):
    with tempfile.NamedTemporaryFile(suffix=data[1]) as f:
        f.write(data[0])
        f.flush()
        return read(f.name)


class OmniModel:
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

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()


@torch.inference_mode()
def generate_packed(model, codebook, request, ids, pos, max_new_tokens, prefix=None):
    from lmtc.decode import fused_decoding
    from lmtc.packed import PackedLMTCCache
    n = request.split
    cache = PackedLMTCCache(codebook, request.labels[:n], request.pos[:, :n].T, len(ids) + max_new_tokens, pos.T)
    if prefix is None:
        model.prefill(request, cache)
    else:
        for layer, (keys, values) in enumerate(zip(prefix.key_cache, prefix.value_cache)):
            cache.update(keys, values, layer)
    with fused_decoding(model.lm):
        for i in range(len(ids) - 1):
            model.forward(ids[i:i + 1], pos[:, i:i + 1], cache)
        return model.generate(ids[-1:], pos[:, -1:], cache, max_new_tokens)


def load_model(path):
    from transformers import PretrainedConfig
    if PretrainedConfig.get_config_dict(path)[0]["model_type"] == "vila":
        from .omnivinci import OmniVinci
        return OmniVinci(path)
    from .qwen import QwenOmni
    return QwenOmni(path)
