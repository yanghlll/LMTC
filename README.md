# LMTC

LMTC compresses the KV cache of omni-modal language models: Keys to at most 3 bits per scalar including metadata, Values to 2-bit codes, with a CUDA decode kernel that attends to the packed cache directly.

This repository contains the codec, the calibration, the packed cache and kernel, and the accuracy evaluation for Qwen2.5-Omni 3B and 7B and OmniVinci 9B.

## Quick start

Install the environment as described under [Installation](#installation), then ask a question about your own video. The codebooks are in the repository; no calibration or dataset is needed.

```bash
python generate.py --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen2.5-omni-7b.pt --video video.mp4 --prompt "What happens in this video?"
```

| Model | `--model` | `--codebook` |
|---|---|---|
| Qwen2.5-Omni-3B | `Qwen/Qwen2.5-Omni-3B` | `codebooks/qwen2.5-omni-3b.pt` |
| Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B` | `codebooks/qwen2.5-omni-7b.pt` |
| OmniVinci-9B | `checkpoints/OmniVinci-9B` | `codebooks/omnivinci-9b.pt` |

`generate.py` uses the packed cache and the CUDA kernel, which save memory and speed up decoding on long inputs. The dense cache applies the same quantization and writes the result back as BF16: it shows the accuracy, not the memory or speed. `--dense` selects it.

## Use from Python

Run from the repository root:

```python
from evaluation.model import load_model
from generate import generate_packed
from lmtc.packed import PackedCodebook

model = load_model("Qwen/Qwen2.5-Omni-7B")
codebook = PackedCodebook("codebooks/qwen2.5-omni-7b.pt")
print(generate_packed(model, codebook, "video.mp4", "What happens in this video?", max_new_tokens=128))
```

`generate_dense` with `lmtc.Codebook` does the same with the dense cache. `LMTCCache` can also be attached to your own generation loop around a Transformers `DynamicCache`, with batch size 1:

```python
from lmtc import Codebook, LMTCCache

codebook = Codebook("codebooks/qwen2.5-omni-7b.pt")
lmtc = LMTCCache(codebook, labels, positions)
lmtc.process(past_key_values)
```

`labels` holds one integer per prefilled token: 0 text, 1 audio, 2 image or video. `positions` holds its temporal, height and width RoPE positions, shape `(tokens, 3)`; repeat the position three times for a model with 1-D RoPE. Call `process` once after the prefill and once after every later forward pass. A codebook only fits the model it was built for.

## Layout

| Path | Content |
|---|---|
| `lmtc/codec.py` | grouping, Key and Value quantization |
| `lmtc/stats.py` | codebook construction: Key metric, fast/slow split, transforms, bit allocation |
| `lmtc/cache.py` | dense quantize-dequantize cache, used for accuracy |
| `lmtc/packed.py`, `lmtc/csrc/lmtc.cu` | packed cache, encoder and decode kernel, used for speed and memory |
| `lmtc/decode.py` | fused single-token decoding path shared by LMTC and the BF16 baseline |
| `codebooks/` | LMTC weights of the three models |
| `calibrate.py` | rebuilds a codebook |
| `evaluation/` | the seven benchmarks: loaders, prompts, media processing, answer parsers |

## Installation

Run every command from the repository root. Linux, an NVIDIA GPU with FlashAttention-2 support, Python 3.10 and a CUDA 12.4 toolkit (`nvcc`) are needed. Install PyTorch first, because `flash-attn` builds against it.

```bash
pip install torch==2.6.0 torchvision==0.21.0
pip install -r requirements.txt --no-build-isolation
python tests/test_packed.py
```

OmniVinci needs four more packages and a local copy of its checkpoint, whose own code is loaded with `trust_remote_code`:

```bash
pip install -r requirements-omnivinci.txt
huggingface-cli download nvidia/omnivinci --local-dir checkpoints/OmniVinci-9B
```

The kernel is compiled on first use and cached in `~/.cache/lmtc`; set `LMTC_BUILD_DIR` to change the location.

## Codebooks

The LMTC weights of all three models are included, so calibration is optional:

| Model | Codebook |
|---|---|
| Qwen2.5-Omni-3B | `codebooks/qwen2.5-omni-3b.pt` |
| Qwen2.5-Omni-7B | `codebooks/qwen2.5-omni-7b.pt` |
| OmniVinci-9B | `codebooks/omnivinci-9b.pt` |

Each file holds the bit allocation, Key means and transforms of every layer, KV head and modality, and the protected tokens. The model weights are not included.

## Calibration

`calibrate.py` rebuilds a codebook. The calibration videos are not part of this repository; download [Daily-Omni](https://github.com/Lliar-liar/Daily-Omni) first.

```bash
python calibrate.py --model Qwen/Qwen2.5-Omni-7B --daily-omni data/Daily-Omni --output outputs/qwen2.5-omni-7b.pt
```

The same command calibrates OmniVinci with `--model checkpoints/OmniVinci-9B`. Calibration runs four Daily-Omni clips and prompts the model with one question of each, without its answer. Those clips and questions also belong to the Daily-Omni evaluation set; change `CLIPS` in `calibrate.py` to calibrate on other videos. Leading text tokens whose hidden-state norm exceeds ten times the median stay in BF16; they are detected here and stored in the codebook.

## Data

```
data/
  Daily-Omni/       qa.json, Videos/<id>/<id>_video.mp4, Videos/<id>/<id>_audio.wav
  WorldSense/       worldsense_qa.json, videos/
  OmniVideoBench/   data.parquet, videos/
  AVUT/             AV_Human_data.json, videos/
  Video-MME/        videomme/test-00000-of-00001.parquet, data/
  OmniBench/        data/train-*.parquet
  MMAU-Pro/         test.parquet, data/
```

## Accuracy

```bash
python evaluate.py --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen2.5-omni-7b.pt --data data --benchmark worldsense --output outputs/worldsense.jsonl
python score.py --benchmark worldsense outputs/worldsense.jsonl
```

Benchmarks: `daily_omni`, `worldsense`, `omnivideobench`, `avut`, `videomme`, `omnibench`, `mmau_pro`. Omit `--codebook` for the BF16 baseline. `--shard i --num-shards n` splits the videos over several GPUs; `score.py` accepts several files. An interrupted run resumes from its output file.

`--cache` selects how LMTC runs, for all three models:

| `--cache` | What runs |
|---|---|
| `dense` (default) | Keys and Values are quantized and written back as BF16; attention is FlashAttention-2 or SDPA |
| `packed` | the bit-packed cache, read by the CUDA kernel one token at a time |

```bash
python evaluate.py --cache packed --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen2.5-omni-7b.pt --data data --benchmark worldsense --output outputs/worldsense_packed.jsonl
```

Use a separate output file for each. The media prefix is computed once per video in BF16 and encoded again for every question, so `packed` evaluation is not a memory or speed measurement; `benchmark.py` is.

OmniVinci reads Daily-Omni, WorldSense, OmniVideoBench and MMAU-Pro with its own media loader, and AVUT, Video-MME and OmniBench with the same decoded frames and audio as Qwen2.5-Omni.

All answers are decoded greedily. MMAU-Pro is scored by its official scorer:

```bash
python score.py --benchmark mmau_pro --mmau-pro-test data/MMAU-Pro/test.parquet --export outputs/mmau_pro.parquet outputs/mmau_pro.jsonl
```

| LMTC | Daily-Omni | WorldSense | OmniVideoBench | AVUT | Video-MME | OmniBench | MMAU-Pro |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B | 59.0 | 46.0 | 32.5 | 61.9 | 62.5 | 46.1 | 46.8 |
| Qwen2.5-Omni-7B | 60.5 | 46.8 | 33.6 | 64.8 | 64.8 | 49.6 | 49.9 |
| OmniVinci-9B | 63.1 | 49.6 | 34.7 | 65.1 | 66.2 | 45.9 | 54.7 |

The OmniVinci row was measured before a small correction: modality labels had been shifted by the two separator tokens between sound and video. The released code and codebook use the corrected labels, so single answers can differ.

## Speed and memory

```bash
python benchmark.py --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen2.5-omni-7b.pt --video video.mp4
```

`benchmark.py` reports decode latency, throughput and KV memory for LMTC and for BF16 with FlashAttention-2. Contexts longer than the video are built by repeating its media tokens at shifted positions.

The accuracy table is measured with the dense cache. Both caches hold the same codes up to rounding ties, but they compute attention at different precision, so long greedy generations can diverge.

## License

The code and the codebooks are released under the [MIT License](LICENSE). The models and datasets keep their own licenses.
