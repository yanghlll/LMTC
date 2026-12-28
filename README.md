<h1 align="center">LMTC: KV Cache Quantization for Omni-Modal LLMs</h1>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-257de0"></a>
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-257de0">
  <img alt="PyTorch 2.6" src="https://img.shields.io/badge/pytorch-2.6-f47230">
  <img alt="CUDA 12.4" src="https://img.shields.io/badge/CUDA-12.4-00b894">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-results">Main Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#calibration">Calibration</a>
</p>

## Overview

LMTC compresses the KV cache of omni-modal language models: Keys to at most 3 bits per scalar including metadata, Values to 2-bit codes, with a CUDA decode kernel that attends to the packed cache directly.

- **Omni-modal.** Text, audio and video tokens are grouped by modality, each with its own transform and bit allocation.
- **Real compression.** The packed cache stores the codes, not a BF16 copy: 14.0 GiB becomes 2.6 GiB at 256K context on Qwen2.5-Omni-7B, and decoding runs 2.0× as fast.
- **Ready to run.** Codebooks for Qwen2.5-Omni 3B and 7B and OmniVinci 9B are included; the models are not fine-tuned.

## Main Results

### Accuracy

Accuracy (%) of LMTC on seven benchmarks:

| Model | Daily-Omni | WorldSense | OmniVideoBench | AVUT | Video-MME | OmniBench | MMAU-Pro | Average |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Qwen2.5-Omni-3B | 59.0 | 46.0 | 32.5 | 61.9 | 62.5 | 46.1 | 46.8 | **50.7** |
| Qwen2.5-Omni-7B | 60.5 | 46.8 | 33.6 | 64.8 | 64.8 | 49.6 | 49.9 | **52.8** |
| OmniVinci-9B | 63.1 | 49.6 | 34.7 | 65.1 | 66.2 | 45.9 | 54.7 | **54.2** |

<sub>The OmniVinci row was measured before a small correction: modality labels had been shifted by the two separator tokens between sound and video. The released code and codebook use the corrected labels, so single answers can differ.</sub>

### Speed and Memory

One request at 256K context on an A100 40GB:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/performance-dark.svg">
    <img alt="Decode latency and KV memory at 256K context, BF16 and LMTC" src="assets/performance-light.svg" width="100%">
  </picture>
</p>

<details>
<summary><b>All context lengths</b></summary>

| Model | Context | BF16 latency | LMTC latency | Speedup | BF16 KV | LMTC KV |
|---|--:|--:|--:|--:|--:|--:|
| Qwen2.5-Omni-3B | 16K | 9.9 ms | 9.3 ms | 1.06× | 0.58 GiB | 0.12 GiB |
| Qwen2.5-Omni-3B | 64K | 14.1 ms | 11.6 ms | 1.21× | 2.27 GiB | 0.43 GiB |
| Qwen2.5-Omni-3B | 256K | 33.2 ms | 17.9 ms | 1.86× | 9.02 GiB | 1.70 GiB |
| Qwen2.5-Omni-7B | 16K | 15.8 ms | 15.2 ms | 1.04× | 0.90 GiB | 0.18 GiB |
| Qwen2.5-Omni-7B | 64K | 22.9 ms | 17.3 ms | 1.33× | 3.53 GiB | 0.67 GiB |
| Qwen2.5-Omni-7B | 256K | 52.0 ms | 25.6 ms | 2.03× | 14.03 GiB | 2.64 GiB |
| OmniVinci-9B | 16K | 15.9 ms | 15.3 ms | 1.03× | 0.90 GiB | 0.18 GiB |
| OmniVinci-9B | 64K | 23.0 ms | 17.3 ms | 1.33× | 3.53 GiB | 0.70 GiB |
| OmniVinci-9B | 256K | 52.5 ms | 25.8 ms | 2.04× | 14.03 GiB | 2.77 GiB |

The speedup grows with the input length; at 16K it is only a few percent.

</details>

## Installation

Requirements: Linux, an NVIDIA GPU with FlashAttention-2 support, and a CUDA 12.4 toolkit (`nvcc`).

```bash
conda create -n lmtc python=3.10
conda activate lmtc
pip install torch==2.6.0 torchvision==0.21.0
pip install -r requirements.txt --no-build-isolation
```

OmniVinci needs four more packages and a local copy of its checkpoint, whose own code is loaded with `trust_remote_code`:

```bash
pip install -r requirements-omnivinci.txt
huggingface-cli download nvidia/omnivinci --local-dir checkpoints/OmniVinci-9B
```

Test the installation. The kernel is compiled on first use and cached in `~/.cache/lmtc`; set `LMTC_BUILD_DIR` to change the location.

```bash
python tests/test_packed.py
```

## Quick Start

Run every command from the repository root.

### Ask a question about a video

```bash
python generate.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --codebook codebooks/qwen2.5-omni-7b.pt \
  --video video.mp4 \
  --prompt "What happens in this video?"
```

| Model | `--model` | `--codebook` |
|---|---|---|
| Qwen2.5-Omni-3B | `Qwen/Qwen2.5-Omni-3B` | `codebooks/qwen2.5-omni-3b.pt` |
| Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B` | `codebooks/qwen2.5-omni-7b.pt` |
| OmniVinci-9B | `checkpoints/OmniVinci-9B` | `codebooks/omnivinci-9b.pt` |

`generate.py` uses the packed cache and the CUDA kernel. Add `--dense` for the dense cache, which applies the same quantization and writes the result back as BF16; it shows the accuracy, not the memory or speed.

### Use from Python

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

## Evaluation

### Accuracy

```bash
python evaluate.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --codebook codebooks/qwen2.5-omni-7b.pt \
  --data data --benchmark worldsense \
  --output outputs/worldsense.jsonl
python score.py --benchmark worldsense outputs/worldsense.jsonl
```

| Option | Effect |
|---|---|
| `--benchmark` | `daily_omni`, `worldsense`, `omnivideobench`, `avut`, `videomme`, `omnibench` or `mmau_pro` |
| `--cache dense` | default; quantized Keys and Values are written back as BF16. Used for the table above |
| `--cache packed` | decodes with the packed cache and the CUDA kernel; use a separate output file |
| no `--codebook` | BF16 baseline |
| `--shard i --num-shards n` | splits the videos over several GPUs; `score.py` accepts several files |

All answers are decoded greedily. An interrupted run resumes from its output file. MMAU-Pro is scored by its official scorer:

```bash
python score.py --benchmark mmau_pro \
  --mmau-pro-test data/MMAU-Pro/test.parquet \
  --export outputs/mmau_pro.parquet outputs/mmau_pro.jsonl
```

<details>
<summary><b>Dataset folders</b></summary>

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

</details>

<details>
<summary><b>Details</b></summary>

- OmniVinci reads Daily-Omni, WorldSense, OmniVideoBench and MMAU-Pro with its own media loader, and AVUT, Video-MME and OmniBench with the same decoded frames and audio as Qwen2.5-Omni.
- With `--cache packed`, the media prefix is computed once per video in BF16 and encoded again for every question. This is not a memory or speed measurement; `benchmark.py` is.
- Both caches hold the same codes up to rounding ties, but they compute attention at different precision, so long greedy generations can diverge.

</details>

### Speed and memory

```bash
python benchmark.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --codebook codebooks/qwen2.5-omni-7b.pt \
  --video video.mp4
```

The baseline is BF16 with FlashAttention-2. Contexts longer than the video are built by repeating its media tokens at shifted positions.

## Calibration

The codebooks in `codebooks/` hold the bit allocation, Key means and transforms of every layer, KV head and modality, and the protected tokens. They do not contain the model weights. To rebuild one, download [Daily-Omni](https://github.com/Lliar-liar/Daily-Omni) first; the calibration videos are not part of this repository.

```bash
python calibrate.py \
  --model Qwen/Qwen2.5-Omni-7B \
  --daily-omni data/Daily-Omni \
  --output outputs/qwen2.5-omni-7b.pt
```

The same command calibrates OmniVinci with `--model checkpoints/OmniVinci-9B`. Leading text tokens whose hidden-state norm exceeds ten times the median stay in BF16; they are detected here and stored in the codebook.

<details>
<summary><b>Repository layout</b></summary>

| Path | Content |
|---|---|
| `lmtc/codec.py` | grouping, Key and Value quantization |
| `lmtc/stats.py` | codebook construction: Key metric, fast/slow split, transforms, bit allocation |
| `lmtc/cache.py` | dense quantize-dequantize cache |
| `lmtc/packed.py`, `lmtc/csrc/lmtc.cu` | packed cache, encoder and decode kernel |
| `lmtc/decode.py` | fused single-token decoding path shared by LMTC and the BF16 baseline |
| `codebooks/` | LMTC codebooks of the three models |
| `calibrate.py` | rebuilds a codebook |
| `evaluation/` | the seven benchmarks: loaders, prompts, media processing, answer parsers |

</details>

## Acknowledgement

This project builds on [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni), [OmniVinci](https://github.com/NVlabs/OmniVinci) and [FlashAttention](https://github.com/Dao-AILab/flash-attention). We thank the authors, and the authors of the seven benchmarks.

## License

The code and the codebooks are released under the [MIT License](LICENSE). The models and datasets keep their own licenses.
