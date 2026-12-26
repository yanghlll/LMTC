# LMTC

LMTC compresses the KV cache of omni-modal language models: Keys to at most 3 bits per scalar including metadata, Values to 2-bit codes, with a CUDA decode kernel that attends to the packed cache directly.

This repository contains the codec, the calibration, the packed cache and kernel, and the accuracy evaluation for Qwen2.5-Omni 3B and 7B.

## Layout

| Path | Content |
|---|---|
| `lmtc/codec.py` | grouping, Key and Value quantization |
| `lmtc/stats.py` | codebook construction: Key metric, fast/slow split, transforms, bit allocation |
| `lmtc/cache.py` | dense quantize-dequantize cache, used for accuracy |
| `lmtc/packed.py`, `lmtc/csrc/lmtc.cu` | packed cache, encoder and decode kernel, used for speed and memory |
| `lmtc/decode.py` | fused single-token decoding path shared by LMTC and the BF16 baseline |
| `evaluation/` | the seven benchmarks: loaders, prompts, media processing, answer parsers |

## Installation

Linux, an NVIDIA GPU with FlashAttention-2 support, Python 3.10 and a CUDA 12.4 toolkit (`nvcc`) are needed. Install PyTorch first, because `flash-attn` builds against it.

```bash
pip install torch==2.6.0 torchvision==0.21.0
pip install -r requirements.txt --no-build-isolation
python tests/test_packed.py
```

The kernel is compiled on first use and cached in `~/.cache/lmtc`; set `LMTC_BUILD_DIR` to change the location.

## Calibration

```bash
python calibrate.py --model Qwen/Qwen2.5-Omni-7B --daily-omni data/Daily-Omni --output codebooks/qwen7b.pt
```

Calibration runs four Daily-Omni clips. Those clips also belong to the Daily-Omni evaluation set; change `CLIPS` in `calibrate.py` to calibrate on other videos. Leading text tokens whose hidden-state norm exceeds ten times the median stay in BF16; they are detected here and stored in the codebook.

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
python evaluate.py --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen7b.pt --data data --benchmark worldsense --output outputs/worldsense.jsonl
python score.py --benchmark worldsense outputs/worldsense.jsonl
```

Benchmarks: `daily_omni`, `worldsense`, `omnivideobench`, `avut`, `videomme`, `omnibench`, `mmau_pro`. Omit `--codebook` for the BF16 baseline. `--shard i --num-shards n` splits the videos over several GPUs; `score.py` accepts several files. An interrupted run resumes from its output file.

All answers are decoded greedily. MMAU-Pro is scored by its official scorer:

```bash
python score.py --benchmark mmau_pro --mmau-pro-test data/MMAU-Pro/test.parquet --export outputs/mmau_pro.parquet outputs/mmau_pro.jsonl
```

| LMTC | Daily-Omni | WorldSense | OmniVideoBench | AVUT | Video-MME | OmniBench | MMAU-Pro |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B | 59.0 | 46.0 | 32.5 | 61.9 | 62.5 | 46.1 | 46.8 |
| Qwen2.5-Omni-7B | 60.5 | 46.8 | 33.6 | 64.8 | 64.8 | 49.6 | 49.9 |

## Packed cache

```bash
python generate.py --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen7b.pt --video video.mp4
python benchmark.py --model Qwen/Qwen2.5-Omni-7B --codebook codebooks/qwen7b.pt --video video.mp4
```

`benchmark.py` reports decode latency, throughput and KV memory for LMTC and for BF16 with FlashAttention-2. Contexts longer than the video are built by repeating its media tokens at shifted positions.

Accuracy is measured with the dense cache. Both caches hold the same codes up to rounding ties, but they compute attention at different precision, so long greedy generations can diverge.
