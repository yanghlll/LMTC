import math

import av
import cv2
import librosa
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

RATE = 16000
UNIT = 28 * 28


def smart_resize(height, width, min_pixels, max_pixels, factor=28):
    h, w = (max(factor, round(x / factor) * factor) for x in (height, width))
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = (max(factor, math.floor(x / beta / factor) * factor) for x in (height, width))
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = (math.ceil(x * beta / factor) * factor for x in (height, width))
    return h, w


def sample(total, native_fps, fps=2.0):
    n = min(768, max(4, int(total / native_fps * fps)), total)
    return torch.linspace(0, total - 1, n - n % 2).round().long()


def decode(path):
    with av.open(path, metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        try:
            yield from container.decode(video=0)
        except av.error.FFmpegError:
            pass


def read_frames_sequentially(path):
    with av.open(path, metadata_errors="ignore") as container:
        native_fps = float(container.streams.video[0].average_rate)
    last = {frame.pts: i for i, frame in enumerate(decode(path))}
    order = [last[pts] for pts in sorted(last) if pts >= 0]
    chosen = [order[i] for i in sample(len(order), native_fps).tolist()]
    wanted = set(chosen)
    frames = {i: frame.to_rgb().to_ndarray() for i, frame in enumerate(decode(path)) if i in wanted}
    return np.stack([frames[i] for i in chosen]), len(order), native_fps


def read_video(path, max_patches, total_patches, threads):
    try:
        import decord
        reader = decord.VideoReader(path, num_threads=threads)
        total, native_fps = len(reader), reader.get_avg_fps()
        frames = reader.get_batch(sample(total, native_fps).tolist()).asnumpy()
    except Exception:
        frames, total, native_fps = read_frames_sequentially(path)
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
    low = 128 * UNIT
    high = max(min(max_patches * UNIT, total_patches * UNIT / len(frames) * 2), int(low * 1.05))
    size = smart_resize(*frames.shape[-2:], low, high)
    frames = resize(frames, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True).float()
    return frames, [i / native_fps for i in sample(total, native_fps).tolist()], total / native_fps


def read_clip(path, seconds=30.0):
    import decord
    reader = decord.VideoReader(path, num_threads=1)
    native_fps = reader.get_avg_fps()
    stop = min(len(reader), int(seconds * native_fps))
    index = np.arange(0, stop, max(1, round(native_fps / 2)))
    index = index[:len(index) // 2 * 2]
    frames = reader.get_batch(index).asnumpy()
    size = smart_resize(*frames.shape[1:3], 128 * UNIT, 128 * UNIT)
    h, w = smart_resize(*size, 128 * UNIT, 768 * UNIT)
    if frames.shape[1:3] != (h, w):
        frames = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames])
    duration = stop / native_fps
    return frames, read_audio(path, duration), len(index) / duration


def has_audio(path):
    with av.open(path) as container:
        return bool(container.streams.audio)


def read_audio(path, duration=None):
    return librosa.load(path, sr=RATE, mono=True, duration=duration)[0]


def read_audio_polyphase(path):
    import soundfile
    from scipy.signal import resample_poly
    wav, rate = soundfile.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if rate != RATE:
        g = math.gcd(int(rate), RATE)
        wav = resample_poly(wav, RATE // g, int(rate) // g)
    return np.asarray(wav, dtype=np.float32)


def read_image(path):
    image = Image.open(path)
    if image.mode == "RGBA":
        canvas = Image.new("RGB", image.size, (255, 255, 255))
        canvas.paste(image, mask=image.split()[3])
        image = canvas
    image = image.convert("RGB")
    h, w = smart_resize(image.height, image.width, 4 * UNIT, 16384 * UNIT)
    return image.resize((w, h))
