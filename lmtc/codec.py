import numpy as np
import torch

D, HALF, G = 128, 64, 32
SEG_GROUPS, SPAN_MAX, RESIDUAL = 8, 255, 128
TEXT, AUDIO, VIDEO = 0, 1, 2
MODALITIES = ("text", "audio", "video")
SECTIONS = np.repeat([0, 1, 2], [16, 24, 24])


def bf16(x):
    return x.to(torch.bfloat16).to(x.dtype)


def cos_sin(pos, inv, dtype=torch.float64):
    a = pos[..., torch.as_tensor(SECTIONS, device=pos.device)].double() * inv
    return torch.cos(a).to(dtype), torch.sin(a).to(dtype)


def rotate(x, cs):
    c, s = cs
    a, b = x[..., :HALF], x[..., HALF:]
    return torch.cat([a * c - b * s, a * s + b * c], -1)


class Codebook:
    def __init__(self, path, device="cuda", dtype=torch.float32):
        st = torch.load(path, map_location="cpu", weights_only=True)
        self.config, self.dtype = st["config"], dtype
        self.fast, self.slow, self.bits = (st[k].long().to(device) for k in ("fast", "slow", "bits"))
        self.inv = st["inv_freq"].double().to(device)
        self.mu, self.F, self.P = (st[k].to(device, dtype) for k in ("mu", "F", "P"))
        self.layers, self.heads = self.mu.shape[:2]
        self.protect = tuple(self.config["protected_tokens"])


def plan(labels, pos, residual=RESIDUAL, protect=()):
    T = len(labels)
    committed = np.arange(T) < T - residual
    committed[[p for p in protect if p < T]] = False
    keep = ~committed
    groups, segments = [], []
    for m in range(3):
        ix = np.flatnonzero(committed & (labels == m))
        n = len(ix) // G
        grp = ix[:n * G].reshape(n, G)
        keep[ix[n * G:]] = True
        if n:
            wide = np.ptp(pos[grp], axis=1).max(1) > SPAN_MAX
            keep[grp[wide].ravel()] = True
            grp = grp[~wide]
        groups.append(grp)
        lo, hi = pos[grp].min(1), pos[grp].max(1)
        g = 0
        while g < len(grp):
            a, b, k = lo[g], hi[g], 1
            while k < SEG_GROUPS and g + k < len(grp):
                na, nb = np.minimum(a, lo[g + k]), np.maximum(b, hi[g + k])
                if (nb - na).max() > SPAN_MAX:
                    break
                a, b, k = na, nb, k + 1
            segments.append(dict(m=m, start=g, count=k, ref=a, hi=b))
            g += k
    return groups, segments, np.flatnonzero(keep)


def value_phase(pos, labels):
    phase = np.zeros(len(labels), np.int64)
    video = labels == VIDEO
    if video.any():
        frame = np.unique(pos[video, 0], return_inverse=True)[1]
        phase[video] = np.where((frame + pos[video, 1] + pos[video, 2]) % 2 == 0, -1, 1)
    return phase


def minmax(x, dim, levels):
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    scale, zero = bf16((hi - lo) / levels), bf16(lo)
    return torch.where(scale > 0, scale, torch.ones_like(scale)), zero


def quantize_keys(cb, layer, m, K, pos, ref):
    H, n = K.shape[:2]
    dt, nf = cb.dtype, len(cb.fast)
    K = K.to(dt)
    mu = cb.mu[layer, :, m][:, None, None].expand(H, n, G, D)
    c, s = cos_sin(ref, cb.inv, dt)
    mean = rotate(mu, cos_sin(pos, cb.inv, dt))
    slow = (rotate(K, (c, -s)) - rotate(mu, cos_sin(pos - ref, cb.inv, dt)))[..., cb.slow]
    z = torch.cat([(K - mean)[..., cb.fast], torch.einsum("hngs,hjs->hngj", slow, cb.F[layer, :, m])], -1)
    bits = cb.bits[layer, :, m][:, None, None]
    levels = ((1 << bits) - 1).to(dt)
    scale, zero = minmax(z, 2, levels.clamp(min=1))
    code = torch.minimum(torch.round((z - zero) / scale).clamp(min=0), levels)
    z = torch.where(bits > 0, zero + scale * code, torch.zeros_like(z))
    mean[..., cb.fast] += z[..., :nf]
    local = torch.zeros_like(mean)
    local[..., cb.slow] = torch.einsum("hngj,hsj->hngs", z[..., nf:], cb.P[layer, :, m])
    return mean + rotate(local, (c, s))


def quantize_values(V, phase):
    H, n = V.shape[:2]
    x = V.float().view(H, n, G, 4, 32)
    scale, zero = minmax(x, -1, 3)
    p = 0.25 * phase.float()[None, :, :, None, None]
    return (zero + scale * (p + torch.round((x - zero) / scale - p).clamp(0, 3))).view(H, n, G, D)
