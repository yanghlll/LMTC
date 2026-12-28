from contextlib import contextmanager

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _rotary(Q, K, C, S, OQ, OK, QH: tl.constexpr, KH: tl.constexpr, D: tl.constexpr, CB: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    batch, head = row // (QH + KH), row % (QH + KH)
    j = tl.arange(0, D)
    half = j % (D // 2)
    axis = tl.where(half < A, 0, tl.where(half < A + B, 1, 2))
    at = (axis * CB + tl.where(CB == 1, 0, batch)) * D + j
    c, s = tl.load(C + at).to(tl.float32), tl.load(S + at).to(tl.float32)
    pair, sign = (j + D // 2) % D, tl.where(j < D // 2, -1.0, 1.0)
    if head < QH:
        base = (batch * QH + head) * D
        a = (tl.load(Q + base + j).to(tl.float32) * c).to(tl.bfloat16).to(tl.float32)
        b = (sign * tl.load(Q + base + pair).to(tl.float32) * s).to(tl.bfloat16).to(tl.float32)
        tl.store(OQ + base + j, a + b)
    else:
        base = (batch * KH + head - QH) * D
        a = (tl.load(K + base + j).to(tl.float32) * c).to(tl.bfloat16).to(tl.float32)
        b = (sign * tl.load(K + base + pair).to(tl.float32) * s).to(tl.bfloat16).to(tl.float32)
        tl.store(OK + base + j, a + b)


@triton.jit
def _add_norm(X, R, W, S, Y, ADD: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    at = tl.program_id(0) * D + j
    x = tl.load(X + at, j < D, 0).to(tl.float32)
    if ADD:
        x = (x + tl.load(R + at, j < D, 0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(S + at, x, j < D)
    z = (x * tl.rsqrt(tl.sum(x * x, 0) / D + EPS)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + at, z * tl.load(W + j, j < D, 0).to(tl.float32), j < D)


@triton.jit
def _silu_mul(X, U, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x, u = tl.load(X + i, i < N, 0).to(tl.float32), tl.load(U + i, i < N, 0).to(tl.float32)
    s = tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[x, 1.0 + libdevice.exp(-x)],
                                  dtype=tl.float32, is_pure=True, pack=1)
    y = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[s.to(tl.bfloat16).to(tl.float32), u],
                                  dtype=tl.float32, is_pure=True, pack=1)
    tl.store(Y + i, y, i < N)


def rotary(q, k, cos, sin, sections):
    q, k, cos, sin = (x.contiguous() for x in (q, k, cos, sin))
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    b, h, d = q.shape
    heads = k.shape[1]
    _rotary[(b * (h + heads),)](q, k, cos, sin, out_q, out_k, h, heads, d, cos.shape[1], *sections[:2],
                                num_warps=4, enable_fp_fusion=False)
    return out_q, out_k


def add_norm(x, residual, norm):
    d, add = x.shape[-1], residual is not None
    total, out = torch.empty_like(x) if add else x, torch.empty_like(x)
    _add_norm[(x.numel() // d,)](x, residual if add else x, norm.weight, total, out, add, d, norm.variance_epsilon,
                                 triton.next_power_of_2(d), num_warps=8, enable_fp_fusion=False)
    return total, out


def silu_mul(x, up):
    out, n = torch.empty_like(x), x.numel()
    _silu_mul[(triton.cdiv(n, 256),)](x, up, out, n, 256, num_warps=4, enable_fp_fusion=False)
    return out


def decode_layer(layer, x, cache, embeddings):
    a, (b, _, _) = layer.self_attn, x.shape
    y = add_norm(x, None, layer.input_layernorm)[1]
    q, k, v = (p(y).view(b, -1, a.head_dim) for p in (a.q_proj, a.k_proj, a.v_proj))
    if embeddings[0].dim() == 3:
        embeddings, sections = [x[None] for x in embeddings], (a.head_dim // 2, 0)
    else:
        sections = a.rope_scaling["mrope_section"]
    q, k = rotary(q, k, *embeddings, sections)
    y = a.o_proj(cache.attend(q, k, v, a.layer_idx).reshape(b, 1, -1))
    x, y = add_norm(y, x, layer.post_attention_layernorm)
    return x + layer.mlp.down_proj(silu_mul(layer.mlp.gate_proj(y), layer.mlp.up_proj(y)))


@contextmanager
def fused_decoding(lm):
    layers, norm = lm.model.layers, lm.model.norm

    def wrap(layer, native):
        def forward(x, past_key_value=None, position_embeddings=None, use_cache=False, **kwargs):
            if x.shape[1] == 1 and hasattr(past_key_value, "attend"):
                x = decode_layer(layer, x, past_key_value, position_embeddings)
                return (x, past_key_value) if use_cache else (x,)
            return native(x, past_key_value=past_key_value, position_embeddings=position_embeddings, use_cache=use_cache, **kwargs)
        return forward

    native_norm = norm.forward
    try:
        for layer in layers:
            layer.forward = wrap(layer, layer.forward)
        norm.forward = lambda x: add_norm(x, None, norm)[1] if x.shape[1] == 1 else native_norm(x)
        yield
    finally:
        for module in (*layers, norm):
            module.__dict__.pop("forward", None)
