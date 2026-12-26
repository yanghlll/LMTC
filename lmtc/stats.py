import numpy as np
import torch

from .codec import D, G, HALF, MODALITIES

W0, L_MAX, TAU, BUDGET = 128, 262144, 0.1, 3.0
RANGE = 4.1
STEPS = ((0, 2, 2 + 32 / G), (2, 3, 1.0), (3, 4, 1.0))


def inverse_frequencies(theta):
    return theta ** (-np.arange(0, D, 2) / D)


def coherence(inv, n=4096):
    d = np.exp(np.linspace(np.log(W0), np.log(L_MAX), n))
    minus, plus = inv[:, None, None] - inv[None, :, None], inv[:, None, None] + inv[None, :, None]
    return np.exp(1j * minus * d).mean(-1), np.exp(1j * plus * d).mean(-1)


def average_metric(S, minus, plus):
    p, q, r, s = S[:HALF, :HALF], S[:HALF, HALF:], S[HALF:, :HALF], S[HALF:, HALF:]
    u = ((p + s) / 2 + 1j * (r - q) / 2) * minus
    v = ((p - s) / 2 + 1j * (q + r) / 2) * plus
    return np.block([[u.real + v.real, v.imag - u.imag], [u.imag + v.imag, u.real - v.real]])


def weight_metric(W, b, gamma, heads):
    S = np.zeros((heads, D, D))
    R = len(W) // D // heads
    for q in range(R * heads):
        w, c = W[q * D:(q + 1) * D], b[q * D:(q + 1) * D]
        S[q // R] += (w * gamma ** 2) @ w.T + np.outer(c, c)
    return S / R


def square_root(M):
    w, V = np.linalg.eigh(M)
    w = np.maximum(w, 0) + 1e-6 * w.max()
    return (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T


def allocate(energy, budget):
    r = RANGE ** 2 / 12
    distortion = {0: 1.0, 2: r / 9, 3: r / 49, 4: r / 225}
    n = len(energy)
    gain = np.concatenate([energy * (distortion[a] - distortion[b]) / c for a, b, c in STEPS])
    bits, used = np.zeros(n, int), 0.0
    for o in np.argsort(-gain, kind="stable"):
        a, b, cost = STEPS[o // n]
        if gain[o] <= 0:
            break
        if bits[o % n] == a and used + cost <= budget + 1e-9:
            bits[o % n], used = b, used + cost
    return bits


def build_codebook(metrics, keys, theta, protect, repeat):
    layers, heads = len(metrics), len(metrics[0])
    inv = inverse_frequencies(theta)
    minus, plus = coherence(inv)
    slow_pair = np.abs(np.diag(plus)) > TAU
    fast, slow = np.flatnonzero(~slow_pair), np.flatnonzero(slow_pair)
    fi, si = np.r_[fast, fast + HALF], np.r_[slow, slow + HALF]
    shape = (layers, heads, len(MODALITIES))
    mu, bits = np.zeros(shape + (D,)), np.zeros(shape + (D,), np.int64)
    F, P = np.zeros(shape + (len(si), len(si))), np.zeros(shape + (len(si), len(si)))
    for l in range(layers):
        for h in range(heads):
            M = average_metric(metrics[l][h], minus, plus)
            A, A_inv = square_root(M[np.ix_(si, si)])
            for m in range(len(MODALITIES)):
                K = keys[l][m][:, h]
                C = np.cov(K.T, bias=True)
                var = np.diag(C)
                W = A @ C[np.ix_(si, si)] @ A
                U = np.linalg.eigh(W)[1][:, ::-1]
                energy = np.r_[np.diag(M)[fi] * np.tile((var[fast] + var[fast + HALF]) / 2, 2), np.diag(U.T @ W @ U)]
                mu[l, h, m] = K.mean(0)
                bits[l, h, m] = allocate(np.maximum(energy, 0), BUDGET * D)
                F[l, h, m], P[l, h, m] = U.T @ A, A_inv @ U
    config = dict(theta=theta, protected_tokens=list(protect), repeat=repeat, budget=BUDGET, w0=W0, l_max=L_MAX, tau=TAU)
    arrays = dict(fast=fi, slow=si, inv_freq=inv, mu=mu, bits=bits, F=F, P=P)
    return dict(config=config, **{k: torch.from_numpy(v) for k, v in arrays.items()})
