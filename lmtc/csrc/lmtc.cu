#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int D = 128, HALF = 64, R = LMTC_R, KVS = LMTC_KVS, NKV = 1 << KVS, NQ = R * NKV, NSLOW = 74, NFAST = 54;
constexpr float SCALE = 0.08838834764831845f;
constexpr unsigned MAGIC = 0x43004300u;
constexpr int SEGW = 16;

struct LayerArgs {
    int* kar[3]; long long kbs[3];
    int khoff[3][NKV]; int kstride[3][NKV];
    int* var[3]; long long vbs[3]; int vcap[3];
    const unsigned* tok[3];
    const int* slot;
    const int* kact;
    const float* mu;
    const float* fact;
    const float4* pfrag;
    const int* slowmap;
    const int* nslow;
    __nv_bfloat16* kt; __nv_bfloat16* vt;
    int tcap;
};

struct SegArgs {
    const int* seg;
    const float2* segcs;
    const float2* trig;
    const uint4* tfrag;
    const int* step;
    const int* new_slot;
    int nseg_cap, nsplit, spb, gsplit;
    const int* live;
    const int* live_off;
    int tailc;
};

struct CommitArgs {
    const int* commit_at;
    const int* ev;
    const int* ev_slots;
    const float2* ev_cs;
};

__constant__ int c_slow[NSLOW];

__constant__ int c_fastinv[D];
__constant__ int c_slowinv[D];

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&v);
}
__device__ __forceinline__ float bf16lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(unsigned w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ unsigned bf16bits(float x) { return (unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void mma(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                    unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int AW = 4;
constexpr int REC = 384;
constexpr int GW = 2 * REC + 32;

struct SmemA {
    float qs[8][D];
    int lt[8][4][32];
    float qcl[8][4][32];
    int slot[D];
    float mu[AW][D];
    float2 cs[HALF];
    __nv_bfloat16 qb[R][D];
    float wm[AW][8], wl[AW][8], wb[AW][8][4];
    int last;

};
constexpr size_t STAGE_BYTES = sizeof(int) * AW * 2 * GW;
static_assert(STAGE_BYTES >= sizeof(float) * AW * 8 * D, "combine buffer aliases the stage");

struct AttnArgs {
    const __nv_bfloat16* q;
    const __nv_bfloat16* knew; const __nv_bfloat16* vnew;
    __nv_bfloat16* out;
    float* part; float* lse;
    int* counter;
    int tabw;
    CommitArgs ca;

};

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void stage_group(int* dst, const int* krec, const int* vrec, const unsigned* tok, int lane) {
    #pragma unroll
    for (int i = lane; i < REC / 4; i += 32) { cp16(dst + 4 * i, krec + 4 * i); cp16(dst + REC + 4 * i, vrec + 4 * i); }
    if (lane < 8) cp16(dst + 2 * REC + 4 * lane, tok + 4 * lane);
}

struct WS {
    float m, l, vb[4], o[8][4];
};

__device__ __forceinline__ void ws_init(WS& st) {
    st.m = -INFINITY; st.l = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) st.vb[i] = 0.f;
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) st.o[mt][0] = st.o[mt][1] = st.o[mt][2] = st.o[mt][3] = 0.f;
}

__device__ __forceinline__ void online(WS& st, float (&sc)[4][2], float (&p)[4][2], int q) {
    float mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fmaxf(sc[i][0], sc[i][1]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float mnew = fmaxf(st.m, mx);
    const float alpha = (st.m == -INFINITY) ? 0.f : __expf(st.m - mnew);
    st.m = mnew;
    float ps = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) { p[i][j] = sc[i][j] == -INFINITY ? 0.f : __expf(sc[i][j] - mnew); ps += p[i][j]; }
    ps += __shfl_xor_sync(0xffffffffu, ps, 1); ps += __shfl_xor_sync(0xffffffffu, ps, 2);
    st.l = st.l * alpha + ps;
    const float a0 = __shfl_sync(0xffffffffu, alpha, 8 * q), a1 = __shfl_sync(0xffffffffu, alpha, 8 * q + 4);
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) { st.o[mt][0] *= a0; st.o[mt][1] *= a1; st.o[mt][2] *= a0; st.o[mt][3] *= a1; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) st.vb[i] *= alpha;
}

__device__ __forceinline__ void score_group(const SmemA& s, const float* tab, int tabw, int o1, int o2, WS& st,
                                         const int* krec, int K, bool is1d, int lane) {
    const int* vrec = krec + REC;
    const unsigned* tmeta = reinterpret_cast<const unsigned*>(krec + 2 * REC);
    const int g = lane >> 2, q = lane & 3;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float zb = 0.f, ws = 0.f;
    const int* meta = krec + REC - K;
    const int ks = (K + 15) >> 4;
    for (int kk = 0; kk < ks; ++kk) {
        unsigned code[4][4]; float w[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c = kk * 16 + 2 * q + (e & 1) + ((e >> 1) << 3);
            const int lt = s.lt[kk][e][lane];
            if (lt) {
                const int w0 = lt & 1023, bo = (lt >> 10) & 31, b = lt >> 16;
                const unsigned ch = __funnelshift_r((unsigned)krec[w0], (unsigned)krec[w0 + 1], bo);
                const unsigned mask = (1u << b) - 1u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) code[e][i] = (ch >> (b * i)) & mask;
                const unsigned mw = (unsigned)meta[c];
                const float qv = s.qcl[kk][e][lane];
                w[e] = qv * bf16lo(mw); zb = fmaf(qv, bf16hi(mw), zb);
            } else {
                w[e] = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) code[e][i] = 0u;
            }
        }
        const unsigned a0 = pack_bf16(w[0], w[1]), a2 = pack_bf16(w[2], w[3]);
        ws += bf16lo(a0) + bf16hi(a0) + bf16lo(a2) + bf16hi(a2);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            mma(acc[i], a0, 0u, a2, 0u, MAGIC | code[0][i] | (code[1][i] << 16), MAGIC | code[2][i] | (code[3][i] << 16));
    }
    zb += __shfl_xor_sync(0xffffffffu, zb, 1); zb += __shfl_xor_sync(0xffffffffu, zb, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1); ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    const float base = zb - 128.f * ws;
    const float* tg = tab + g * tabw;
    float sc[4][2]; unsigned tm[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned x = tmeta[8 * i + 2 * q + j]; tm[i][j] = x;
            float mean = tg[x & 255];
            if (!is1d) mean += tg[o1 + ((x >> 8) & 255)] + tg[o2 + ((x >> 16) & 255)];
            sc[i][j] = (acc[i][j] + base + mean) * SCALE;
        }
    float p[4][2];
    online(st, sc, p, q);
    const int* vmeta = vrec + 256;
    unsigned bfr[4][2][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = 8 * i + 2 * q + j;
            const unsigned pc = (tm[i][j] >> 24) & 3u;
            const float ph = pc == 1u ? -0.25f : (pc == 2u ? 0.25f : 0.f);
            const int4 mv = *reinterpret_cast<const int4*>(vmeta + 4 * t);
            const unsigned mw[4] = {(unsigned)mv.x, (unsigned)mv.y, (unsigned)mv.z, (unsigned)mv.w};
            #pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                const float sv = bf16lo(mw[cg]), bv = bf16hi(mw[cg]);
                const unsigned bits = bf16bits(p[i][j] * sv);
                st.vb[cg] += p[i][j] * fmaf(sv, ph, bv) - 128.f * __uint_as_float(bits << 16);
                if (j == 0) bfr[cg][i >> 1][i & 1] = bits; else bfr[cg][i >> 1][i & 1] |= bits << 16;
            }
        }
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const unsigned wv = (unsigned)vrec[(mt * 8 + g) * 4 + q];
        const int cg = mt >> 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            mma(st.o[mt], MAGIC | ((wv >> (8 * kk)) & 0x00030003u), MAGIC | ((wv >> (8 * kk + 4)) & 0x00030003u),
                MAGIC | ((wv >> (8 * kk + 2)) & 0x00030003u), MAGIC | ((wv >> (8 * kk + 6)) & 0x00030003u),
                bfr[cg][kk][0], bfr[cg][kk][1]);
    }
}

__device__ __forceinline__ void split_bf16(float x, unsigned short& hi, unsigned short& lo) {
    const __nv_bfloat16 h = __float2bfloat16_rn(x);
    hi = __bfloat16_as_ushort(h); lo = __bfloat16_as_ushort(__float2bfloat16_rn(x - __bfloat162float(h)));
}

template <int NP>
__device__ __forceinline__ void tab_pairs(const SmemA& s, const float2* tr, int j0, float (&v)[8]) {
    float2 t[NP];
    #pragma unroll
    for (int u = 0; u < NP; ++u) t[u] = __ldg(tr + j0 + u);
    #pragma unroll
    for (int u = 0; u < NP; ++u)
        #pragma unroll
        for (int g = 0; g < 8; ++g) v[g] = fmaf(s.qs[g][j0 + u], t[u].x, fmaf(s.qs[g][j0 + u + HALF], t[u].y, v[g]));
}

__device__ __noinline__ void prepare_segment(SmemA& s, float* tab, int tabw, const LayerArgs& la, const __nv_bfloat16* qg,
                                     int h, int m, bool is1d, const int* sp, int& o1, int& o2,
                                     const float2* trig, const uint4* tfrag) {
    const int tid = threadIdx.x, NT = 32 * AW, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < 8 * HALF; i += NT) {
        const int g = i >> 6, j = i & 63;
        float a = 0.f, b = 0.f;
        if (g < R) { a = __bfloat162float(s.qb[g][j]); b = __bfloat162float(s.qb[g][j + HALF]); }
        const float2 c = s.cs[j];
        s.qs[g][j] = a * c.x + b * c.y; s.qs[g][j + HALF] = -a * c.y + b * c.x;
    }
    const int K = la.kact[h * 3 + m];
    for (int i = tid; i < 8 * 4 * 32; i += NT) {
        const int kk = i >> 7, e = (i >> 5) & 3, ln = i & 31, g = ln >> 2, q = ln & 3;
        const int c = kk * 16 + 2 * q + (e & 1) + ((e >> 1) << 3);
        int v = 0; float w = 0.f;
        if (c < K) {
            const int sl = s.slot[c], b = sl & 15, woff = sl >> 16, bit = 4 * b * g;
            v = (woff + (bit >> 5)) | ((bit & 31) << 10) | (b << 16);
            if (!((sl >> 4) & 1) && g < R) w = __bfloat162float(s.qb[g][(sl >> 8) & 127]);
        }
        s.lt[kk][e][ln] = v; s.qcl[kk][e][ln] = w;
    }
    __syncthreads();
    {
        const int g = lane >> 2, q = lane & 3;
        const uint4* pf = reinterpret_cast<const uint4*>(la.pfrag) + (size_t)(h * 3 + m) * 5 * 14 * 32;
        const int* smap = la.slowmap + (h * 3 + m) * D;
        const int ns = la.nslow[h * 3 + m], ntiles = (ns + 7) >> 3;
        unsigned ah[5][2], al[5][2];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            unsigned short h0, l0, h1, l1, h2, l2, h3, l3;
            const int r = 16 * k + 2 * q;
            split_bf16(r < NSLOW ? s.qs[g][c_slow[r]] : 0.f, h0, l0);
            split_bf16(r + 1 < NSLOW ? s.qs[g][c_slow[r + 1]] : 0.f, h1, l1);
            split_bf16(r + 8 < NSLOW ? s.qs[g][c_slow[r + 8]] : 0.f, h2, l2);
            split_bf16(r + 9 < NSLOW ? s.qs[g][c_slow[r + 9]] : 0.f, h3, l3);
            ah[k][0] = h0 | ((unsigned)h1 << 16); ah[k][1] = h2 | ((unsigned)h3 << 16);
            al[k][0] = l0 | ((unsigned)l1 << 16); al[k][1] = l2 | ((unsigned)l3 << 16);
        }
        for (int nt = warp; nt < ntiles; nt += AW) {
            uint4 bf[5];
            #pragma unroll
            for (int k = 0; k < 5; ++k) bf[k] = __ldg(pf + (k * 14 + nt) * 32 + lane);
            float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f}, c2[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                mma(c0, ah[k][0], 0u, ah[k][1], 0u, bf[k].x, bf[k].y);
                mma(c1, ah[k][0], 0u, ah[k][1], 0u, bf[k].z, bf[k].w);
                mma(c2, al[k][0], 0u, al[k][1], 0u, bf[k].x, bf[k].y);
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int js = 8 * nt + 2 * q + u;
                if (js < ns && g < R) {
                    const int j = smap[js], rem = j & 15;
                    s.qcl[j >> 4][(rem & 1) | ((rem >> 3) << 1)][4 * g + ((rem & 7) >> 1)] = c0[u] + c1[u] + c2[u];
                }
            }
        }
    }
    if (is1d) {
        const int g = lane >> 2, q = lane & 3, base = 64 * warp;
        o1 = o2 = 0;
        if (base <= sp[0]) {
            const float* mu = s.mu[warp];
            unsigned ah[8][2], al[8][2];
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    unsigned short hi[2], lo[2];
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int j = 16 * (k & 3) + 8 * e + 2 * q + u;
                        const float qa = s.qs[g][j], qb = s.qs[g][j + HALF], ma = mu[j], mb = mu[j + HALF];
                        split_bf16(k < 4 ? qa * ma + qb * mb : qb * ma - qa * mb, hi[u], lo[u]);
                    }
                    ah[k][e] = hi[0] | ((unsigned)hi[1] << 16); al[k][e] = lo[0] | ((unsigned)lo[1] << 16);
                }
            for (int tile = 0; tile < 4; ++tile) {
                float c[2][2][4] = {};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint4 b = __ldg(tfrag + (k * 4 + tile) * 32 + lane);
                    mma(c[k >> 2][0], ah[k][0], al[k][0], ah[k][1], al[k][1], b.x, b.y);
                    mma(c[k >> 2][1], ah[k][0], 0u, ah[k][1], 0u, b.z, b.w);
                }
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int d = 8 * tile + 2 * q + u, up = base + 32 + d, down = base + 31 - d;
                    const float even = c[0][0][u] + c[0][0][2 + u] + c[0][1][u], odd = c[1][0][u] + c[1][0][2 + u] + c[1][1][u];
                    if (up <= sp[0]) tab[g * tabw + up] = even + odd;
                    if (down <= sp[0]) tab[g * tabw + down] = even - odd;
                }
            }
        }
        __syncthreads();
        return;
    }
    __syncthreads();
    for (int i = tid; i < 8 * HALF; i += NT) {
        const int g = i >> 6, j = i & 63;
        const float qa = s.qs[g][j], qb = s.qs[g][j + HALF], ma = s.mu[0][j], mb = s.mu[0][j + HALF];
        s.qs[g][j] = qa * ma + qb * mb; s.qs[g][j + HALF] = qb * ma - qa * mb;
    }
    __syncthreads();
    const int n0 = sp[0] + 1, n1 = sp[1] + 1, n2 = sp[2] + 1, ne = n0 + n1 + n2;
    o1 = n0; o2 = n0 + n1;
    for (int en = tid; en < ne; en += NT) {
        const int sec = en < n0 ? 0 : (en < n0 + n1 ? 1 : 2);
        const int dl = en - (sec == 0 ? 0 : (sec == 1 ? n0 : n0 + n1));
        const float2* tr = trig + (size_t)dl * HALF;
        float v[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) v[g] = 0.f;
        if (sec == 0) tab_pairs<16>(s, tr, 0, v);
        else { const int j0 = sec == 1 ? 16 : 40; tab_pairs<16>(s, tr, j0, v); tab_pairs<8>(s, tr, j0 + 16, v); }
        #pragma unroll
        for (int g = 0; g < 8; ++g) tab[g * tabw + en] = v[g];
    }
    __syncthreads();
}

__device__ void score_tail(int* lslot, WS& st, const LayerArgs& la, const SegArgs& sa, const AttnArgs& aa, int b, int h,
                        int step, int tc, int lane, int warp) {
    const int g = lane >> 2, qd = lane & 3;
    const size_t base = ((size_t)b * NKV + h) * la.tcap;
    const int slot = sa.new_slot[step];
    for (int i = threadIdx.x; i < D; i += 32 * AW) {
        la.kt[(base + slot) * D + i] = aa.knew[((size_t)b * NKV + h) * D + i];
        la.vt[(base + slot) * D + i] = aa.vnew[((size_t)b * NKV + h) * D + i];
    }
    const int* live = sa.live + sa.live_off[step];
    const int n0 = tc * 128, n = min(128, sa.live_off[step + 1] - sa.live_off[step] - n0);
    for (int i = threadIdx.x; i < 128; i += 32 * AW) lslot[i] = i < n ? live[n0 + i] : slot;
    __syncthreads();
    if (n <= 0) return;
    unsigned qa[8][2];
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int d0 = kk * 16 + 2 * qd;
        if (g < R) {
            const __nv_bfloat16* qr = aa.q + ((size_t)b * NQ + h * R + g) * D;
            qa[kk][0] = *reinterpret_cast<const unsigned*>(qr + d0); qa[kk][1] = *reinterpret_cast<const unsigned*>(qr + d0 + 8);
        } else qa[kk][0] = qa[kk][1] = 0u;
    }
    for (int t0 = warp * 32; t0 < n; t0 += 32 * AW) {
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16* kr = la.kt + (base + lslot[t0 + 8 * i + g]) * D;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int d0 = kk * 16 + 2 * qd;
                mma(acc[i], qa[kk][0], 0u, qa[kk][1], 0u, *reinterpret_cast<const unsigned*>(kr + d0),
                    *reinterpret_cast<const unsigned*>(kr + d0 + 8));
            }
        }
        float sc[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j) sc[i][j] = (t0 + 8 * i + 2 * qd + j < n) ? acc[i][j] * SCALE : -INFINITY;
        float p[4][2];
        online(st, sc, p, qd);
        unsigned bfr[2][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) bfr[i >> 1][i & 1] = pack_bf16(p[i][0], p[i][1]);
        int sl[2][2][2];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            #pragma unroll
            for (int e = 0; e < 2; ++e) { const int tk = t0 + kk * 16 + 2 * qd + 8 * e; sl[kk][e][0] = lslot[tk]; sl[kk][e][1] = lslot[tk + 1]; }
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt)
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned a[4];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int ch = mt * 16 + g + ((e & 1) << 3), hi8 = e >> 1;
                    const unsigned short lo = __bfloat16_as_ushort(la.vt[(base + sl[kk][hi8][0]) * D + ch]);
                    const unsigned short hi = __bfloat16_as_ushort(la.vt[(base + sl[kk][hi8][1]) * D + ch]);
                    a[e] = (unsigned)lo | ((unsigned)hi << 16);
                }
                mma(st.o[mt], a[0], a[1], a[2], a[3], bfr[kk][0], bfr[kk][1]);
            }
    }
}

__device__ void merge_splits(SmemA& s, float* wo, WS& st, const AttnArgs& aa, int bh, int split, int splits, int lane, int warp) {
    const int g = lane >> 2, q = lane & 3;
    #pragma unroll
    for (int cg = 0; cg < 4; ++cg) { st.vb[cg] += __shfl_xor_sync(0xffffffffu, st.vb[cg], 1); st.vb[cg] += __shfl_xor_sync(0xffffffffu, st.vb[cg], 2); }
    __syncthreads();
    if (q == 0) {
        s.wm[warp][g] = st.m; s.wl[warp][g] = st.l;
        #pragma unroll
        for (int cg = 0; cg < 4; ++cg) s.wb[warp][g][cg] = st.vb[cg];
    }
    float* w = wo + warp * 8 * D;
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int ch = mt * 16 + g;
        w[(2 * q) * D + ch] = st.o[mt][0]; w[(2 * q + 1) * D + ch] = st.o[mt][1];
        w[(2 * q) * D + ch + 8] = st.o[mt][2]; w[(2 * q + 1) * D + ch + 8] = st.o[mt][3];
    }
    __syncthreads();
    float* part = aa.part + ((size_t)bh * splits + split) * R * D;
    for (int i = threadIdx.x; i < R * D; i += 32 * AW) {
        const int hd = i / D, ch = i % D, cg = ch >> 5;
        float M = -INFINITY;
        #pragma unroll
        for (int x = 0; x < AW; ++x) M = fmaxf(M, s.wm[x][hd]);
        float L = 0.f, O = 0.f;
        if (M != -INFINITY)
            #pragma unroll
            for (int x = 0; x < AW; ++x) {
                const float e = s.wm[x][hd] == -INFINITY ? 0.f : __expf(s.wm[x][hd] - M);
                L += e * s.wl[x][hd]; O += e * (wo[(x * 8 + hd) * D + ch] + s.wb[x][hd][cg]);
            }
        part[hd * D + ch] = L > 0.f ? O / L : 0.f;
        if (ch == 0) aa.lse[((size_t)bh * splits + split) * R + hd] = L > 0.f ? M + logf(L) : -INFINITY;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s.last = atomicAdd(aa.counter + bh, 1) == splits - 1;
    __syncthreads();
    if (!s.last) return;
    __threadfence();
    const float* lse = aa.lse + (size_t)bh * splits * R;
    for (int hd = warp; hd < R; hd += AW) {
        float M = -INFINITY;
        for (int x = lane; x < splits; x += 128) {
            float l[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) l[u] = x + 32 * u < splits ? __ldcg(lse + (x + 32 * u) * R + hd) : -INFINITY;
            #pragma unroll
            for (int u = 0; u < 4; ++u) M = fmaxf(M, l[u]);
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        float L = 0.f; float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
        const float4* pp = reinterpret_cast<const float4*>(aa.part + ((size_t)bh * splits * R + hd) * D) + lane;
        for (int x0 = 0; x0 < splits; x0 += 16) {
            float l[16]; float4 v[16];
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const int x = min(x0 + u, splits - 1);
                l[u] = x0 + u < splits ? __ldcg(lse + x * R + hd) : -INFINITY;
                v[u] = __ldcg(pp + (size_t)x * R * (D / 4));
            }
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                const float e = l[u] == -INFINITY ? 0.f : __expf(l[u] - M);
                L += e; O.x = fmaf(e, v[u].x, O.x); O.y = fmaf(e, v[u].y, O.y); O.z = fmaf(e, v[u].z, O.z); O.w = fmaf(e, v[u].w, O.w);
            }
        }
        const int b = bh >> KVS, h = bh & (NKV - 1);
        const float iL = 1.f / L;
        __nv_bfloat16* o = aa.out + ((size_t)b * NQ + h * R + hd) * D + 4 * lane;
        *reinterpret_cast<uint2*>(o) = make_uint2(pack_bf16(O.x * iL, O.y * iL), pack_bf16(O.z * iL, O.w * iL));
    }
    if (threadIdx.x == 0) aa.counter[bh] = 0;
}

struct CommitSmem {
    __nv_bfloat16 k[32][D];
    __nv_bfloat16 v[32][D];
    float y[32][NSLOW];
    float zf[32][NFAST];
    unsigned char code[32][D];
    float2 csr[HALF];
    float mu[D];
};

__device__ void encode_group(CommitSmem& s, const LayerArgs& la, const SegArgs& sa, int b, int h, int m, int grp, int sid,
                             const __nv_bfloat16* kbase, const __nv_bfloat16* vbase, const int* rows,
                             const float2* cs, const int* csrows) {
    const int tid = threadIdx.x, NT = blockDim.x;
    for (int i = tid; i < 32 * (D / 8); i += NT) {
        const int t = i / (D / 8), d = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&s.k[t][d]) = *reinterpret_cast<const int4*>(kbase + (size_t)rows[t] * D + d);
        *reinterpret_cast<int4*>(&s.v[t][d]) = *reinterpret_cast<const int4*>(vbase + (size_t)rows[t] * D + d);
    }
    for (int i = tid; i < D; i += NT) s.mu[i] = la.mu[(h * 3 + m) * D + i];
    for (int i = tid; i < HALF; i += NT) s.csr[i] = sa.segcs[(size_t)sid * HALF + i];
    __syncthreads();
    for (int i = tid; i < 32 * HALF; i += NT) {
        const int t = i / HALF, j = i % HALF;
        const float2 cp = cs[(size_t)(csrows ? csrows[t] : t) * HALF + j], cr = s.csr[j];
        const float ma = s.mu[j], mb = s.mu[j + HALF];
        const float ka = __bfloat162float(s.k[t][j]), kb = __bfloat162float(s.k[t][j + HALF]);
        const int fa = c_fastinv[j];
        if (fa >= 0) {
            s.zf[t][fa] = ka - (ma * cp.x - mb * cp.y);
            s.zf[t][c_fastinv[j + HALF]] = kb - (ma * cp.y + mb * cp.x);
        } else {
            const float cd = cp.x * cr.x + cp.y * cr.y, sd = cp.y * cr.x - cp.x * cr.y;
            s.y[t][c_slowinv[j]] = (ka * cr.x + kb * cr.y) - (ma * cd - mb * sd);
            s.y[t][c_slowinv[j + HALF]] = (-ka * cr.y + kb * cr.x) - (ma * sd + mb * cd);
        }
    }
    __syncthreads();
    const int K = la.kact[h * 3 + m], kstride = la.kstride[m][h];
    int* rec = la.kar[m] + la.kbs[m] * b + la.khoff[m][h] + (size_t)grp * kstride;
    if (tid < K) {
        const int sl = la.slot[(h * 3 + m) * D + tid];
        const int bits = sl & 15, kind = (sl >> 4) & 1, idx = (sl >> 8) & 127, woff = sl >> 16;
        float z[32]; float lo = INFINITY, hi = -INFINITY;
        const float* F = la.fact + ((size_t)(h * 3 + m) * D + tid) * NSLOW;
        if (kind == 0) {
            #pragma unroll
            for (int t = 0; t < 32; ++t) z[t] = s.zf[t][c_fastinv[idx]];
        } else {
            #pragma unroll
            for (int t = 0; t < 32; ++t) z[t] = 0.f;
            for (int r0 = 0; r0 < NSLOW; r0 += 8) {
                float f[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) f[u] = r0 + u < NSLOW ? __ldg(F + r0 + u) : 0.f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (r0 + u >= NSLOW) break;
                    #pragma unroll
                    for (int t = 0; t < 32; ++t) z[t] = fmaf(f[u], s.y[t][r0 + u], z[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 32; ++t) { lo = fminf(lo, z[t]); hi = fmaxf(hi, z[t]); }
        const float lv = (float)((1 << bits) - 1);
        float sc = __bfloat162float(__float2bfloat16_rn((hi - lo) / lv));
        const float ze = __bfloat162float(__float2bfloat16_rn(lo));
        if (!(sc > 0.f)) sc = 1.f;
        unsigned long long acc0 = 0ull, acc1 = 0ull;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
            const unsigned c = (unsigned)fminf(fmaxf(rintf((z[t] - ze) / sc), 0.f), lv);
            const int off = 4 * bits * (t & 7) + bits * (t >> 3);
            if (off < 64) { acc0 |= (unsigned long long)c << off; if (off + bits > 64) acc1 |= (unsigned long long)c >> (64 - off); }
            else acc1 |= (unsigned long long)c << (off - 64);
        }
        for (int w = 0; w < bits; ++w) rec[woff + w] = (int)(unsigned)(w < 2 ? (acc0 >> (32 * w)) : (acc1 >> (32 * (w - 2))));
        rec[kstride - K + tid] = (int)(bf16bits(sc) | (bf16bits(ze) << 16));
    }
    int* vrec = la.var[m] + la.vbs[m] * b + ((size_t)h * la.vcap[m] + grp) * 384;
    const unsigned* tm = la.tok[m] + (size_t)grp * 32;
    if (tid < 128) {
        const int t = tid >> 2, cg = tid & 3;
        float lo = INFINITY, hi = -INFINITY;
        for (int c = 0; c < 32; ++c) { const float x = __bfloat162float(s.v[t][cg * 32 + c]); lo = fminf(lo, x); hi = fmaxf(hi, x); }
        float sv = __bfloat162float(__float2bfloat16_rn((hi - lo) / 3.f));
        const float bv = __bfloat162float(__float2bfloat16_rn(lo));
        if (!(sv > 0.f)) sv = 1.f;
        const unsigned pc = (tm[t] >> 24) & 3u;
        const float ph = pc == 1u ? -0.25f : (pc == 2u ? 0.25f : 0.f);
        for (int c = 0; c < 32; ++c)
            s.code[t][cg * 32 + c] = (unsigned char)fminf(fmaxf(rintf((__bfloat162float(s.v[t][cg * 32 + c]) - bv) / sv - ph), 0.f), 3.f);
        vrec[256 + t * 4 + cg] = (int)(bf16bits(sv) | (bf16bits(bv) << 16));
    }
    __syncthreads();
    for (int w = tid; w < 256; w += NT) {
        const int mt = w >> 5, c = (w >> 2) & 7, q = w & 3;
        unsigned word = 0u;
        #pragma unroll
        for (int half = 0; half < 2; ++half)
            #pragma unroll
            for (int st = 0; st < 2; ++st)
                #pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int dc = (f >> 1) << 3, dt = (f & 1) << 3;
                    const int t = 16 * st + 2 * q + half + dt, ch = 16 * mt + c + dc;
                    word |= (unsigned)s.code[t][ch] << (16 * half + 8 * st + 2 * f);
                }
        vrec[w] = (int)word;
    }
}

__global__ void __launch_bounds__(32 * AW, 4)
lmtc_attn(LayerArgs la, SegArgs sa, AttnArgs aa) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemA& s = *reinterpret_cast<SmemA*>(smem_raw);
    int* stage = reinterpret_cast<int*>(smem_raw + ((sizeof(SmemA) + 15) & ~size_t(15)));
    float* tab = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(stage) + STAGE_BYTES);
    const int split = blockIdx.x, bh = blockIdx.y, b = bh >> KVS, h = bh & (NKV - 1);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int splits = sa.nsplit + sa.tailc, step = *sa.step;
    if (split == splits) {
        const int ev = aa.ca.commit_at[step];
        if (ev < 0) return;
        CommitSmem& cs = *reinterpret_cast<CommitSmem*>(smem_raw);
        const size_t base = ((size_t)b * NKV + h) * la.tcap * D;
        encode_group(cs, la, sa, b, h, aa.ca.ev[ev * 4], aa.ca.ev[ev * 4 + 1], aa.ca.ev[ev * 4 + 2], la.kt + base,
                     la.vt + base, aa.ca.ev_slots + ev * 32, aa.ca.ev_cs + (size_t)ev * 32 * HALF, nullptr);
        return;
    }
    WS st; ws_init(st);
    if (split >= sa.nsplit) {
        score_tail(stage, st, la, sa, aa, b, h, step, split - sa.nsplit, lane, warp);
        merge_splits(s, reinterpret_cast<float*>(stage), st, aa, bh, split, splits, lane, warp);
        return;
    }
    const __nv_bfloat16* qg = aa.q + ((size_t)b * NQ + h * R) * D;
    int* buf0 = stage + warp * 2 * GW;
    const int gpart = split % sa.gsplit;
    const int s0 = (split / sa.gsplit) * sa.spb, s1 = min(s0 + sa.spb, sa.nseg_cap);
    int first = s0;
    while (first < s1 && sa.seg[first * SEGW + 7] >= step) ++first;
    for (int sid = s0; sid < s1; ++sid) {
        const int* sg = sa.seg + sid * SEGW;
        if (sg[7] >= step) continue;
        const int m = sg[0], g0 = sg[1];
        int ng = 0;
        for (int i = 0; i < sg[2]; ++i) ng += sg[8 + i] < step;
        {
            const int t = threadIdx.x;
            if (t < 32) cp16(s.slot + 4 * t, la.slot + (h * 3 + m) * D + 4 * t);
            else if (t < 64) {
                for (int w = 0; w < (sg[3] ? AW : 1); ++w)
                    cp16(s.mu[w] + 4 * (t - 32), la.mu + ((sg[3] ? NKV * (w + 1) + h : h) * 3 + m) * D + 4 * (t - 32));
            }
            else if (t < 96) cp16(s.cs + 2 * (t - 64), sa.segcs + (size_t)sid * HALF + 2 * (t - 64));
            if (sid == first) for (int i = t; i < R * D / 8; i += 32 * AW) cp16(&s.qb[0][0] + 8 * i, qg + 8 * i);
        }
        cp_commit();
        const int* kbase = la.kar[m] + la.kbs[m] * b + la.khoff[m][h];
        const int* vbase = la.var[m] + la.vbs[m] * b + (size_t)h * la.vcap[m] * REC;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int gi = warp + (sa.gsplit == 2 ? gpart : u) * AW;
            if ((sa.gsplit == 2 && u) || gi >= ng) continue;
            stage_group(buf0 + u * GW, kbase + (size_t)(g0 + gi) * REC, vbase + (size_t)(g0 + gi) * REC,
                            la.tok[m] + (size_t)(g0 + gi) * 32, lane);
        }
        cp_commit();
        cp_wait<1>(); __syncthreads();
        int o1 = 0, o2 = 0;
        const bool is1d = sg[3] != 0;
        prepare_segment(s, tab, aa.tabw, la, qg, h, m, is1d, sg + 4, o1, o2, sa.trig, sa.tfrag);
        const int K = la.kact[h * 3 + m];
        cp_wait<0>(); __syncwarp();
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int gi = warp + (sa.gsplit == 2 ? gpart : u) * AW;
            if ((sa.gsplit == 2 && u) || gi >= ng) continue;
            score_group(s, tab, aa.tabw, o1, o2, st, buf0 + u * GW, K, is1d, lane);
        }
        __syncthreads();
    }
    merge_splits(s, reinterpret_cast<float*>(stage), st, aa, bh, split, splits, lane, warp);

}

constexpr int EW = 2;
struct EncWarp {
    float y[32][80];
    int rec[2 * REC];
};

__device__ __forceinline__ void put_chunk(int* rec, int bitpos, unsigned chunk, int nbits) {
    const int w = bitpos >> 5, sh = bitpos & 31;
    atomicOr(reinterpret_cast<unsigned*>(rec + w), chunk << sh);
    if (sh + nbits > 32) atomicOr(reinterpret_cast<unsigned*>(rec + w + 1), chunk >> (32 - sh));
}

__global__ void __launch_bounds__(32 * EW, 4)
lmtc_encode(LayerArgs la, SegArgs sa, const __nv_bfloat16* K, const __nv_bfloat16* V, int T, const int* genc,
             const int* gtok, const float2* cs_all, int ngroups, const uint4* ffrag, const int* fastmap, const int* nfast) {
    extern __shared__ __align__(16) unsigned char enc_raw[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gidx = blockIdx.x * EW + warp, h = blockIdx.y;
    if (gidx >= ngroups) return;
    EncWarp& w = reinterpret_cast<EncWarp*>(enc_raw)[warp];
    const int* e = genc + gidx * 4;
    const int m = e[0], grp = e[1], sid = e[2];
    const int* rows = gtok + e[3];
    const __nv_bfloat16* kb = K + (size_t)h * T * D;
    for (int i = lane; i < 2 * REC; i += 32) w.rec[i] = 0;
    const int hm = h * 3 + m;
    const float2 cr0 = __ldg(sa.segcs + (size_t)sid * HALF + lane), cr1 = __ldg(sa.segcs + (size_t)sid * HALF + lane + 32);
    const float mu0a = __ldg(la.mu + hm * D + lane), mu0b = __ldg(la.mu + hm * D + lane + HALF);
    const float mu1a = __ldg(la.mu + hm * D + lane + 32), mu1b = __ldg(la.mu + hm * D + lane + 32 + HALF);
    const bool slow0 = c_fastinv[lane] < 0, slow1 = c_fastinv[lane + 32] < 0;
    for (int t0 = 0; t0 < 32; t0 += 8) {
        float2 cp[8][2]; float kk[8][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const size_t rb = (size_t)rows[t0 + i] * HALF;
            const __nv_bfloat16* kr = kb + (size_t)rows[t0 + i] * D;
            cp[i][0] = slow0 ? __ldg(cs_all + rb + lane) : make_float2(0.f, 0.f);
            cp[i][1] = slow1 ? __ldg(cs_all + rb + lane + 32) : make_float2(0.f, 0.f);
            kk[i][0] = __bfloat162float(kr[lane]); kk[i][1] = __bfloat162float(kr[lane + HALF]);
            kk[i][2] = __bfloat162float(kr[lane + 32]); kk[i][3] = __bfloat162float(kr[lane + 32 + HALF]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = t0 + i;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int j = lane + 32 * u;
                if (u ? !slow1 : !slow0) continue;
                const float2 c = cp[i][u], cr = u ? cr1 : cr0;
                const float ma = u ? mu1a : mu0a, mb = u ? mu1b : mu0b;
                const float ka = kk[i][2 * u], kb2 = kk[i][2 * u + 1];
                const float cd = c.x * cr.x + c.y * cr.y, sd = c.y * cr.x - c.x * cr.y;
                w.y[t][c_slowinv[j]] = (ka * cr.x + kb2 * cr.y) - (ma * cd - mb * sd);
                w.y[t][c_slowinv[j + HALF]] = (-ka * cr.y + kb2 * cr.x) - (ma * sd + mb * cd);
            }
        }
    }
    for (int i = lane; i < 32 * 6; i += 32) w.y[i / 6][74 + i % 6] = 0.f;
    __syncwarp();
    const int g = lane >> 2, q = lane & 3, Kc = la.kact[hm];
    int* rec = w.rec;
    {
        const uint4* fb = ffrag + (size_t)hm * 5 * 14 * 32;
        const int* smap = la.slowmap + hm * D;
        const int ns = la.nslow[hm];
        for (int nt = 0; nt < (ns + 7) >> 3; ++nt) {
            float c[2][3][4] = {};
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const uint4 bb = __ldg(fb + (k * 14 + nt) * 32 + lane);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    unsigned ah[4], al[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = 16 * mt + g + ((r & 1) << 3), col = 16 * k + 2 * q + ((r >> 1) << 3);
                        unsigned short h0, l0, h1, l1;
                        split_bf16(w.y[row][col], h0, l0); split_bf16(w.y[row][col + 1], h1, l1);
                        ah[r] = h0 | ((unsigned)h1 << 16); al[r] = l0 | ((unsigned)l1 << 16);
                    }
                    mma(c[mt][0], ah[0], ah[1], ah[2], ah[3], bb.x, bb.y);
                    mma(c[mt][1], ah[0], ah[1], ah[2], ah[3], bb.z, bb.w);
                    mma(c[mt][2], al[0], al[1], al[2], al[3], bb.x, bb.y);
                }
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int js = 8 * nt + 2 * q + u;
                const float v[4] = {c[0][0][u] + c[0][1][u] + c[0][2][u], c[0][0][2 + u] + c[0][1][2 + u] + c[0][2][2 + u],
                                    c[1][0][u] + c[1][1][u] + c[1][2][u], c[1][0][2 + u] + c[1][1][2 + u] + c[1][2][2 + u]};
                const int j = js < ns ? smap[js] : -1;
                const int sl = j >= 0 ? __ldg(la.slot + hm * D + j) : (2 << 0);
                if (__any_sync(0xffffffffu, j >= 0)) {
                    float vv[4] = {v[0], v[1], v[2], v[3]};
                    float lo = fminf(fminf(vv[0], vv[1]), fminf(vv[2], vv[3])), hi = fmaxf(fmaxf(vv[0], vv[1]), fmaxf(vv[2], vv[3]));
                    #pragma unroll
                    for (int o = 4; o < 32; o <<= 1) { lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o)); hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o)); }
                    if (j >= 0) {
                        const int b = sl & 15, woff = sl >> 16;
                        const float lv = (float)((1 << b) - 1);
                        float sc = __bfloat162float(__float2bfloat16_rn((hi - lo) / lv));
                        const float ze = __bfloat162float(__float2bfloat16_rn(lo));
                        if (!(sc > 0.f)) sc = 1.f;
                        unsigned chunk = 0u;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) chunk |= (unsigned)fminf(fmaxf(rintf((vv[i] - ze) / sc), 0.f), lv) << (b * i);
                        put_chunk(rec, 32 * woff + 4 * b * g, chunk, 4 * b);
                        if (g == 0) rec[REC - Kc + j] = (int)(bf16bits(sc) | (bf16bits(ze) << 16));
                    }
                }
            }
        }
    }
    {
        const int* fmap = fastmap + hm * D;
        const int nf = nfast[hm];
        for (int base = 0; base < nf; base += 8) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int jf = base + 2 * q + u;
                const int j = jf < nf ? fmap[jf] : -1;
                const int sl = j >= 0 ? __ldg(la.slot + hm * D + j) : 0;
                const int c = (sl >> 8) & 127, pr = c & 63;
                const float ma = __ldg(la.mu + hm * D + pr), mb = __ldg(la.mu + hm * D + pr + HALF);
                float v[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int t = g + 8 * i;
                    const float2 cp = __ldg(cs_all + (size_t)rows[t] * HALF + pr);
                    const float mr = c < HALF ? ma * cp.x - mb * cp.y : ma * cp.y + mb * cp.x;
                    v[i] = j >= 0 ? __bfloat162float(kb[(size_t)rows[t] * D + c]) - mr : 0.f;
                }
                float lo = fminf(fminf(v[0], v[1]), fminf(v[2], v[3])), hi = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
                #pragma unroll
                for (int o = 4; o < 32; o <<= 1) { lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o)); hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o)); }
                if (j >= 0) {
                    const int b = sl & 15, woff = sl >> 16;
                    const float lv = (float)((1 << b) - 1);
                    float sc = __bfloat162float(__float2bfloat16_rn((hi - lo) / lv));
                    const float ze = __bfloat162float(__float2bfloat16_rn(lo));
                    if (!(sc > 0.f)) sc = 1.f;
                    unsigned chunk = 0u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) chunk |= (unsigned)fminf(fmaxf(rintf((v[i] - ze) / sc), 0.f), lv) << (b * i);
                    put_chunk(rec, 32 * woff + 4 * b * g, chunk, 4 * b);
                    if (g == 0) rec[REC - Kc + j] = (int)(bf16bits(sc) | (bf16bits(ze) << 16));
                }
            }
        }
    }
    {
        const __nv_bfloat16* vb = V + (size_t)h * T * D;
        const unsigned* tm = la.tok[m] + (size_t)grp * 32;
        int* vrec = rec + REC;
        uint2 vr[32];
        #pragma unroll
        for (int t = 0; t < 32; ++t) vr[t] = __ldg(reinterpret_cast<const uint2*>(vb + (size_t)rows[t] * D + 4 * lane));
        for (int t = 0; t < 32; ++t) {
            const uint2 raw = vr[t];
            float x[4] = {bf16lo(raw.x), bf16hi(raw.x), bf16lo(raw.y), bf16hi(raw.y)};
            float lo = fminf(fminf(x[0], x[1]), fminf(x[2], x[3])), hi = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
            #pragma unroll
            for (int o = 1; o < 8; o <<= 1) { lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o)); hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o)); }
            float sv = __bfloat162float(__float2bfloat16_rn((hi - lo) / 3.f));
            const float bv = __bfloat162float(__float2bfloat16_rn(lo));
            if (!(sv > 0.f)) sv = 1.f;
            const unsigned pc = (__ldg(tm + t) >> 24) & 3u;
            const float ph = pc == 1u ? -0.25f : (pc == 2u ? 0.25f : 0.f);
            const int cg = lane >> 3;
            if ((lane & 7) == 0) vrec[256 + t * 4 + cg] = (int)(bf16bits(sv) | (bf16bits(bv) << 16));
            const int half = t & 1, dt = (t >> 3) & 1, st = t >> 4, qq = (t & 7) >> 1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch = 4 * lane + i, mt = ch >> 4, cc = ch & 7, dc = (ch >> 3) & 1;
                const unsigned code = (unsigned)fminf(fmaxf(rintf((x[i] - bv) / sv - ph), 0.f), 3.f);
                atomicOr(reinterpret_cast<unsigned*>(vrec + (mt * 8 + cc) * 4 + qq), code << (16 * half + 8 * st + 2 * (2 * dc + dt)));
            }
        }
    }
    __syncwarp();
    int* kdst = la.kar[m] + la.khoff[m][h] + (size_t)grp * la.kstride[m][h];
    int* vdst = la.var[m] + ((size_t)h * la.vcap[m] + grp) * REC;
    for (int i = lane; i < REC / 4; i += 32) {
        reinterpret_cast<int4*>(kdst)[i] = reinterpret_cast<const int4*>(rec)[i];
        reinterpret_cast<int4*>(vdst)[i] = reinterpret_cast<const int4*>(rec + REC)[i];
    }
}

const int* ip(const torch::Tensor& t) { return t.data_ptr<int>(); }

LayerArgs layer_args(std::vector<torch::Tensor>& karena, std::vector<int64_t>& khoff, std::vector<int64_t>& kstride,
                     std::vector<torch::Tensor>& varena, std::vector<int64_t>& vcap, std::vector<torch::Tensor>& tok,
                     torch::Tensor& slot, torch::Tensor& kact, torch::Tensor& mu, torch::Tensor& fact,
                     torch::Tensor& pfrag, torch::Tensor& slowmap, torch::Tensor& nslow, torch::Tensor& kt, torch::Tensor& vt) {
    LayerArgs la;
    for (int m = 0; m < 3; ++m) {
        la.kar[m] = karena[m].data_ptr<int>(); la.kbs[m] = karena[m].stride(0);
        la.var[m] = varena[m].data_ptr<int>(); la.vcap[m] = (int)vcap[m]; la.vbs[m] = (long long)NKV * vcap[m] * 384;
        la.tok[m] = reinterpret_cast<const unsigned*>(tok[m].data_ptr<int>());
        for (int h = 0; h < NKV; ++h) { la.khoff[m][h] = (int)khoff[m * NKV + h]; la.kstride[m][h] = (int)kstride[m * NKV + h]; }
    }
    la.slot = ip(slot); la.kact = ip(kact); la.mu = mu.data_ptr<float>();
    la.fact = fact.data_ptr<float>();
    la.pfrag = reinterpret_cast<const float4*>(pfrag.data_ptr<float>());
    la.slowmap = slowmap.data_ptr<int>(); la.nslow = nslow.data_ptr<int>();
    la.kt = reinterpret_cast<__nv_bfloat16*>(kt.data_ptr()); la.vt = reinterpret_cast<__nv_bfloat16*>(vt.data_ptr());
    la.tcap = (int)kt.size(2);
    return la;
}

SegArgs seg_args(torch::Tensor& seg, torch::Tensor& segcs, torch::Tensor& trig, torch::Tensor& tfrag, torch::Tensor& step, torch::Tensor& new_slot,
                 int nsplit, int spb) {
    SegArgs sa; sa.gsplit = 1;
    sa.seg = ip(seg); sa.segcs = reinterpret_cast<const float2*>(segcs.data_ptr<float>());
    sa.trig = reinterpret_cast<const float2*>(trig.data_ptr<float>());
    sa.tfrag = reinterpret_cast<const uint4*>(tfrag.data_ptr<float>());
    sa.step = ip(step); sa.new_slot = ip(new_slot);
    sa.nseg_cap = (int)seg.size(0); sa.nsplit = nsplit; sa.spb = spb;
    return sa;
}

}

void set_constants(torch::Tensor slow, torch::Tensor fast) {
    TORCH_CHECK(slow.numel() == NSLOW && fast.numel() == NFAST);
    auto a = slow.to(torch::kInt32).cpu().contiguous(); auto c = fast.to(torch::kInt32).cpu().contiguous();
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_slow, a.data_ptr<int>(), sizeof(int) * NSLOW));
    int fi[D], si[D];
    for (int i = 0; i < D; ++i) fi[i] = si[i] = -1;
    for (int i = 0; i < NFAST; ++i) fi[c.data_ptr<int>()[i]] = i;
    for (int i = 0; i < NSLOW; ++i) si[a.data_ptr<int>()[i]] = i;
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_fastinv, fi, sizeof(int) * D));
    C10_CUDA_CHECK(cudaMemcpyToSymbol(c_slowinv, si, sizeof(int) * D));
}

void attn(torch::Tensor q, torch::Tensor knew, torch::Tensor vnew, std::vector<torch::Tensor> karena,
          std::vector<int64_t> khoff, std::vector<int64_t> kstride,
          std::vector<torch::Tensor> varena, std::vector<int64_t> vcap, std::vector<torch::Tensor> tok,
          torch::Tensor slot, torch::Tensor kact, torch::Tensor mu, torch::Tensor fact, torch::Tensor pfrag, torch::Tensor slowmap, torch::Tensor nslow,
          torch::Tensor kt, torch::Tensor vt, torch::Tensor seg, torch::Tensor segcs, torch::Tensor trig, torch::Tensor tfrag,
          torch::Tensor step, torch::Tensor new_slot, int nsplit, int spb, int tabw,
          torch::Tensor part, torch::Tensor lse, torch::Tensor counter, torch::Tensor out,
          torch::Tensor live, torch::Tensor live_off, int tailc, int gsplit,
          torch::Tensor commit_at, torch::Tensor ev, torch::Tensor ev_slots, torch::Tensor ev_cs) {
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.is_contiguous() && q.size(1) == NQ && q.size(2) == D);
    TORCH_CHECK(knew.is_contiguous() && vnew.is_contiguous() && out.is_contiguous());
    LayerArgs la = layer_args(karena, khoff, kstride, varena, vcap, tok, slot, kact, mu, fact, pfrag, slowmap, nslow, kt, vt);
    SegArgs sa = seg_args(seg, segcs, trig, tfrag, step, new_slot, nsplit, spb);
    sa.live = ip(live); sa.live_off = ip(live_off); sa.tailc = tailc; sa.gsplit = gsplit;
    AttnArgs aa;
    aa.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    aa.knew = reinterpret_cast<const __nv_bfloat16*>(knew.data_ptr()); aa.vnew = reinterpret_cast<const __nv_bfloat16*>(vnew.data_ptr());
    aa.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    aa.part = part.data_ptr<float>(); aa.lse = lse.data_ptr<float>(); aa.counter = counter.data_ptr<int>(); aa.tabw = tabw;
    aa.ca.commit_at = ip(commit_at); aa.ca.ev = ip(ev); aa.ca.ev_slots = ip(ev_slots);
    aa.ca.ev_cs = reinterpret_cast<const float2*>(ev_cs.data_ptr<float>());
    const int B = (int)q.size(0);
    size_t bytes = ((sizeof(SmemA) + 15) & ~size_t(15)) + STAGE_BYTES + sizeof(float) * 8 * tabw;
    bytes = bytes > sizeof(CommitSmem) ? bytes : sizeof(CommitSmem);
    static size_t configured = 0;
    if (bytes > configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(lmtc_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
        configured = bytes;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device());
    lmtc_attn<<<dim3(nsplit + tailc + 1, B * NKV), 32 * AW, bytes, stream>>>(la, sa, aa);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void encode(std::vector<torch::Tensor> karena, std::vector<int64_t> khoff, std::vector<int64_t> kstride,
             std::vector<torch::Tensor> varena, std::vector<int64_t> vcap, std::vector<torch::Tensor> tok,
             torch::Tensor slot, torch::Tensor kact, torch::Tensor mu, torch::Tensor fact,
             torch::Tensor pfrag, torch::Tensor slowmap, torch::Tensor nslow,
             torch::Tensor kt, torch::Tensor vt, torch::Tensor seg, torch::Tensor segcs, torch::Tensor trig, torch::Tensor tfrag,
             torch::Tensor step, torch::Tensor new_slot, torch::Tensor K, torch::Tensor V, torch::Tensor genc,
             torch::Tensor gtok, torch::Tensor cs, torch::Tensor ffrag, torch::Tensor fastmap, torch::Tensor nfast) {
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous() && K.size(0) == NKV && K.size(2) == D);
    const int n = (int)genc.size(0);
    if (!n) return;
    LayerArgs la = layer_args(karena, khoff, kstride, varena, vcap, tok, slot, kact, mu, fact, pfrag, slowmap, nslow, kt, vt);
    SegArgs sa = seg_args(seg, segcs, trig, tfrag, step, new_slot, 0, 1);
    const auto stream = c10::cuda::getCurrentCUDAStream(K.get_device());
    const size_t bytes = sizeof(EncWarp) * EW;
    static int configured = -1;
    if (configured != K.get_device()) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(lmtc_encode, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
        configured = K.get_device();
    }
    lmtc_encode<<<dim3((n + EW - 1) / EW, NKV), 32 * EW, bytes, stream>>>(la, sa, reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()), (int)K.size(1), ip(genc), ip(gtok),
        reinterpret_cast<const float2*>(cs.data_ptr<float>()), n, reinterpret_cast<const uint4*>(ffrag.data_ptr<float>()),
        ip(fastmap), ip(nfast));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attn", &attn); m.def("encode", &encode); m.def("set_constants", &set_constants);
}
