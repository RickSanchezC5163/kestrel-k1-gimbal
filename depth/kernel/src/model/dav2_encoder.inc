/* DINOv2 ViT-S/14 encoder for Depth Anything V2 Small.
 * A single image, six 64-wide heads, one CLS token, no register tokens.
 * Default attention, residuals, normalizations and GELU remain FP32.
 * On K1, KESTREL_DAV2_ATTN=1 uses IME for QK; 2 also quantizes AV.
 * Softmax remains in FP32 for all settings.
 * dv_linear handles projection, quantized weights, activation scales and bias.
 */
#ifdef _OPENMP
#include <omp.h>
#endif
#if ST_HAVE_RVV
#include <riscv_vector.h>
#endif

enum { DV_WIDTH = 384, DV_HEADS = 6, DV_HEAD_D = 64, DV_QB = 24 };

#if ST_HAVE_RVV
/* Softmax has already subtracted the row maximum. Cody-Waite reduction
 * with the same two-piece ln(2) as the Kestrel YOLO vector exponential. */
static inline vfloat32m4_t dv_exp_negative(vfloat32m4_t x, size_t vl) {
    x = __riscv_vfmax_vf_f32m4(x, -87.f, vl);
    vint32m4_t n = __riscv_vfcvt_x_f_v_i32m4(
        __riscv_vfmul_vf_f32m4(x, 1.4426950408889634f, vl), vl);
    vfloat32m4_t nf = __riscv_vfcvt_f_x_v_f32m4(n, vl);
    vfloat32m4_t r = __riscv_vfnmsub_vf_f32m4(nf, 0.693145751953125f, x, vl);
    r = __riscv_vfnmsub_vf_f32m4(nf, 1.428606765330187e-6f, r, vl);
    vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(1.f / 5040.f, vl);
#define DV_EXP_STEP(c) p = __riscv_vfmadd_vv_f32m4(p, r, __riscv_vfmv_v_f_f32m4((c), vl), vl)
    DV_EXP_STEP(1.f / 720.f);
    DV_EXP_STEP(1.f / 120.f);
    DV_EXP_STEP(1.f / 24.f);
    DV_EXP_STEP(1.f / 6.f);
    DV_EXP_STEP(0.5f);
    DV_EXP_STEP(1.f);
    DV_EXP_STEP(1.f);
#undef DV_EXP_STEP
    vint32m4_t e = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(n, 127, vl), 23, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(e), vl);
}

/* Both Q*K^T and probabilities*V have a dense RHS inside a 32-column
 * tile. Reuse each load across six queries, retaining partial sums in
 * registers even for long sequences. Support tails on all three axes. */
static inline void dv_attn_gemm(const float *a, const float *rhs, float *dst,
                               int rows, int inner, int cols, int as, int ds) {
    for (int c = 0; c < cols; ) {
        int n = cols - c < 32 ? cols - c : 32;
        size_t vl = __riscv_vsetvl_e32m4(n);
        const float *base = rhs + (size_t)c * inner;
        for (int off = 0; off < n; ) {
            if (off) vl = __riscv_vsetvl_e32m4(n - off);
            for (int j = 0; j < rows; j += 6) {
                int left = rows - j;
                const float *a0 = a + (size_t)j * as;
                const float *a1 = left > 1 ? a0 + as : a0;
                const float *a2 = left > 2 ? a1 + as : a0;
                const float *a3 = left > 3 ? a2 + as : a0;
                const float *a4 = left > 4 ? a3 + as : a0;
                const float *a5 = left > 5 ? a4 + as : a0;
                vfloat32m4_t u0 = __riscv_vfmv_v_f_f32m4(0.f, vl);
                vfloat32m4_t u1 = u0, u2 = u0, u3 = u0, u4 = u0, u5 = u0;
                for (int k = 0; k < inner; k++) {
                    vfloat32m4_t b = __riscv_vle32_v_f32m4(base + off + (size_t)k * 32, vl);
                    u0 = __riscv_vfmacc_vf_f32m4(u0, a0[k], b, vl);
                    u1 = __riscv_vfmacc_vf_f32m4(u1, a1[k], b, vl);
                    u2 = __riscv_vfmacc_vf_f32m4(u2, a2[k], b, vl);
                    u3 = __riscv_vfmacc_vf_f32m4(u3, a3[k], b, vl);
                    u4 = __riscv_vfmacc_vf_f32m4(u4, a4[k], b, vl);
                    u5 = __riscv_vfmacc_vf_f32m4(u5, a5[k], b, vl);
                }
                float *z = dst + (size_t)j * ds + c + off;
                __riscv_vse32_v_f32m4(z, u0, vl);
                if (left > 1) __riscv_vse32_v_f32m4(z + ds, u1, vl);
                if (left > 2) __riscv_vse32_v_f32m4(z + 2*ds, u2, vl);
                if (left > 3) __riscv_vse32_v_f32m4(z + 3*ds, u3, vl);
                if (left > 4) __riscv_vse32_v_f32m4(z + 4*ds, u4, vl);
                if (left > 5) __riscv_vse32_v_f32m4(z + 5*ds, u5, vl);
            }
            off += (int)vl;
        }
        c += n;
    }
}
#endif

static void dv_softmax(float *p, int n) {
#if ST_HAVE_RVV
    vfloat32m1_t peak = __riscv_vfmv_v_f_f32m1(p[0], 1);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        peak = __riscv_vfredmax_vs_f32m4_f32m1(__riscv_vle32_v_f32m4(p+i, vl), peak, vl);
        i += (int)vl;
    }
    float mx = __riscv_vfmv_f_s_f32m1_f32(peak);
    vfloat32m1_t total = __riscv_vfmv_v_f_f32m1(0.f, 1);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        vfloat32m4_t x = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(p+i, vl), mx, vl);
        x = dv_exp_negative(x, vl);
        total = __riscv_vfredusum_vs_f32m4_f32m1(x, total, vl);
        __riscv_vse32_v_f32m4(p+i, x, vl);
        i += (int)vl;
    }
    float inv = 1.f / __riscv_vfmv_f_s_f32m1_f32(total);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4(n - i);
        __riscv_vse32_v_f32m4(p+i, __riscv_vfmul_vf_f32m4(
            __riscv_vle32_v_f32m4(p+i, vl), inv, vl), vl);
        i += (int)vl;
    }
#else
    float mx = p[0], sum = 0.f;
    for (int i = 1; i < n; i++) if (p[i] > mx) mx = p[i];
    for (int i = 0; i < n; i++) {
        p[i] = expf(p[i] - mx);
        sum += p[i];
    }
    const float inv = 1.f / sum;
    for (int i = 0; i < n; i++) p[i] *= inv;
#endif
}

/* QKV is token-major [T,3,6,64]. The only score workspace is 24*T per
 * worker. T includes CLS. K/V packing is shared across all query blocks. */
static void dv_attention(const float *qkv, float *out, int t,
                         float *scores, float *pack) {
    const int D = DV_WIDTH, H = DV_HEAD_D, stride = 3 * D;
    const int groups = (t + DV_QB - 1) / DV_QB;
#if ST_HAVE_RVV
    const int kt = (t + 31) / 32;
    const size_t kspan = (size_t)kt * 32 * H;
    const size_t span = kspan + (size_t)t * H;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int task = 0; task < DV_HEADS * kt; task++) {
        const int head = task / kt, b = task % kt;
        float *kblock = pack + span * head + (size_t)b * H * 32;
        float *vblock = pack + span * head + kspan;
        for (int i = b * 32; i < t && i < (b+1) * 32; i++) {
            const float *k = qkv + (size_t)i * stride + D + head * H;
            const float *v = k + D;
            for (int d = 0; d < H; d++)
                kblock[d * 32 + (i & 31)] = k[d] * 0.125f;
            memcpy(vblock + (size_t)i * 32, v, 32 * sizeof(float));
            memcpy(vblock + (size_t)(i + t) * 32, v + 32, 32 * sizeof(float));
        }
    }
#else
    (void)pack;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int task = 0; task < DV_HEADS * groups; task++) {
        const int head = task / groups, start = (task % groups) * DV_QB;
        const int rows = t - start < DV_QB ? t - start : DV_QB;
        const float *q = qkv + (size_t)start * stride + head * H;
        float *y = out + (size_t)start * D + head * H;
        float *p = scores;
#ifdef _OPENMP
        p += (size_t)omp_get_thread_num() * DV_QB * t;
#endif
#if ST_HAVE_RVV
        const float *k = pack + span * head, *v = k + kspan;
        dv_attn_gemm(q, k, p, rows, H, t, stride, t);
#else
        const float *k = qkv + D + head * H, *v = k + D;
#if defined(__APPLE__)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, t, H,
                    0.125f, q, stride, k, stride, 0.f, p, t);
#else
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < t; j++) {
                float sum = 0.f;
                for (int d = 0; d < H; d++) sum += q[i*stride+d] * k[j*stride+d];
                p[i*t+j] = sum * 0.125f;
            }
#endif
#endif
        for (int i = 0; i < rows; i++) dv_softmax(p + (size_t)i * t, t);
#if ST_HAVE_RVV
        dv_attn_gemm(p, v, y, rows, t, H, t, D);
#elif defined(__APPLE__)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, H, t,
                    1.f, p, t, v, stride, 0.f, y, D);
#else
        for (int i = 0; i < rows; i++) {
            memset(y + i*D, 0, H * sizeof(float));
            for (int j = 0; j < t; j++)
                for (int d = 0; d < H; d++)
                    y[i*D+d] += p[i*t+j] * v[j*stride+d];
        }
#endif
    }
}

#if ST_HAVE_RVV && defined(_OPENMP)
/* A new set of weights is required per head. The signed int8 format here
 * exactly matches the Kestrel IME A panels [N/8][K/8][8][8]. */
static inline void dv_pack_attn_row(const float *src, int n, int k,
                                   int8_t *packed, float *sc, float gain) {
    const float mx = yolo_absmax_f32(src, k);
    const float step = mx > 0.f ? mx / 127.f : 1.f;
    sc[n] = step * gain;
    const float inv = 1.f / step;
    int8_t *row = packed + (size_t)(n/8) * 8 * k + (n%8) * 8;
    const size_t cap = __riscv_vsetvlmax_e32m4();
    for (int j = 0; j < k; ) {
        const size_t rem = (size_t)(k-j);
        const size_t vl = __riscv_vsetvl_e32m4(rem < cap ? rem : cap);
        vfloat32m4_t u = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(src+j, vl), inv, vl);
        vint32m4_t a = __riscv_vfcvt_x_f_v_i32m4(u, vl);
        vint8m1_t q = __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(a, vl), vl);
        __riscv_vsse64_v_i64m1((int64_t *)(void *)(row + (size_t)j * 8), 64,
                                __riscv_vreinterpret_v_i8m1_i64m1(q), vl / 8);
        j += (int)vl;
    }
}

/* K1 experiment. Preserve the original attention unless explicitly selected.
 * Single-head padded logits, one shared temporary for K, V and the AV result.
 * At the largest supported 784x588 input the square buffer is ~21.4 MiB.
 * All padding is zero, and softmax sees real tokens only. */
static void dv_attention_ime(DV *m, const float *qkv, float *out, int t,
                             int mode, float *buf) {
    const int d = DV_HEAD_D, stride = 3 * DV_WIDTH;
    const int tp = (t + 31) & ~31;
    const int limit = tp > d ? tp : d;
    float *p = buf;
    float *kv = p + (size_t)tp * tp;
    float *cs = kv + (size_t)tp * d;
    float *scale = cs + limit;
    float *unused = scale + limit;
    int8_t *panel = (int8_t *)(void *)(unused + limit);
    int8_t *apack = panel + 4 * 16 * limit;

    for (int head = 0; head < DV_HEADS; head++) {
        const float *x = qkv + head * d;
        /* Treat the Q rows as weights so the CHW epilogue writes each
         * query's scores contiguously across K tokens. */
        memset(kv + (size_t)t*d, 0, (size_t)(tp-t)*d*sizeof(float));
        memset(apack, 0, (size_t)tp*d);
        memset(cs + t, 0, (size_t)(tp-t)*sizeof(float));
#pragma omp parallel for schedule(static)
        for (int i = 0; i < t; i++) {
            const float *q = x + (size_t)i * stride;
            dv_pack_attn_row(q, i, d, apack, cs, 0.125f);
            memcpy(kv + (size_t)i*d, q + DV_WIDTH, d*sizeof(float));
        }
        yconv_ime_fused(kv, d, 1, tp, 1,1,1,1,0,0, 1,tp,d,
                        unused, scale, panel, apack, cs, NULL, tp,tp,0,p,0);
        m->attn_ime++;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < t; i++) dv_softmax(p + (size_t)i*tp, t);
        const float *v = x + 2 * DV_WIDTH;
        float *dest = out + head * d;
        if (mode == 1) {
            /* Keep the original FP32 V values and AV reduction order. */
#pragma omp parallel for schedule(static)
            for (int i = 0; i < t; i++) {
                const float *row = v + (size_t)i*stride;
                memcpy(kv + (size_t)i*32, row, 32*sizeof(float));
                memcpy(kv + (size_t)(i+t)*32, row+32, 32*sizeof(float));
            }
#pragma omp parallel for schedule(static)
            for (int i = 0; i < t; i += DV_QB) {
                const int nr = t-i < DV_QB ? t-i : DV_QB;
                dv_attn_gemm(p + (size_t)i*tp, kv, dest + (size_t)i*DV_WIDTH,
                             nr, t, d, tp, DV_WIDTH);
            }
        } else {
            /* The value projection has one scale per output channel.
             * Never include padded logits in the activation quantizer. */
            memset(kv, 0, (size_t)tp*d*sizeof(float));
#pragma omp parallel for schedule(static)
            for (int i = 0; i < t; i++) {
                const float *row = v + (size_t)i*stride;
                for (int j = 0; j < d; j++) kv[(size_t)j*tp + i] = row[j];
                memset(p + (size_t)i*tp + t, 0, (size_t)(tp-t)*sizeof(float));
            }
#pragma omp parallel for schedule(static)
            for (int j = 0; j < d; j++)
                dv_pack_attn_row(kv + (size_t)j*tp, j, tp, apack, cs, 1.f);
            yconv_ime_fused(p, tp, 1,t, 1,1,1,1,0,0, 1,t,tp,
                            unused, scale, panel, apack, cs, NULL, d,t,0,kv,1);
            m->attn_ime++;
#pragma omp parallel for schedule(static)
            for (int i = 0; i < t; i++)
                memcpy(dest + (size_t)i*DV_WIDTH, kv + (size_t)i*d, d*sizeof(float));
        }
    }
}
#endif

static void dv_norm(const float *src, float *dst, int rows,
                    const float *weight, const float *bias) {
    const int D = DV_WIDTH;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        const float *in = src + (size_t)r * D;
        float *out = dst + (size_t)r * D;
        float sum = 0.f, sq = 0.f;
#if ST_HAVE_RVV
        vfloat32m1_t s = __riscv_vfmv_v_f_f32m1(0.f, 1);
        for (int d = 0; d < D; ) {
            size_t vl = __riscv_vsetvl_e32m4(D - d);
            s = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vle32_v_f32m4(in+d, vl), s, vl);
            d += (int)vl;
        }
        sum = __riscv_vfmv_f_s_f32m1_f32(s);
        const float mean = sum / (float)D;
        s = __riscv_vfmv_v_f_f32m1(0.f, 1);
        for (int d = 0; d < D; ) {
            size_t vl = __riscv_vsetvl_e32m4(D - d);
            vfloat32m4_t u = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(in+d, vl), mean, vl);
            s = __riscv_vfredusum_vs_f32m4_f32m1(__riscv_vfmul_vv_f32m4(u, u, vl), s, vl);
            d += (int)vl;
        }
        sq = __riscv_vfmv_f_s_f32m1_f32(s);
        const float inv = 1.f / sqrtf(sq/(float)D + 1e-6f);
        for (int d = 0; d < D; ) {
            size_t vl = __riscv_vsetvl_e32m4(D - d);
            vfloat32m4_t z = __riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(in+d, vl), mean, vl);
            z = __riscv_vfmul_vf_f32m4(z, inv, vl);
            z = __riscv_vfmul_vv_f32m4(z, __riscv_vle32_v_f32m4(weight+d, vl), vl);
            __riscv_vse32_v_f32m4(out+d, __riscv_vfadd_vv_f32m4(z,
                                       __riscv_vle32_v_f32m4(bias+d, vl), vl), vl);
            d += (int)vl;
        }
#else
        for (int d = 0; d < D; d++) sum += in[d];
        const float mean = sum / (float)D;
        for (int d = 0; d < D; d++) {
            const float u = in[d] - mean;
            sq += u * u;
        }
        const float inv = 1.f / sqrtf(sq/(float)D + 1e-6f);
        for (int d = 0; d < D; d++) out[d] = (in[d]-mean) * inv * weight[d] + bias[d];
#endif
    }
}

static void dv_layer_scale(float *x, const float *delta, const float *gamma, int t) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < t; r++) {
        float *row = x + (size_t)r * DV_WIDTH;
        const float *d = delta + (size_t)r * DV_WIDTH;
#if ST_HAVE_RVV
        for (int j = 0; j < DV_WIDTH; ) {
            size_t vl = __riscv_vsetvl_e32m4(DV_WIDTH - j);
            vfloat32m4_t z = __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(d+j, vl),
                                                    __riscv_vle32_v_f32m4(gamma+j, vl), vl);
            __riscv_vse32_v_f32m4(row+j, __riscv_vfadd_vv_f32m4(z,
                                      __riscv_vle32_v_f32m4(row+j, vl), vl), vl);
            j += (int)vl;
        }
#else
        for (int j = 0; j < DV_WIDTH; j++) row[j] += d[j] * gamma[j];
#endif
    }
}

/* The exporter supplies one [T,384] position table specific to this
 * patch grid. Entry 0 is the CLS token plus its own position vector.
 * The four taps are normalized block outputs, excluding the CLS row. */
static int dv_encode(DV *m, const float *rgb, int h, int w, float *taps[4]) {
    if (!m || !rgb || !taps || !taps[0] || !taps[1] || !taps[2] || !taps[3] ||
        h <= 0 || w <= 0 || h % 14 || w % 14) return -1;
    const int D = DV_WIDTH, ph = h / 14, pw = w / 14;
    if ((size_t)ph * pw > 16384) return -1;
    const int t = ph * pw + 1;
    const size_t rows = (size_t)t * D;
    const float *pos = dv_f32(m, "pos", rows);
    const float *nw = dv_f32(m, "norm.w", D), *nb = dv_f32(m, "norm.b", D);
    if (!pos || !nw || !nb) return -1;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    size_t work = 7 * rows + (size_t)nt * DV_QB * t;
#if ST_HAVE_RVV
    work += (size_t)(t + ((t+31)/32)*32) * D;
#endif
#if ST_HAVE_RVV && defined(_OPENMP)
    const char *setting = getenv("KESTREL_DAV2_ATTN");
    int mode = 0;
    if (setting && (setting[0]=='1' || setting[0]=='2') && !setting[1] && yolo_ime_on())
        mode = setting[0]-'0';
    if (mode) {
        /* Slots in float units, incl. two int8 panels of 64 * limit
         * bytes each. Keep this size calculation paired with the layout. */
        const size_t tp = (size_t)((t + 31) & ~31);
        if (tp > 2368) return -1;
        const size_t limit = tp > DV_HEAD_D ? tp : DV_HEAD_D;
        work = 7*rows + tp*tp + tp*DV_HEAD_D + 35*limit;
    }
#endif
    float *x = malloc(work * sizeof(float));
    if (!x) return -1;
    float *a = x + rows, *b = a + rows, *wide = b + rows;
    float *scores = wide + 4 * rows;
    float *pack = scores;
#if ST_HAVE_RVV && defined(_OPENMP)
    if (!mode)
#endif
        pack += (size_t)nt * DV_QB * t;
    int rc = -1;

    /* Patch projection is a stride-14, unpadded 14x14 convolution. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int p = 0; p < t-1; p++) {
        int y = (p / pw) * 14, z = (p % pw) * 14;
        for (int i = 0; i < 14; i++)
            memcpy(wide + (size_t)p * 588 + i * 42,
                   rgb + ((size_t)(y+i) * w + z) * 3, 42 * sizeof(float));
    }
    if (dv_linear(m, "patch", wide, x + D, t-1, 588, D)) goto done;
    memcpy(x, pos, D * sizeof(float));
    for (size_t i = D; i < rows; i++) x[i] += pos[i];

    for (int l = 0; l < 12; l++) {
        char key[32];
        const float *norm[6];
        static const char *const names[] = {"n1.w", "n1.b", "n2.w", "n2.b", "s1", "s2"};
        for (int i = 0; i < 6; i++) {
            snprintf(key, sizeof(key), "b%d.%s", l, names[i]);
            norm[i] = dv_f32(m, key, D);
            if (!norm[i]) goto done;
        }
        dv_norm(x, a, t, norm[0], norm[1]);
        snprintf(key, sizeof(key), "b%d.qkv", l);
        if (dv_linear(m, key, a, wide, t, D, 3 * D)) goto done;
        double begin = dv_now();
#if ST_HAVE_RVV && defined(_OPENMP)
        if (mode) dv_attention_ime(m, wide, a, t, mode, scores);
        else
#endif
            dv_attention(wide, a, t, scores, pack);
        m->attn_ms += dv_now() - begin;
        snprintf(key, sizeof(key), "b%d.proj", l);
        if (dv_linear(m, key, a, b, t, D, D)) goto done;
        dv_layer_scale(x, b, norm[4], t);
        dv_norm(x, a, t, norm[2], norm[3]);
        snprintf(key, sizeof(key), "b%d.fc1", l);
        if (dv_linear(m, key, a, wide, t, D, 4 * D)) goto done;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (size_t i = 0; i < 4 * rows; i++) {
            const float z = wide[i];
            wide[i] = z * (1.f + erff(z / 1.4142135623730951f)) * 0.5f;
        }
        snprintf(key, sizeof(key), "b%d.fc2", l);
        if (dv_linear(m, key, wide, b, t, 4 * D, D)) goto done;
        dv_layer_scale(x, b, norm[5], t);
        if (l % 3 == 2) dv_norm(x + D, taps[l / 3], t-1, nw, nb);
    }
    rc = 0;
done:
    free(x);
    return rc;
}
