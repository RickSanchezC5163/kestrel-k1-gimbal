/* CHW / OIHW FP32, 无激活。上、左填充确定采样原点，右、下由输出尺寸确定。
 * 每个输出按 ic, ky, kx 顺序累加，向量的各 lane 对应独立空间位置。 */
#include <limits.h>

/* 深度卷积不展开 im2col。向量仅覆盖横向完整窗口，边界逐点裁剪。 */
static void depth_dw_f32(const float *x, int C, int H, int W,
                         const float *w, const float *b, int KH, int KW,
                         int sh, int sw, int ph, int pw, float *y, int OH, int OW) {
    const int left = (pw + sw - 1) / sw;
    const int right = W < KW ? 0 : (W - KW + pw) / sw + 1;
    const int end = right < OW ? right : OW;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if((size_t)C * OH * OW * KH * KW >= 32768)
#endif
    for (int c = 0; c < C; c++) {
        const float *src = x + (size_t)c * H * W;
        const float *wc = w + (size_t)c * KH * KW;
        const float bias = b ? b[c] : 0.f;
        for (int oy = 0; oy < OH; oy++) {
            float *dst = y + ((size_t)c * OH + oy) * OW;
            const int iy = oy * sh - ph;
            const int k0 = iy < 0 ? -iy : 0, k1 = iy + KH > H ? H - iy : KH;
            for (int ox = 0; ox < OW; ) {
                const int ix = ox * sw - pw;
                if (ox >= left && ox < end) {
#if ST_HAVE_RVV
                    const size_t vl = __riscv_vsetvl_e32m4(end - ox);
                    vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(bias, vl);
                    for (int r = k0; r < k1; r++) {
                        const float *s = src + (size_t)(iy + r) * W + ix;
                        for (int t = 0; t < KW; t++) {
                            vfloat32m4_t v = sw == 1 ? __riscv_vle32_v_f32m4(s + t, vl)
                                : __riscv_vlse32_v_f32m4(s + t, 2 * sizeof(float), vl);
                            sum = __riscv_vfmacc_vf_f32m4(sum, wc[r * KW + t], v, vl);
                        }
                    }
                    __riscv_vse32_v_f32m4(dst + ox, sum, vl);
                    ox += (int)vl;
#else
                    for (int j = ox; j < end; j++) dst[j] = bias;
                    for (int r = k0; r < k1; r++) {
                        const float *s = src + (size_t)(iy + r) * W + ix;
                        for (int t = 0; t < KW; t++) {
                            const float a = wc[r * KW + t];
                            for (int j = 0; j < end - ox; j++)
                                dst[ox + j] += a * s[j * sw + t];
                        }
                    }
                    ox = end;
#endif
                } else {
                    float sum = bias;
                    for (int r = k0; r < k1; r++)
                        for (int t = 0; t < KW; t++)
                            if ((unsigned)(ix + t) < (unsigned)W)
                                sum += wc[r * KW + t] * src[(size_t)(iy + r) * W + (ix + t)];
                    dst[ox++] = sum;
                }
            }
        }
    }
}

/* 只展开当前 K × 像素块。分行处理，使跨行的小特征图也能填满向量。 */
enum { DEPTH_M = 32, DEPTH_K = 96, DEPTH_N = 32 };
static void depth_pack_f32(const float *x, int H, int W, int KH, int KW,
                           int sh, int sw, int ph, int pw, int OW,
                           int k, int nk, int p, int n, float *buf) {
    for (int j = 0; j < n; ) {
        const int row = (p + j) / OW, col = (p + j) % OW;
        const int len = n - j < OW - col ? n - j : OW - col;
        for (int i = 0; i < nk; i++) {
            const int q = k + i, ic = q / (KH * KW);
            const int iy = row * sh - ph + q / KW % KH, ix = col * sw - pw + q % KW;
            float *dst = buf + i * DEPTH_N + j;
            if ((unsigned)iy >= (unsigned)H) {
                for (int t = 0; t < len; t++) dst[t] = 0.f;
            } else {
                const float *src = x + ((size_t)ic * H + iy) * W;
                if (sw == 1 && ix >= 0 && ix + len <= W) {
                    for (int t = 0; t < len; t++) dst[t] = src[ix + t];
                } else {
                    for (int t = 0; t < len; t++) {
                        const int u = ix + t * sw;
                        dst[t] = (unsigned)u < (unsigned)W ? src[u] : 0.f;
                    }
                }
            }
        }
        j += len;
    }
}

/* OIHW × [K,N]。一次加载供四个输出通道复用，后续 K 块续加已有输出。 */
static inline void depth_mm_f32(const float *w, int K, const float *x, int ld,
                                const float *b, float *y, int P, int m, int n,
                                int nk, int first) {
    for (int i = 0; i < m; ) {
        const int nr = i + 4 <= m ? 4 : 1;
        const float *a = w + (size_t)i * K;
        float *dst = y + (size_t)i * P;
#if ST_HAVE_RVV
        for (int j = 0; j < n; ) {
            const size_t vl = __riscv_vsetvl_e32m4(n - j);
#define DEPTH_INIT(r) (first ? __riscv_vfmv_v_f_f32m4(b ? b[i + (r)] : 0.f, vl) \
                              : __riscv_vle32_v_f32m4(dst + (size_t)(r) * P + j, vl))
            vfloat32m4_t s0 = DEPTH_INIT(0);
            if (nr == 4) {
                vfloat32m4_t s1 = DEPTH_INIT(1), s2 = DEPTH_INIT(2), s3 = DEPTH_INIT(3);
                for (int l = 0; l < nk; l++) {
                    vfloat32m4_t v = __riscv_vle32_v_f32m4(x + (size_t)l * ld + j, vl);
                    s0 = __riscv_vfmacc_vf_f32m4(s0, a[l], v, vl);
                    s1 = __riscv_vfmacc_vf_f32m4(s1, a[(size_t)K + l], v, vl);
                    s2 = __riscv_vfmacc_vf_f32m4(s2, a[(size_t)2 * K + l], v, vl);
                    s3 = __riscv_vfmacc_vf_f32m4(s3, a[(size_t)3 * K + l], v, vl);
                }
                __riscv_vse32_v_f32m4(dst + P + j, s1, vl);
                __riscv_vse32_v_f32m4(dst + (size_t)2 * P + j, s2, vl);
                __riscv_vse32_v_f32m4(dst + (size_t)3 * P + j, s3, vl);
            } else {
                for (int l = 0; l < nk; l++)
                    s0 = __riscv_vfmacc_vf_f32m4(s0, a[l],
                        __riscv_vle32_v_f32m4(x + (size_t)l * ld + j, vl), vl);
            }
            __riscv_vse32_v_f32m4(dst + j, s0, vl);
            j += (int)vl;
#undef DEPTH_INIT
        }
#else
        float sum[4][DEPTH_N];
        for (int r = 0; r < nr; r++)
            for (int j = 0; j < n; j++)
                sum[r][j] = first ? (b ? b[i + r] : 0.f) : dst[(size_t)r * P + j];
        for (int l = 0; l < nk; l++)
            for (int r = 0; r < nr; r++)
                for (int j = 0; j < n; j++)
                    sum[r][j] += a[(size_t)r * K + l] * x[(size_t)l * ld + j];
        for (int r = 0; r < nr; r++)
            for (int j = 0; j < n; j++) dst[(size_t)r * P + j] = sum[r][j];
#endif
        i += nr;
    }
}

static int depth_conv_f32(const float *x, int C, int H, int W,
                          const float *w, const float *b, int OC, int KH, int KW,
                          int sh, int sw, int ph, int pw, int G, float *y, int OH, int OW) {
    if (!x || !w || !y || C <= 0 || OC <= 0 || H <= 0 || W <= 0 || OH <= 0 || OW <= 0 ||
        (G != 1 && (G != C || C != OC)) || ph < 0 || pw < 0 ||
        (KH != 1 && KH != 3 && KH != 5) || (KW != 1 && KW != 3 && KW != 5) ||
        (sh != 1 && sh != 2) || (sw != 1 && sw != 2)) return -1;
    if (pw > INT_MAX - W || ph > INT_MAX - H || OH > (INT_MAX - KH) / sh ||
        OW > (INT_MAX - KW) / sw || OH > INT_MAX / OW || C > INT_MAX / (KH * KW) ||
        (size_t)C > SIZE_MAX / sizeof(float) / H / W ||
        (size_t)OC > SIZE_MAX / sizeof(float) / OH / OW ||
        (size_t)OC > SIZE_MAX / sizeof(float) / (C / G) / KH / KW) return -1;
    if (G == C && C == OC) {
        depth_dw_f32(x, C, H, W, w, b, KH, KW, sh, sw, ph, pw, y, OH, OW);
        return 0;
    }

    const int P = OH * OW, K = C * KH * KW;
    const int direct = KH == 1 && KW == 1 && sh == 1 && sw == 1 &&
                       ph == 0 && pw == 0 && H == OH && W == OW;
    const int mb = (OC - 1) / DEPTH_M + 1, nb = (P - 1) / DEPTH_N + 1;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if((size_t)OC * P * K >= 65536)
#endif
    for (int u = 0; u < mb; u++)
        for (int v = 0; v < nb; v++) {
            const int oc = u * DEPTH_M, p = v * DEPTH_N;
            const int m = OC - oc < DEPTH_M ? OC - oc : DEPTH_M;
            const int n = P - p < DEPTH_N ? P - p : DEPTH_N;
            float buf[DEPTH_K * DEPTH_N]; /* 每线程最多 12 KiB */
            for (int k = 0; k < K; ) {
                const int nk = direct || K - k < DEPTH_K ? K - k : DEPTH_K;
                if (!direct) depth_pack_f32(x, H, W, KH, KW, sh, sw, ph, pw, OW,
                                            k, nk, p, n, buf);
                depth_mm_f32(w + (size_t)oc * K + k, K, direct ? x + p : buf,
                             direct ? P : DEPTH_N, b ? b + oc : NULL,
                             y + (size_t)oc * P + p, P, m, n, nk, k == 0);
                k += nk;
            }
        }
    return 0;
}
