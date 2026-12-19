/* Depth Anything V2 Small, DPT head. All features are HWC. The encoder passes
 * normalized patch tokens from blocks 2, 5, 8 and 11, without the CLS row.
 * dv_conv and dv_linear add their own bias, if present. */

static void dv_head_relu(const float *src, float *dst, int count) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(count >= 32768)
#endif
    for (int start = 0; start < count; start += 2048) {
        const int end = count - start < 2048 ? count : start + 2048;
#if ST_HAVE_RVV
        for (int j = start; j < end; ) {
            size_t vl = __riscv_vsetvl_e32m8(end - j);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(src + j, vl);
            __riscv_vse32_v_f32m8(dst + j, __riscv_vfmax_vf_f32m8(v, 0.f, vl), vl);
            j += (int)vl;
        }
#else
        for (int j = start; j < end; ++j)
            dst[j] = src[j] < 0.f ? 0.f : src[j];
#endif
    }
}

/* ONNX linear Resize with align_corners. The first refinement targets the
 * actual patch dimensions: doubling ceil(H/2) would shift odd grids by one. */
static void dv_head_resize(const float *src, int ih, int iw, float *dst,
                           int oh, int ow, int channels) {
    int x0[ow], x1[ow];
    float tx[ow];
    for (int x = 0; x < ow; ++x) {
        const float sx = ow > 1 ? (float)(x * (iw - 1)) / (ow - 1) : 0.f;
        const int ix = (int)sx;
        x0[x] = ix * channels;
        x1[x] = (ix + 1 < iw ? ix + 1 : ix) * channels;
        tx[x] = sx - ix;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(oh * ow * channels >= 16384)
#endif
    for (int y = 0; y < oh; ++y) {
        const float sy = oh > 1 ? (float)(y * (ih - 1)) / (oh - 1) : 0.f;
        const int iy = (int)sy;
        const float v = sy - iy;
        const float *top = src + iy * iw * channels;
        const float *bottom = iy + 1 < ih ? top + iw * channels : top;
        float *row = dst + y * ow * channels;
        for (int x = 0; x < ow; ++x) {
            const float u = tx[x];
            const float *p00 = top + x0[x], *p01 = top + x1[x];
            const float *p10 = bottom + x0[x], *p11 = bottom + x1[x];
            float *pixel = row + x * channels;
#if ST_HAVE_RVV
            for (int j = 0; j < channels; ) {
                size_t vl = __riscv_vsetvl_e32m4(channels - j);
                vfloat32m4_t a = __riscv_vle32_v_f32m4(p00 + j, vl);
                vfloat32m4_t b = __riscv_vle32_v_f32m4(p01 + j, vl);
                vfloat32m4_t c = __riscv_vle32_v_f32m4(p10 + j, vl);
                vfloat32m4_t d = __riscv_vle32_v_f32m4(p11 + j, vl);
                a = __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(a, 1.f-u, vl), u, b, vl);
                c = __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(c, 1.f-u, vl), u, d, vl);
                a = __riscv_vfmacc_vf_f32m4(__riscv_vfmul_vf_f32m4(a, 1.f-v, vl), v, c, vl);
                __riscv_vse32_v_f32m4(pixel + j, a, vl);
                j += (int)vl;
            }
#else
            for (int j = 0; j < channels; ++j) {
                const float a = (1.f-u)*p00[j] + u*p01[j];
                const float b = (1.f-u)*p10[j] + u*p11[j];
                pixel[j] = (1.f-v)*a + v*b;
            }
#endif
        }
    }
}

/* The two transposed convolutions have kernel == stride with no padding.
 * Their VQF linear outputs use (sub_y, sub_x, channel) order, including
 * the repeated bias. Each output pixel has exactly one contributing patch. */
static void dv_head_shuffle(const float *src, float *dst, int h, int w,
                            int channels, int scale) {
    const int span = channels * scale;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(h * w * span * scale >= 32768)
#endif
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float *patch = src + (y * w + x) * scale * span;
            for (int dy = 0; dy < scale; ++dy)
                memcpy(dst + ((y * scale + dy) * w + x) * span,
                       patch + dy * span, (size_t)span * sizeof(float));
        }
    }
}

/* x <- x + conv2(relu(conv1(relu(x)))). A skip from the coarser scale is
 * added only after the first residual unit, before the second unit. */
static int dv_head_residual(DV *m, int level, int unit, float *x,
                            const float *skip, float *a, float *b, int h, int w) {
    const int n = h * w * 64;
    char key[64];
    dv_head_relu(x, a, n);
    snprintf(key, sizeof(key), "scratch.refinenet%d.resConfUnit%d.conv1", level, unit);
    if (dv_conv(m, key, a, b, h, w, 64, 64, 3, 1, 1)) return -1;
    dv_head_relu(b, b, n);
    snprintf(key, sizeof(key), "scratch.refinenet%d.resConfUnit%d.conv2", level, unit);
    if (dv_conv(m, key, b, a, h, w, 64, 64, 3, 1, 1)) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n >= 32768)
#endif
    for (int start = 0; start < n; start += 2048) {
        const int end = n - start < 2048 ? n : start + 2048;
#if ST_HAVE_RVV
        for (int j = start; j < end; ) {
            size_t vl = __riscv_vsetvl_e32m4(end - j);
            vfloat32m4_t s = __riscv_vle32_v_f32m4(x + j, vl);
            s = __riscv_vfadd_vv_f32m4(s, __riscv_vle32_v_f32m4(a + j, vl), vl);
            if (skip) s = __riscv_vfadd_vv_f32m4(s, __riscv_vle32_v_f32m4(skip + j, vl), vl);
            __riscv_vse32_v_f32m4(x + j, s, vl);
            j += (int)vl;
        }
#else
        for (int j = start; j < end; ++j) {
            x[j] += a[j];
            if (skip) x[j] += skip[j];
        }
#endif
    }
    return 0;
}

static int dv_decode(DV *m, float *taps[4], int h, int w, float *dst) {
    if (!m || !dst || !taps || !taps[0] || !taps[1] || !taps[2] || !taps[3] ||
        h < 14 || w < 14 || h > 2048 || w > 2048 || h % 14 || w % 14) return -1;
    const int ph = h / 14, pw = w / 14;
    const size_t n = (size_t)ph * pw;
    const size_t cap = n * 14 * 14 * 32;
    float *a = malloc(2 * cap * sizeof(float));
    if (!a) return -1;
    float *b = a + cap;
    /* Per patch, a and b have 6272 floats each. The pyramid uses at most
     * 4096 at the front (8x8x64), leaving 1024 at each tail for its two
     * 4x4x64 skip maps. The full-size output head reuses both entire slabs. */
    float *res = b - n * 1024, *skip = b + cap - n * 1024;
    int status = -1;
    char key[64];
    for (int i = 3; i >= 0; --i) {
        const int c = 48 << i;
        const int scale = 4 >> i;
        const int ih = i == 3 ? (ph + 1) / 2 : ph * scale;
        const int iw = i == 3 ? (pw + 1) / 2 : pw * scale;
        const int oh = i == 3 ? ph : 2 * ih;
        const int ow = i == 3 ? pw : 2 * iw;
        snprintf(key, sizeof(key), "projects.%d", i);
        if (dv_conv(m, key, taps[i], a, ph, pw, 384, c, 1, 1, 0)) goto done;
        const float *branch = a;
        if (i == 3) {
            if (dv_conv(m, "resize_layers.3", a, b, ph, pw, c, c, 3, 2, 1)) goto done;
            branch = b;
        } else if (i < 2) {
            snprintf(key, sizeof(key), "resize_layers.%d", i);
            if (dv_linear(m, key, a, b, (int)n, c, c * scale * scale)) goto done;
            dv_head_shuffle(b, a, ph, pw, c, scale);
        }
        snprintf(key, sizeof(key), "scratch.layer%d_rn", i + 1);
        if (dv_conv(m, key, branch, res, ih, iw, c, 64, 3, 1, 1)) goto done;
        if (i < 3 && dv_head_residual(m, i + 1, 1, res, skip, a, b, ih, iw)) goto done;
        if (dv_head_residual(m, i + 1, 2, res, NULL, a, b, ih, iw)) goto done;
        dv_head_resize(res, ih, iw, a, oh, ow, 64);
        snprintf(key, sizeof(key), "scratch.refinenet%d.out_conv", i + 1);
        if (dv_conv(m, key, a, i ? skip : b, oh, ow, 64, 64, 1, 1, 0)) goto done;
    }
    if (dv_conv(m, "scratch.output_conv1", b, a, ph * 8, pw * 8, 64, 32, 3, 1, 1))
        goto done;
    dv_head_resize(a, ph * 8, pw * 8, b, h, w, 32);
    if (dv_conv(m, "scratch.output_conv2.0", b, a, h, w, 32, 32, 3, 1, 1)) goto done;
    dv_head_relu(a, a, h * w * 32);
    if (dv_conv(m, "scratch.output_conv2.2", a, dst, h, w, 32, 1, 1, 1, 0)) goto done;
    dv_head_relu(dst, dst, h * w);
    status = 0;
done:
    free(a);
    return status;
}
