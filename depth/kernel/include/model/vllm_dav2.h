/* Depth Anything V2 Small. Not reentrant per model. */
#ifndef VLLM_DAV2_H
#define VLLM_DAV2_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct DV DV;
/* Load locally converted and validated VQF v4 only. */
DV *st_dav2_load(const char *path);
void st_dav2_free(DV *m);
int st_dav2_size(const DV *m,int *width,int *height);
/* Input ImageNet normalized RGB/HWC. Output float32 relative inverse depth. */
int st_dav2_forward(DV *m,const float *rgb,size_t n,float *out,size_t size);
/* Stats: Q8 calls, IME calls, F32 projections, encode/attention/decode ms,
 * optional seventh slot for dynamic IME attention products. */
int st_dav2_stats(const DV *m,double *stats,size_t n);
#ifdef __cplusplus
}
#endif
#endif
