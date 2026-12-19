/* MiDaS extension to the Kestrel v4 vision graph. Non-reentrant per model. */
#ifndef VLLM_DEPTH_H
#define VLLM_DEPTH_H
#include "vllm_yolo.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Load trusted, locally converted VQF only. Release using st_yolo_free. */
StYoloModel *st_depth_load(const char *path);
/* rgb: float RGB CHW in [0,1], input size from st_yolo_input_size.
 * out: relative inverse depth, H x W, larger values are nearer. */
int st_depth_forward(StYoloModel *m, const float *rgb, size_t rgb_count,
                     float *out, size_t out_count);
/* Last forward, actual kernel counts in order FP32, Q8 (including IME), IME. */
int st_depth_counts(const StYoloModel *m, int *fp32, int *q8, int *ime);
#ifdef __cplusplus
}
#endif
#endif
