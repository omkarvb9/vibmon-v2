// ml.h - C interface to the TensorFlow Lite Micro classifier (implemented in C++)
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int         ml_init(void);                 // 0 = ready, <0 = no model / error
int         ml_num_classes(void);
const char *ml_class_name(int i);
int         ml_predict(const float *features, float *probs);  // returns best class or <0
size_t      ml_arena_used(void);           // bytes of tensor arena actually used

#ifdef __cplusplus
}
#endif
