// src/models/qwen4exp/kernels/s2_expert_grouped_fn.cu - the grouped expert built for Flash-Next's widths (dims.hpp).
#define HALO_DIMS halo::kernels::qwen4exp_dims::FlashNext
#define HALO_DIMS_NS v_fn
#include "s2_expert_grouped.cuh"
