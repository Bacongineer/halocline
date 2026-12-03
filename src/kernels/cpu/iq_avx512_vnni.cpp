// The existing IQ4_NL rows with the AVX-512VL/VNNI encoding and unchanged 256-bit arithmetic.
#include "halo/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "halo/ggml/ggml_common.h"
#include "halo/log.hpp"
#include "halo/platform/compiler.hpp"

#include <immintrin.h>
#include <cmath>
#include <cstdlib>
#include <cstring>

#define HALO_IQ_VNNI 1
#define HALO_IQ_BMI2 1
#define HALO_IQ_DPBUSD _mm256_dpbusd_epi32
#define HALO_IQ_DPWSSD _mm256_dpwssd_epi32
#define HALO_IQ_EXPORT(name) name##_evex
#define HALO_IQ_DOWN_ONLY 1
#include "iq_avx2_rows.inc"
