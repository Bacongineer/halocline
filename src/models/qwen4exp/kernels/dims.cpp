// src/models/qwen4exp/kernels/dims.cpp - see include/halo/models/qwen4exp/kernels/dims.hpp.
#include "halo/models/qwen4exp/kernels/dims.hpp"

#include <atomic>

namespace halo::kernels {
namespace {
std::atomic<int> g_shape{(int) Qwen4Shape::FlashNext};
}  // namespace

Qwen4Shape active_shape() { return (Qwen4Shape) g_shape.load(std::memory_order_relaxed); }
void set_active_shape(Qwen4Shape s) { g_shape.store((int) s, std::memory_order_relaxed); }

}  // namespace halo::kernels
