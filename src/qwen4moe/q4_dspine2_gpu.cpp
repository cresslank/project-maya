// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Global registration slot for the GPU-accelerated Qwen4 DSpine2 drafter.

#include "q4_dspine2_gpu.h"

namespace q4 {
namespace {
const dspine2_gpu_ops * g_dspine2_gpu = nullptr;
}  // namespace

void set_dspine2_gpu(const dspine2_gpu_ops * ops) {
    g_dspine2_gpu = ops;
}

const dspine2_gpu_ops * dspine2_gpu() {
    return g_dspine2_gpu;
}

}  // namespace q4
