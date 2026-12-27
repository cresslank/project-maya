// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// gpu/q4a_dspine2.h - device-neutral constants and POD descriptors for the
// Qwen4-35B-A3B DSpine2 GPU drafter (gpu/q4g_dspine2.cu).

#pragma once

#include <cstdint>

namespace q4_dsp2 {

constexpr int32_t H          = 2048;
constexpr int32_t NL         = 5;
constexpr int32_t B          = 7;
constexpr int32_t FFN        = 6144;
constexpr int32_t NQ         = 16;
constexpr int32_t NKV        = 2;
constexpr int32_t HD         = 256;
constexpr int32_t RD         = 64;
constexpr int32_t RD_HALF    = 32;
constexpr int32_t CONV_G     = 128;
constexpr int32_t CONV_PROJ  = 512;
constexpr int32_t GDN_HK     = 16;
constexpr int32_t GDN_HV     = 32;
constexpr int32_t GDN_HD     = 128;
constexpr int32_t GDN_KD     = GDN_HK * GDN_HD;  // 2048
constexpr int32_t GDN_VD     = GDN_HV * GDN_HD;  // 4096
constexpr int32_t GDN_KVD    = GDN_KD + GDN_VD;  // 6144
constexpr int32_t CORE_K     = 8192;
constexpr int32_t TOP_M      = 16;
constexpr int32_t QSP_RANK   = 384;
constexpr int32_t SPINE_DIM  = 512;
constexpr int32_t SPINE_H    = 8;
constexpr int32_t SPINE_HD   = SPINE_DIM / SPINE_H;  // 64
constexpr int32_t TAIL_FFN   = 4096;
constexpr int32_t K_CAND     = 1024;
constexpr int32_t K_SEL      = 2048;
constexpr int32_t W_LOC      = 512;
constexpr int32_t AUX_RANK   = 512;
constexpr int32_t SLOT_RANK  = 512;
constexpr int32_t N_AUX      = 5;
constexpr int32_t N_GDN_CAP  = 2;

}  // namespace q4_dsp2
