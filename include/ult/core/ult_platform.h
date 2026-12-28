#ifndef ULT_CORE_ULT_PLATFORM_H
#define ULT_CORE_ULT_PLATFORM_H

#include <cstdint>
#include <cstddef>

// Shared library symbol visibility
#ifndef ULT_API
#if defined(_WIN32)
  #if defined(ULT_BUILD_SHARED) || defined(ULT_BUILDING_DLL)
    #define ULT_API __declspec(dllexport)
  #elif defined(ULT_USE_SHARED) || !defined(ULT_STATIC)
    #define ULT_API __declspec(dllimport)
  #else
    #define ULT_API
  #endif
#else
  #define ULT_API __attribute__((visibility("default")))
#endif
#endif

// Compile-time CUDA architecture capability flags (valid in device code)
#if defined(__CUDA_ARCH__)
  #define ULT_HAS_DP4A           (__CUDA_ARCH__ >= 610)
  #define ULT_HAS_SCOPED_ATOMICS (__CUDA_ARCH__ >= 700)
  #define ULT_HAS_SMEM_CARVEOUT  (__CUDA_ARCH__ >= 700)
  #define ULT_HAS_TENSOR_CORES   (__CUDA_ARCH__ >= 750)
  #define ULT_HAS_TANH_APPROX    (__CUDA_ARCH__ >= 750)
  #define ULT_HAS_FAST_FP16_MATH (__CUDA_ARCH__ >= 700) // GP104 sm_61 is 1:64 FP16x2!
  #define ULT_HAS_CP_ASYNC       (__CUDA_ARCH__ >= 800)
  #define ULT_HAS_REDUX_SYNC     (__CUDA_ARCH__ >= 800)
  #define ULT_HAS_BF16_CVT       (__CUDA_ARCH__ >= 800)
  #define ULT_HAS_AMPERE_MMA     (__CUDA_ARCH__ >= 800)
  #define ULT_MAX_CTA_SMEM_BYTES ((__CUDA_ARCH__ >= 800) ? 101376u : 49152u)
#else
  #define ULT_HAS_DP4A           0
  #define ULT_HAS_SCOPED_ATOMICS 0
  #define ULT_HAS_SMEM_CARVEOUT  0
  #define ULT_HAS_TENSOR_CORES   0
  #define ULT_HAS_TANH_APPROX    0
  #define ULT_HAS_FAST_FP16_MATH 0
  #define ULT_HAS_CP_ASYNC       0
  #define ULT_HAS_REDUX_SYNC     0
  #define ULT_HAS_BF16_CVT       0
  #define ULT_HAS_AMPERE_MMA     0
  #define ULT_MAX_CTA_SMEM_BYTES 49152u
#endif

#ifndef ULT_BUILD_HAS_AMPERE_TC
  #define ULT_BUILD_HAS_AMPERE_TC 1
#endif
#ifndef ULT_BUILD_MIN_AMPERE_ARCH
  #define ULT_BUILD_MIN_AMPERE_ARCH 80
#endif

#ifdef __cplusplus
namespace ult {
struct DeviceCaps {
  int cc_major = 0;
  int cc_minor = 0;
  int num_sms = 0;
  int l2_bytes = 0;
  int max_smem_per_block = 49152;
  int max_smem_per_block_optin = 49152;
  bool has_ampere_tc() const { return cc_major >= 8; }
  bool has_dp4a() const { return cc_major > 6 || (cc_major == 6 && cc_minor >= 1); }
  bool use_cs_streaming(size_t bytes) const { return bytes > static_cast<size_t>(l2_bytes); }
};
ULT_API const DeviceCaps& query_device_caps(int device = -1); // cached per device via cudaDeviceGetAttribute
ULT_API const DeviceCaps& current_device_caps();
inline bool can_use_ampere_tc(const DeviceCaps& caps) {
    if (ULT_BUILD_HAS_AMPERE_TC == 0 || ULT_BUILD_MIN_AMPERE_ARCH <= 0 || !caps.has_ampere_tc()) {
        return false;
    }
    const int cc = caps.cc_major * 10 + caps.cc_minor;
    return cc >= ULT_BUILD_MIN_AMPERE_ARCH;
}
inline bool can_use_ampere_tc() {
    return can_use_ampere_tc(current_device_caps());
}
} // namespace ult
#endif

#endif /* ULT_CORE_ULT_PLATFORM_H */
