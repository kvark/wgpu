// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
};

typedef float type_1[1];
metal::simdgroup_float8x8 NagaCooperativeLoad(const device float* ptr, int stride, bool is_row_major) {
    metal::simdgroup_float8x8 m;
    simdgroup_load(m, ptr, stride, 0, is_row_major);
    return m;
}

metal::simdgroup_float8x8 NagaCooperativeAdd(metal::simdgroup_float8x8 a, metal::simdgroup_float8x8 b) {
    metal::simdgroup_float8x8 d;
    d.thread_elements() = a.thread_elements() + b.thread_elements();
    return d;
}

metal::simdgroup_float8x8 NagaCooperativeSubtract(metal::simdgroup_float8x8 a, metal::simdgroup_float8x8 b) {
    metal::simdgroup_float8x8 d;
    d.thread_elements() = a.thread_elements() - b.thread_elements();
    return d;
}

metal::simdgroup_float8x8 NagaCooperativeScale(metal::simdgroup_float8x8 a, float b) {
    metal::simdgroup_float8x8 d;
    d.thread_elements() = a.thread_elements() * b;
    return d;
}


[[max_total_threads_per_threadgroup(64)]] kernel void main_(
  device type_1& ext [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    metal::simdgroup_float8x8 a = NagaCooperativeLoad(&ext[0], 8u, true);
    metal::simdgroup_float8x8 b = NagaCooperativeLoad(&ext[64], 8u, true);
    simdgroup_store(NagaCooperativeAdd(a, b), &ext[128], 8u, 0, true);
    simdgroup_store(NagaCooperativeSubtract(a, b), &ext[192], 8u, 0, true);
    simdgroup_store(NagaCooperativeScale(a, 2.0), &ext[256], 8u, 0, true);
    simdgroup_store(NagaCooperativeScale(b, 0.5), &ext[320], 8u, 0, true);
    return;
}
