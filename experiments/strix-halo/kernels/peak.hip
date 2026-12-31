// Register-only speed limit of the RDNA 3.5 matrix instructions. No memory traffic inside the loop.
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));

extern "C" __global__ void peak_i8(const v4i* in, v8i* out, int loops) {
  int lane = threadIdx.x & 31;
  v4i a[4], b = in[lane + 128];
  v8i c[4] = {};
  for (int i = 0; i < 4; i++) a[i] = in[lane + 32 * i];
  for (int n = 0; n < loops; n++)
    for (int i = 0; i < 4; i++) c[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[i], true, b, c[i], false);
  out[blockIdx.x * blockDim.x + threadIdx.x] = c[0] ^ c[1] ^ c[2] ^ c[3];
}

extern "C" __global__ void peak_f16(const v16h* in, v8f* out, int loops) {
  int lane = threadIdx.x & 31;
  v16h a[4], b = in[lane + 128];
  v8f c[4] = {};
  for (int i = 0; i < 4; i++) a[i] = in[lane + 32 * i];
  for (int n = 0; n < loops; n++)
    for (int i = 0; i < 4; i++) c[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b, c[i]);
  out[blockIdx.x * blockDim.x + threadIdx.x] = c[0] + c[1] + c[2] + c[3];
}
