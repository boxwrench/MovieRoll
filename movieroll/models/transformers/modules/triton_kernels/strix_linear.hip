// INT8 matrix layer for RDNA 3 and 3.5: out = (codes x weight) * code_scale * weight_scale + bias, in BF16.
// With gate and skip it writes skip + out * gate, rounded after each step like separate BF16 operations.
//
// One wave computes 16 ROW_BLOCKS x 16 COL_BLOCKS outputs over the whole inner dimension, held in registers. The matrix instruction
// wants its operands in both halves of the wave, but each half may order the inner dimension its own way, so each half loads 8 of
// 16 elements and takes the other 8 from the other half. Both operands are stored in the order they are read:
// [16 rows or outputs][inner group][inner half][row or output][8 inner].
#if __has_include(<hip/hip_runtime.h>)  // The runtime compiler has it built in.
#include <hip/hip_runtime.h>
#endif
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
#ifndef ROW_BLOCKS
#define ROW_BLOCKS 4
#endif
#ifndef COL_BLOCKS
#define COL_BLOCKS 4
#endif
// Waves per group, down and across.
#ifndef DOWN
#define DOWN 2
#endif
#ifndef ACROSS
#define ACROSS 16
#endif
#define UNROLL _Pragma("clang loop unroll(full)")

__device__ inline unsigned short to_bf16(float x) {
  const unsigned bits = __builtin_bit_cast(unsigned, x);
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
__device__ inline float from_bf16(unsigned short x) { return __builtin_bit_cast(float, (unsigned)x << 16); }

__device__ inline int swapped(int x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, true, false); }
__device__ inline v4i both_halves(v2i own) { return v4i{own.x, own.y, swapped(own.x), swapped(own.y)}; }

extern "C" __global__ __launch_bounds__(DOWN * ACROSS * 32) void linear(
    const signed char* __restrict__ codes, const float* __restrict__ code_scale, const signed char* __restrict__ weight,
    const float* __restrict__ weight_scale, const float* __restrict__ bias, unsigned short* __restrict__ out,
    const float* __restrict__ gate, const unsigned short* __restrict__ skip, int rows, int outputs, int inner, int gate_rows) {
  const int lane = threadIdx.x & 31, l = lane & 15, hi = lane >> 4, wave = threadIdx.x >> 5;
  const int row = (blockIdx.x * DOWN + wave / ACROSS) * 16 * ROW_BLOCKS;
  const int col = (blockIdx.y * ACROSS + wave % ACROSS) * 16 * COL_BLOCKS;
  if (row >= rows || col >= outputs) return;
  const v2i *a[ROW_BLOCKS], *b[COL_BLOCKS];
  UNROLL for (int r = 0; r < ROW_BLOCKS; r++) a[r] = (const v2i*)(codes + (long)(row + r * 16) * inner) + hi * 16 + l;
  UNROLL for (int c = 0; c < COL_BLOCKS; c++) b[c] = (const v2i*)(weight + (long)(col + c * 16) * inner) + hi * 16 + l;
  v8i acc[ROW_BLOCKS][COL_BLOCKS] = {};

  for (int k = 0; k < inner / 16; k++) {
    v4i x[ROW_BLOCKS], w[COL_BLOCKS];
    UNROLL for (int r = 0; r < ROW_BLOCKS; r++) x[r] = both_halves(a[r][k * 32]);
    UNROLL for (int c = 0; c < COL_BLOCKS; c++) w[c] = both_halves(b[c][k * 32]);
    UNROLL for (int r = 0; r < ROW_BLOCKS; r++)
      UNROLL for (int c = 0; c < COL_BLOCKS; c++)
        acc[r][c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x[r], true, w[c], acc[r][c], false);
  }

  float scale[COL_BLOCKS], shift[COL_BLOCKS];
  UNROLL for (int c = 0; c < COL_BLOCKS; c++) {
    scale[c] = weight_scale[col + c * 16 + l];
    shift[c] = bias ? bias[col + c * 16 + l] : 0.f;
  }
  UNROLL for (int r = 0; r < ROW_BLOCKS; r++)
    UNROLL for (int i = 0; i < 8; i++) {
      const int m = row + r * 16 + 2 * i + hi;
      if (m >= rows) continue;
      const float s = code_scale[m];
      unsigned short* o = out + (long)m * outputs + col + l;
      const unsigned short* before = skip + (long)m * outputs + col + l;
      const float* factor = gate + (long)(gate ? m / gate_rows : 0) * outputs + col + l;
      UNROLL for (int c = 0; c < COL_BLOCKS; c++) {
        unsigned short y = to_bf16(__builtin_fmaf((float)acc[r][c][i] * s, scale[c], shift[c]));
        if (gate) y = to_bf16(from_bf16(to_bf16(from_bf16(y) * factor[c * 16])) + from_bf16(before[c * 16]));
        o[c * 16] = y;
      }
    }
}
