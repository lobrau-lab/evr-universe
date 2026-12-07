#include <metal_stdlib>
using namespace metal;

kernel void evr_outer_update(
    device float *state [[buffer(0)]],
    device const float *decay [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device const float *key [[buffer(3)]],
    device const float *rate [[buffer(4)]],
    constant uint &hidden [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  const uint count = hidden * hidden;
  if (index >= count) {
    return;
  }
  const uint row = index / hidden;
  const uint column = index % hidden;
  state[index] = clamp(
      decay[row] * state[index] + rate[row] * delta[row] * key[column],
      -1.0f, 1.0f);
}
