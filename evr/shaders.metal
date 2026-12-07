#include <metal_stdlib>
using namespace metal;

kernel void evr_rmsnorm(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant uint &hidden [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 threads_per_group [[threads_per_threadgroup]]) {
  threadgroup float partial[256];
  const uint lane_count = threads_per_group.x;
  float sum = 0.0f;
  for (uint index = lane; index < hidden; index += lane_count) {
    sum += input[index] * input[index];
  }
  partial[lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = lane_count / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      partial[lane] += partial[lane + stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0) {
    const float scale = rsqrt(partial[0] / float(hidden) + 1e-5f);
    for (uint index = 0; index < hidden; ++index) {
      output[index] = input[index] * scale;
    }
  }
}

kernel void evr_gemv(
    device const float *weights [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device const float *input [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &input_size [[buffer(4)]],
    constant uint &output_size [[buffer(5)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= output_size) {
    return;
  }
  float value = bias[row];
  for (uint column = 0; column < input_size; ++column) {
    value += weights[row * input_size + column] * input[column];
  }
  output[row] = value;
}

kernel void evr_outer_update(
    device float *state [[buffer(0)]],
    device const float *decay [[buffer(1)]],
    device const float *delta [[buffer(2)]],
    device const float *key [[buffer(3)]],
    device const float *rate [[buffer(4)]],
    constant uint &head_size [[buffer(5)]],
    constant uint &head_count [[buffer(6)]],
    uint index [[thread_position_in_grid]]) {
  const uint head_matrix = head_size * head_size;
  const uint count = head_count * head_matrix;
  if (index >= count) {
    return;
  }
  const uint head = index / head_matrix;
  const uint within_head = index % head_matrix;
  const uint row = within_head / head_size;
  const uint column = within_head % head_size;
  const uint vector_index = head * head_size + row;
  state[index] = clamp(
      decay[vector_index] * state[index] + rate[vector_index] * delta[vector_index] * key[head * head_size + column],
      -1.0f, 1.0f);
}
