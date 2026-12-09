#include "evr_api.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool condition, const char *message) {
  if (!condition) {
    std::fprintf(stderr, "test_kernel: %s\n", message);
    std::exit(1);
  }
}

int main(int argc, char **argv) {
  check(argc == 2, "usage: test_kernel model.evrbin");
  char error[512] = {};
  EVRHandle *handle = evr_init(argv[1], error, sizeof(error));
  if (!handle) {
    std::fprintf(stderr, "evr_init: %s\n", error);
    return 1;
  }
  check(evr_vocab_size(handle) >= 262, "vocabulary size");
  check(evr_hidden_size(handle) > 0, "hidden size");
  const int metal_available = evr_metal_available(handle);
  check(metal_available == 0 || metal_available == 1, "Metal availability result");
  std::printf("Metal compute available: %s\n", metal_available ? "yes" : "no (Accelerate fallback)");

  std::vector<float> first(evr_vocab_size(handle));
  float entropy_a = 0.0f;
  float confidence_a = 0.0f;
  check(evr_step(handle, 257, first.data(), first.size(), &entropy_a, &confidence_a) == EVR_OK,
        "first step");
  check(std::isfinite(entropy_a) && std::isfinite(confidence_a), "finite uncertainty");

  std::vector<float> hidden(evr_hidden_size(handle));
  check(evr_hidden_state(handle, hidden.data(), hidden.size()) == EVR_OK, "hidden state");
  for (float v : hidden) {
    check(std::isfinite(v), "finite hidden state");
  }

  size_t state_size = 0;
  check(evr_save_state(handle, nullptr, 0, &state_size) == EVR_BUFFER_TOO_SMALL,
        "state size query");
  std::vector<unsigned char> state(state_size);
  check(evr_save_state(handle, state.data(), state.size(), &state_size) == EVR_OK,
        "save state");

  std::vector<float> expected(evr_vocab_size(handle));
  check(evr_step(handle, 65, expected.data(), expected.size(), nullptr, nullptr) == EVR_OK,
        "step after snapshot");
  check(evr_load_state(handle, state.data(), state.size()) == EVR_OK, "restore state");
  std::vector<float> restored(evr_vocab_size(handle));
  check(evr_step(handle, 65, restored.data(), restored.size(), nullptr, nullptr) == EVR_OK,
        "repeat after restore");
  for (size_t i = 0; i < expected.size(); ++i) {
    check(std::fabs(expected[i] - restored[i]) < 1e-6f, "restored output must be deterministic");
  }

  check(evr_reset(handle) == EVR_OK, "reset");
  std::vector<float> reset_output(evr_vocab_size(handle));
  check(evr_step(handle, 257, reset_output.data(), reset_output.size(), nullptr, nullptr) == EVR_OK,
        "step after reset");
  for (size_t i = 0; i < first.size(); ++i) {
    check(std::fabs(first[i] - reset_output[i]) < 1e-6f, "reset output must be deterministic");
  }
  check(evr_step(handle, evr_vocab_size(handle), first.data(), first.size(), nullptr, nullptr) ==
            EVR_INVALID_ARGUMENT,
        "reject out-of-range token");
  evr_free(handle);
  return 0;
}
