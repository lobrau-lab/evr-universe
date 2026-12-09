#ifndef EVR_API_H
#define EVR_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EVRHandle EVRHandle;

enum {
  EVR_OK = 0,
  EVR_ERROR = 1,
  EVR_INVALID_ARGUMENT = 2,
  EVR_BUFFER_TOO_SMALL = 3
};

EVRHandle *evr_init(const char *model_path, char *error, size_t error_capacity);
int evr_step(EVRHandle *handle, uint32_t token_id, float *logits,
             size_t logits_capacity, float *entropy, float *confidence);
int evr_reset(EVRHandle *handle);
int evr_save_state(EVRHandle *handle, void *output, size_t capacity,
                   size_t *written);
int evr_load_state(EVRHandle *handle, const void *input, size_t length);
int evr_hidden_state(const EVRHandle *handle, float *output, size_t capacity);
int evr_metal_available(const EVRHandle *handle);
uint32_t evr_vocab_size(const EVRHandle *handle);
uint32_t evr_hidden_size(const EVRHandle *handle);
void evr_free(EVRHandle *handle);

#ifdef __cplusplus
}
#endif

#endif
