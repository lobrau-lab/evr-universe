#ifndef EVR_BIN_H
#define EVR_BIN_H

#include <stdint.h>

#define EVR_BIN_MAGIC "EVR\x01"
#define EVR_BIN_MAGIC_SIZE 4u
#define EVR_BIN_HEADER_SIZE 52u
#define EVR_BIN_TENSOR_NAME_SIZE 32u
#define EVR_BIN_ALIGNMENT 64u
#define EVR_BIN_DTYPE_F32 1u
#define EVR_BIN_DTYPE_I8 2u
#define EVR_BIN_MAX_RANK 4u

#pragma pack(push, 1)
typedef struct EVRBinHeader {
  char magic[EVR_BIN_MAGIC_SIZE];
  uint32_t header_bytes;
  uint32_t flags;
  uint32_t vocab_size;
  uint32_t hidden_size;
  uint32_t state_size;
  uint32_t num_layers;
  uint32_t num_merges;
  uint32_t tensor_count;
  uint64_t metadata_bytes;
  uint64_t payload_bytes;
} EVRBinHeader;

typedef struct EVRTensorEntry {
  char name[EVR_BIN_TENSOR_NAME_SIZE];
  uint32_t dtype;
  uint32_t rank;
  uint32_t dims[EVR_BIN_MAX_RANK];
  uint64_t offset;
  uint64_t bytes;
} EVRTensorEntry;
#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(EVRBinHeader) == EVR_BIN_HEADER_SIZE,
              "EVRBinHeader layout changed");
static_assert(sizeof(EVRTensorEntry) == 72,
              "EVRTensorEntry layout changed");
#else
_Static_assert(sizeof(EVRBinHeader) == EVR_BIN_HEADER_SIZE,
               "EVRBinHeader layout changed");
_Static_assert(sizeof(EVRTensorEntry) == 72,
               "EVRTensorEntry layout changed");
#endif

#endif
