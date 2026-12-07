#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "evr_api.h"
#include "evr_bin.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint64_t kMaxModelBytes = 8ULL * 1024 * 1024 * 1024;
constexpr uint64_t kMaxMetadataBytes = 64ULL * 1024 * 1024;
constexpr uint32_t kMaxVocabSize = 1U << 20;
constexpr uint32_t kMaxHiddenSize = 4096;

uint32_t readU32(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t readU64(const uint8_t *p) {
  return static_cast<uint64_t>(readU32(p)) |
         (static_cast<uint64_t>(readU32(p + 4)) << 32);
}

uint64_t align64(uint64_t value) {
  if (value > std::numeric_limits<uint64_t>::max() - 63) {
    throw std::runtime_error("file offset overflow");
  }
  return (value + 63) & ~uint64_t(63);
}

struct Tensor {
  std::vector<uint32_t> dimensions;
  std::vector<float> values;
};

struct ModelData {
  uint32_t vocabulary = 0;
  uint32_t hidden = 0;
  uint32_t layers = 1;
  uint32_t heads = 1;
  uint32_t headSize = 0;
  uint32_t stateSize = 0;
  bool legacy = false;
  std::unordered_map<std::string, Tensor> tensors;
};

uint32_t metadataUInt(const std::string &metadata, const std::string &key,
                      uint32_t fallback) {
  const std::string marker = "\"" + key + "\"";
  const size_t found = metadata.find(marker);
  if (found == std::string::npos) {
    return fallback;
  }
  size_t cursor = metadata.find(':', found + marker.size());
  if (cursor == std::string::npos) {
    throw std::runtime_error("invalid architecture metadata");
  }
  ++cursor;
  while (cursor < metadata.size() &&
         std::isspace(static_cast<unsigned char>(metadata[cursor]))) {
    ++cursor;
  }
  uint32_t value = 0;
  const auto parsed = std::from_chars(metadata.data() + cursor,
                                      metadata.data() + metadata.size(), value);
  if (parsed.ec != std::errc()) {
    throw std::runtime_error("invalid architecture metadata");
  }
  return value;
}

ModelData loadModel(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("cannot open model file");
  }
  const auto end = input.tellg();
  if (end < static_cast<std::streamoff>(EVR_BIN_HEADER_SIZE) ||
      static_cast<uint64_t>(end) > kMaxModelBytes) {
    throw std::runtime_error("model file has invalid size");
  }
  const size_t fileSize = static_cast<size_t>(end);
  std::vector<uint8_t> file(fileSize);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(file.data()), file.size())) {
    throw std::runtime_error("cannot read model file");
  }
  if (std::memcmp(file.data(), EVR_BIN_MAGIC, EVR_BIN_MAGIC_SIZE) != 0) {
    throw std::runtime_error("bad .evrbin magic or unsupported version");
  }
  const uint32_t headerBytes = readU32(file.data() + 4);
  const uint32_t flags = readU32(file.data() + 8);
  const uint32_t vocabulary = readU32(file.data() + 12);
  const uint32_t hidden = readU32(file.data() + 16);
  const uint32_t stateSize = readU32(file.data() + 20);
  const uint32_t layers = readU32(file.data() + 24);
  const uint32_t mergeCount = readU32(file.data() + 28);
  const uint32_t tensorCount = readU32(file.data() + 32);
  const uint64_t metadataBytes = readU64(file.data() + 36);
  const uint64_t payloadBytes = readU64(file.data() + 44);
  if (headerBytes != EVR_BIN_HEADER_SIZE || flags != 0 || vocabulary < 262 ||
      vocabulary > kMaxVocabSize || hidden == 0 || hidden > kMaxHiddenSize ||
      mergeCount > vocabulary - 262 || layers == 0 || layers > 32 ||
      tensorCount == 0 || tensorCount > 4096 || metadataBytes > kMaxMetadataBytes) {
    throw std::runtime_error("invalid .evrbin dimensions or header");
  }
  if (metadataBytes > fileSize - headerBytes) {
    throw std::runtime_error("truncated .evrbin metadata");
  }
  const uint64_t metadataEnd = headerBytes + metadataBytes;
  const uint64_t directoryStart = align64(metadataEnd);
  const uint64_t directoryBytes = static_cast<uint64_t>(tensorCount) * sizeof(EVRTensorEntry);
  if (directoryStart > fileSize || directoryBytes > fileSize - directoryStart) {
    throw std::runtime_error("truncated .evrbin tensor directory");
  }
  const uint64_t payloadStart = align64(directoryStart + directoryBytes);
  if (payloadStart > fileSize || payloadBytes != fileSize - payloadStart) {
    throw std::runtime_error("invalid .evrbin payload length");
  }
  std::string metadata(reinterpret_cast<const char *>(file.data() + headerBytes), metadataBytes);
  const auto first = metadata.find_first_not_of(" \t\r\n");
  const auto last = metadata.find_last_not_of(" \t\r\n");
  if (first == std::string::npos || metadata[first] != '{' || metadata[last] != '}') {
    throw std::runtime_error("invalid .evrbin metadata block");
  }
  const uint32_t metadataHidden = metadataUInt(metadata, "hidden_size", 0);
  const uint32_t metadataLayers = metadataUInt(metadata, "num_layers", layers);
  const uint32_t heads = metadataUInt(metadata, "num_heads", 1);
  const uint32_t headSize = metadataUInt(metadata, "head_size", hidden);
  const uint64_t expectedState = static_cast<uint64_t>(layers) * heads * headSize * headSize;
  if (metadataHidden != hidden || metadataLayers != layers || heads == 0 ||
      heads > hidden || headSize == 0 || hidden % heads != 0 ||
      headSize != hidden / heads || expectedState != stateSize) {
    throw std::runtime_error("inconsistent multi-head architecture metadata");
  }

  ModelData model;
  model.vocabulary = vocabulary;
  model.hidden = hidden;
  model.layers = layers;
  model.heads = heads;
  model.headSize = headSize;
  model.stateSize = stateSize;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (uint32_t index = 0; index < tensorCount; ++index) {
    const uint8_t *entry = file.data() + directoryStart + index * sizeof(EVRTensorEntry);
    const auto nul = std::find(entry, entry + EVR_BIN_TENSOR_NAME_SIZE, uint8_t(0));
    if (nul == entry || nul == entry + EVR_BIN_TENSOR_NAME_SIZE) {
      throw std::runtime_error("invalid tensor name");
    }
    std::string name(reinterpret_cast<const char *>(entry), nul - entry);
    if (std::any_of(name.begin(), name.end(), [](unsigned char ch) { return ch > 0x7f; })) {
      throw std::runtime_error("tensor name is not ASCII");
    }
    const uint32_t dtype = readU32(entry + 32);
    const uint32_t rank = readU32(entry + 36);
    const uint64_t offset = readU64(entry + 56);
    const uint64_t bytes = readU64(entry + 64);
    if (dtype != EVR_BIN_DTYPE_F32 || rank == 0 || rank > EVR_BIN_MAX_RANK ||
        offset % EVR_BIN_ALIGNMENT != 0 || offset < payloadStart ||
        offset > fileSize || bytes > fileSize - offset) {
      throw std::runtime_error("invalid tensor entry");
    }
    uint64_t elements = 1;
    std::vector<uint32_t> dimensions;
    for (uint32_t axis = 0; axis < EVR_BIN_MAX_RANK; ++axis) {
      const uint32_t dimension = readU32(entry + 40 + axis * 4);
      if (axis < rank) {
        if (dimension == 0 || elements > std::numeric_limits<uint64_t>::max() / dimension) {
          throw std::runtime_error("invalid tensor shape");
        }
        elements *= dimension;
        dimensions.push_back(dimension);
      } else if (dimension != 0) {
        throw std::runtime_error("nonzero unused tensor dimension");
      }
    }
    if (elements > std::numeric_limits<uint64_t>::max() / sizeof(float) ||
        bytes != elements * sizeof(float)) {
      throw std::runtime_error("tensor byte length does not match shape");
    }
    ranges.emplace_back(offset, offset + bytes);
    Tensor tensor;
    tensor.dimensions = std::move(dimensions);
    tensor.values.resize(elements);
    for (uint64_t i = 0; i < elements; ++i) {
      const uint32_t bits = readU32(file.data() + offset + i * sizeof(float));
      std::memcpy(&tensor.values[i], &bits, sizeof(bits));
      if (!std::isfinite(tensor.values[i])) {
        throw std::runtime_error("tensor contains non-finite values");
      }
    }
    if (!model.tensors.emplace(name, std::move(tensor)).second) {
      throw std::runtime_error("duplicate tensor name");
    }
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].first < ranges[i - 1].second) {
      throw std::runtime_error("overlapping tensor payloads");
    }
  }
  model.legacy = model.tensors.find("query.weight") != model.tensors.end();
  if (model.legacy && (layers != 1 || heads != 1)) {
    throw std::runtime_error("legacy EVR tensors require one layer and one head");
  }
  return model;
}

const Tensor &tensor(const ModelData &model, const std::string &name,
                     std::vector<uint32_t> expected) {
  const auto found = model.tensors.find(name);
  if (found == model.tensors.end() || found->second.dimensions != expected) {
    throw std::runtime_error("missing tensor or invalid shape: " + name);
  }
  return found->second;
}

std::vector<float> project(const ModelData &model, const std::string &name,
                           const std::vector<float> &input, uint32_t outputs) {
  const auto &weights = tensor(model, name + ".weight", {outputs, model.hidden});
  const auto &bias = tensor(model, name + ".bias", {outputs});
  std::vector<float> result(outputs);
  cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(outputs),
              static_cast<int>(model.hidden), 1.0f, weights.values.data(),
              static_cast<int>(model.hidden), input.data(), 1, 0.0f,
              result.data(), 1);
  for (uint32_t i = 0; i < outputs; ++i) {
    result[i] += bias.values[i];
  }
  return result;
}

float sigmoid(float value) {
  if (value >= 0.0f) {
    const float z = std::exp(-value);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(value);
  return z / (1.0f + z);
}

float softplus(float value) {
  return std::max(value, 0.0f) + std::log1p(std::exp(-std::fabs(value)));
}

class MetalUpdater {
 public:
  bool initialize(const ModelData &model) {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&evr_init), &info) == 0 || !info.dli_fname) {
      return false;
    }
    const auto shaderPath =
        std::filesystem::path(info.dli_fname).parent_path() / "shaders.metallib";
    NSString *path = [NSString stringWithUTF8String:shaderPath.string().c_str()];
    NSError *error = nil;
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
      return false;
    }
    library_ = [device_ newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!library_) {
      return false;
    }
    auto makePipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> function = [library_ newFunctionWithName:name];
      return function ? [device_ newComputePipelineStateWithFunction:function error:&error] : nil;
    };
    statePipeline_ = makePipeline(@"evr_outer_update");
    rmsNormPipeline_ = makePipeline(@"evr_rmsnorm");
    gemvPipeline_ = makePipeline(@"evr_gemv");
    queue_ = [device_ newCommandQueue];
    const std::string head = model.legacy ? "output" : "lm_head";
    const auto &weights = tensor(model, head + ".weight", {model.vocabulary, model.hidden});
    const auto &bias = tensor(model, head + ".bias", {model.vocabulary});
    outputWeights_ = [device_ newBufferWithBytes:weights.values.data()
                                           length:weights.values.size() * sizeof(float)
                                          options:MTLResourceStorageModeShared];
    outputBias_ = [device_ newBufferWithBytes:bias.values.data()
                                        length:bias.values.size() * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    vocabulary_ = model.vocabulary;
    hidden_ = model.hidden;
    ready_ = statePipeline_ != nil && rmsNormPipeline_ != nil &&
             gemvPipeline_ != nil && queue_ != nil &&
             outputWeights_ != nil && outputBias_ != nil;
    return ready_;
  }

  bool available() const {
    return ready_;
  }

  bool rmsNorm(const std::vector<float> &input, std::vector<float> &output) const {
    if (!available() || input.size() != hidden_ || output.size() != hidden_) {
      return false;
    }
    const size_t bytes = input.size() * sizeof(float);
    id<MTLBuffer> inputBuffer = [device_ newBufferWithBytes:input.data()
                                                      length:bytes
                                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> outputBuffer = [device_ newBufferWithLength:bytes
                                                      options:MTLResourceStorageModeShared];
    if (!inputBuffer || !outputBuffer) {
      return false;
    }
    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:rmsNormPipeline_];
    [encoder setBuffer:inputBuffer offset:0 atIndex:0];
    [encoder setBuffer:outputBuffer offset:0 atIndex:1];
    [encoder setBytes:&hidden_ length:sizeof(hidden_) atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(output.data(), outputBuffer.contents, bytes);
    return true;
  }

  bool gemvOutput(const std::vector<float> &input, float *output) const {
    if (!available() || input.size() != hidden_ || !output) {
      return false;
    }
    const size_t inputBytes = input.size() * sizeof(float);
    const size_t outputBytes = static_cast<size_t>(vocabulary_) * sizeof(float);
    id<MTLBuffer> inputBuffer = [device_ newBufferWithBytes:input.data()
                                                      length:inputBytes
                                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> outputBuffer = [device_ newBufferWithLength:outputBytes
                                                       options:MTLResourceStorageModeShared];
    if (!inputBuffer || !outputBuffer) {
      return false;
    }
    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:gemvPipeline_];
    [encoder setBuffer:outputWeights_ offset:0 atIndex:0];
    [encoder setBuffer:outputBias_ offset:0 atIndex:1];
    [encoder setBuffer:inputBuffer offset:0 atIndex:2];
    [encoder setBuffer:outputBuffer offset:0 atIndex:3];
    [encoder setBytes:&hidden_ length:sizeof(hidden_) atIndex:4];
    [encoder setBytes:&vocabulary_ length:sizeof(vocabulary_) atIndex:5];
    const NSUInteger width = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(vocabulary_, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(output, outputBuffer.contents, outputBytes);
    return true;
  }

  bool update(std::vector<float> &state, const std::vector<float> &decay,
              const std::vector<float> &delta, const std::vector<float> &key,
              const std::vector<float> &rate, uint32_t headSize,
              uint32_t headCount) const {
    const size_t vectorCount = static_cast<size_t>(headSize) * headCount;
    const size_t matrixCount = vectorCount * headSize;
    if (!available() || headSize == 0 || state.size() != matrixCount ||
        decay.size() != vectorCount || delta.size() != vectorCount ||
        key.size() != vectorCount || rate.size() != vectorCount) {
      return false;
    }
    const size_t matrixBytes = state.size() * sizeof(float);
    const size_t vectorBytes = vectorCount * sizeof(float);
    id<MTLBuffer> stateBuffer = [device_ newBufferWithBytes:state.data()
                                                       length:matrixBytes
                                                      options:MTLResourceStorageModeShared];
    id<MTLBuffer> decayBuffer = [device_ newBufferWithBytes:decay.data()
                                                       length:vectorBytes
                                                      options:MTLResourceStorageModeShared];
    id<MTLBuffer> deltaBuffer = [device_ newBufferWithBytes:delta.data()
                                                       length:vectorBytes
                                                      options:MTLResourceStorageModeShared];
    id<MTLBuffer> keyBuffer = [device_ newBufferWithBytes:key.data()
                                                     length:vectorBytes
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> rateBuffer = [device_ newBufferWithBytes:rate.data()
                                                      length:vectorBytes
                                                     options:MTLResourceStorageModeShared];
    if (!stateBuffer || !decayBuffer || !deltaBuffer || !keyBuffer || !rateBuffer) {
      return false;
    }
    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:statePipeline_];
    [encoder setBuffer:stateBuffer offset:0 atIndex:0];
    [encoder setBuffer:decayBuffer offset:0 atIndex:1];
    [encoder setBuffer:deltaBuffer offset:0 atIndex:2];
    [encoder setBuffer:keyBuffer offset:0 atIndex:3];
    [encoder setBuffer:rateBuffer offset:0 atIndex:4];
    [encoder setBytes:&headSize length:sizeof(headSize) atIndex:5];
    [encoder setBytes:&headCount length:sizeof(headCount) atIndex:6];
    const NSUInteger total = static_cast<NSUInteger>(state.size());
    const NSUInteger width = std::min<NSUInteger>(256, statePipeline_.maxTotalThreadsPerThreadgroup);
    [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(state.data(), stateBuffer.contents, matrixBytes);
    return true;
  }

 private:
  id<MTLDevice> device_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> statePipeline_ = nil;
  id<MTLComputePipelineState> rmsNormPipeline_ = nil;
  id<MTLComputePipelineState> gemvPipeline_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLBuffer> outputWeights_ = nil;
  id<MTLBuffer> outputBias_ = nil;
  uint32_t hidden_ = 0;
  uint32_t vocabulary_ = 0;
  bool ready_ = false;
};

}  // namespace

struct EVRHandle {
  ModelData model;
  std::vector<float> state;
  std::vector<float> previous;
  uint64_t steps = 0;
  MetalUpdater metal;
};

extern "C" EVRHandle *evr_init(const char *model_path, char *error,
                                size_t error_capacity) {
  auto setError = [error, error_capacity](const char *message) {
    if (error && error_capacity) {
      std::snprintf(error, error_capacity, "%s", message);
    }
  };
  if (!model_path || !*model_path) {
    setError("model path is required");
    return nullptr;
  }
  try {
    auto handle = std::make_unique<EVRHandle>();
    handle->model = loadModel(model_path);
    const uint32_t hidden = handle->model.hidden;
    const uint32_t vocabulary = handle->model.vocabulary;
    tensor(handle->model, "embedding.weight", {vocabulary, hidden});
    if (handle->model.legacy) {
      for (const char *name : {"query", "key", "value", "write_gate", "time_constant", "write_rate"}) {
        tensor(handle->model, std::string(name) + ".weight", {hidden, hidden});
        tensor(handle->model, std::string(name) + ".bias", {hidden});
      }
      tensor(handle->model, "output.weight", {vocabulary, hidden});
      tensor(handle->model, "output.bias", {vocabulary});
    } else {
      for (uint32_t layer = 0; layer < handle->model.layers; ++layer) {
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        for (const char *name : {"query", "key", "value", "write_gate", "time_constant", "write_rate", "output"}) {
          tensor(handle->model, prefix + name + ".weight", {hidden, hidden});
          tensor(handle->model, prefix + name + ".bias", {hidden});
        }
      }
      tensor(handle->model, "lm_head.weight", {vocabulary, hidden});
      tensor(handle->model, "lm_head.bias", {vocabulary});
    }
    handle->state.assign(handle->model.stateSize, 0.0f);
    handle->previous.assign(static_cast<size_t>(handle->model.layers) * hidden, 0.0f);
    handle->metal.initialize(handle->model);
    setError("");
    return handle.release();
  } catch (const std::exception &exception) {
    setError(exception.what());
    return nullptr;
  } catch (...) {
    setError("unknown model initialization error");
    return nullptr;
  }
}

extern "C" int evr_step(EVRHandle *handle, uint32_t token_id, float *logits,
                         size_t logits_capacity, float *entropy,
                         float *confidence) {
  if (!handle || !logits || logits_capacity < handle->model.vocabulary ||
      token_id >= handle->model.vocabulary) {
    return EVR_INVALID_ARGUMENT;
  }
  try {
    const uint32_t hidden = handle->model.hidden;
    const uint32_t vocabulary = handle->model.vocabulary;
    const uint32_t heads = handle->model.heads;
    const uint32_t headSize = handle->model.headSize;
    const auto &embedding = tensor(handle->model, "embedding.weight", {vocabulary, hidden});
    std::vector<float> embedded(hidden);
    std::copy_n(embedding.values.data() + static_cast<size_t>(token_id) * hidden, hidden, embedded.data());
    auto nextState = handle->state;
    auto nextPrevious = handle->previous;
    std::vector<float> current = embedded;
    for (uint32_t layer = 0; layer < handle->model.layers; ++layer) {
      std::vector<float> normalized(hidden);
      if (!handle->metal.rmsNorm(current, normalized) ||
          std::any_of(normalized.begin(), normalized.end(),
                      [](float value) { return !std::isfinite(value); })) {
        double squareSum = 0.0;
        for (float value : current) {
          squareSum += static_cast<double>(value) * value;
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(squareSum / hidden) + 1e-5f);
        for (uint32_t i = 0; i < hidden; ++i) {
          normalized[i] = current[i] * scale;
        }
      }
      const std::string prefix = handle->model.legacy ? "" : "layers." + std::to_string(layer) + ".";
      auto query = project(handle->model, prefix + "query", normalized, hidden);
      auto key = project(handle->model, prefix + "key", normalized, hidden);
      auto value = project(handle->model, prefix + "value", normalized, hidden);
      auto write = project(handle->model, prefix + "write_gate", normalized, hidden);
      auto tau = project(handle->model, prefix + "time_constant", normalized, hidden);
      auto rate = project(handle->model, prefix + "write_rate", normalized, hidden);
      const size_t vectorCount = static_cast<size_t>(heads) * headSize;
      const size_t matrixCount = vectorCount * headSize;
      const size_t stateOffset = static_cast<size_t>(layer) * matrixCount;
      std::vector<float> decay(vectorCount);
      std::vector<float> delta(vectorCount);
      std::vector<float> read(hidden, 0.0f);
      float surprise = 0.0f;
      const size_t previousOffset = static_cast<size_t>(layer) * hidden;
      for (uint32_t i = 0; i < hidden; ++i) {
        surprise += std::fabs(normalized[i] - handle->previous[previousOffset + i]);
      }
      surprise = std::clamp(surprise / hidden, 0.0f, 1.0f);
      for (uint32_t head = 0; head < heads; ++head) {
        const size_t vectorOffset = static_cast<size_t>(head) * headSize;
        const size_t headStateOffset = stateOffset + static_cast<size_t>(head) * headSize * headSize;
        cblas_sgemv(CblasRowMajor, CblasNoTrans, headSize, headSize, 1.0f,
                    nextState.data() + headStateOffset, headSize,
                    query.data() + vectorOffset, 1, 0.0f,
                    read.data() + vectorOffset, 1);
        for (uint32_t i = 0; i < headSize; ++i) {
          const size_t index = vectorOffset + i;
          write[index] = sigmoid(write[index]) * (0.1f + 0.9f * surprise);
          tau[index] = softplus(tau[index]) + 0.1f;
          decay[index] = std::exp(-1.0f / tau[index]);
          rate[index] = 0.1f * sigmoid(rate[index]);
          delta[index] = write[index] * (value[index] - read[index]);
        }
      }
      std::vector<float> layerState(nextState.begin() + stateOffset,
                                    nextState.begin() + stateOffset + matrixCount);
      if (!handle->metal.update(layerState, decay, delta, key, rate, headSize, heads)) {
        for (uint32_t head = 0; head < heads; ++head) {
          const size_t vectorOffset = static_cast<size_t>(head) * headSize;
          const size_t headStateOffset = static_cast<size_t>(head) * headSize * headSize;
          for (uint32_t row = 0; row < headSize; ++row) {
            for (uint32_t column = 0; column < headSize; ++column) {
              const size_t index = headStateOffset + static_cast<size_t>(row) * headSize + column;
              const size_t vectorIndex = vectorOffset + row;
              layerState[index] = std::clamp(
                  decay[vectorIndex] * layerState[index] +
                      rate[vectorIndex] * delta[vectorIndex] * key[vectorOffset + column],
                  -1.0f, 1.0f);
            }
          }
        }
      }
      std::copy(layerState.begin(), layerState.end(), nextState.begin() + stateOffset);
      if (handle->model.legacy) {
        for (uint32_t i = 0; i < hidden; ++i) {
          current[i] = std::tanh(normalized[i] + read[i]);
        }
      } else {
        auto output = project(handle->model, prefix + "output", read, hidden);
        for (uint32_t i = 0; i < hidden; ++i) {
          current[i] = std::tanh(normalized[i] + output[i]);
        }
      }
      std::copy(normalized.begin(), normalized.end(), nextPrevious.begin() + previousOffset);
    }
    const std::string headName = handle->model.legacy ? "output" : "lm_head";
    const auto &outputWeights = tensor(handle->model, headName + ".weight", {vocabulary, hidden});
    const auto &outputBias = tensor(handle->model, headName + ".bias", {vocabulary});
    if (!handle->metal.gemvOutput(current, logits)) {
      cblas_sgemv(CblasRowMajor, CblasNoTrans, vocabulary, hidden, 1.0f,
                  outputWeights.values.data(), hidden, current.data(), 1,
                  0.0f, logits, 1);
      for (uint32_t i = 0; i < vocabulary; ++i) {
        logits[i] += outputBias.values[i];
      }
    }
    float maximum = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < vocabulary; ++i) {
      if (!std::isfinite(logits[i])) {
        return EVR_ERROR;
      }
      maximum = std::max(maximum, logits[i]);
    }
    if (std::any_of(nextState.begin(), nextState.end(),
                    [](float value) { return !std::isfinite(value); })) {
      return EVR_ERROR;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < vocabulary; ++i) {
      sum += std::exp(static_cast<double>(logits[i] - maximum));
    }
    double entropyValue = 0.0;
    float maxProbability = 0.0f;
    for (uint32_t i = 0; i < vocabulary; ++i) {
      const double probability = std::exp(static_cast<double>(logits[i] - maximum)) / sum;
      entropyValue -= probability * std::log(std::max(probability, 1e-300));
      maxProbability = std::max(maxProbability, static_cast<float>(probability));
    }
    handle->state = std::move(nextState);
    handle->previous = std::move(nextPrevious);
    ++handle->steps;
    if (entropy) {
      *entropy = static_cast<float>(entropyValue);
    }
    if (confidence) {
      *confidence = maxProbability;
    }
    return EVR_OK;
  } catch (...) {
    return EVR_ERROR;
  }
}

extern "C" int evr_reset(EVRHandle *handle) {
  if (!handle) {
    return EVR_INVALID_ARGUMENT;
  }
  std::fill(handle->state.begin(), handle->state.end(), 0.0f);
  std::fill(handle->previous.begin(), handle->previous.end(), 0.0f);
  handle->steps = 0;
  return EVR_OK;
}

extern "C" int evr_save_state(EVRHandle *handle, void *output, size_t capacity,
                               size_t *written) {
  if (!handle || !written) {
    return EVR_INVALID_ARGUMENT;
  }
  const size_t headerBytes = 24;
  const size_t required = headerBytes + (handle->state.size() + handle->previous.size()) * sizeof(float);
  *written = required;
  if (!output || capacity < required) {
    return EVR_BUFFER_TOO_SMALL;
  }
  auto *bytes = static_cast<uint8_t *>(output);
  std::memcpy(bytes, "EVS\x02", 4);
  const uint32_t fields[] = {handle->model.hidden, handle->model.layers, handle->model.heads};
  for (size_t field = 0; field < 3; ++field) {
    for (int i = 0; i < 4; ++i) {
      bytes[4 + field * 4 + i] = static_cast<uint8_t>((fields[field] >> (8 * i)) & 0xff);
    }
  }
  for (int i = 0; i < 8; ++i) {
    bytes[16 + i] = static_cast<uint8_t>((handle->steps >> (8 * i)) & 0xff);
  }
  size_t offset = headerBytes;
  for (float value : handle->state) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    for (int i = 0; i < 4; ++i) {
      bytes[offset++] = static_cast<uint8_t>((bits >> (8 * i)) & 0xff);
    }
  }
  for (float value : handle->previous) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    for (int i = 0; i < 4; ++i) {
      bytes[offset++] = static_cast<uint8_t>((bits >> (8 * i)) & 0xff);
    }
  }
  return EVR_OK;
}

extern "C" int evr_load_state(EVRHandle *handle, const void *input, size_t length) {
  if (!handle || !input) {
    return EVR_INVALID_ARGUMENT;
  }
  const size_t headerBytes = 24;
  const size_t required = headerBytes + (handle->state.size() + handle->previous.size()) * sizeof(float);
  const auto *bytes = static_cast<const uint8_t *>(input);
  if (length != required || std::memcmp(bytes, "EVS\x02", 4) != 0 ||
      readU32(bytes + 4) != handle->model.hidden ||
      readU32(bytes + 8) != handle->model.layers ||
      readU32(bytes + 12) != handle->model.heads) {
    return EVR_INVALID_ARGUMENT;
  }
  std::vector<float> state(handle->state.size());
  std::vector<float> previous(handle->previous.size());
  size_t offset = headerBytes;
  auto loadValues = [&](std::vector<float> &values) {
    for (float &value : values) {
      const uint32_t bits = readU32(bytes + offset);
      offset += 4;
      std::memcpy(&value, &bits, sizeof(bits));
      if (!std::isfinite(value) || std::fabs(value) > 1.0e6f) {
        return false;
      }
    }
    return true;
  };
  if (!loadValues(state) || !loadValues(previous)) {
    return EVR_INVALID_ARGUMENT;
  }
  if (std::any_of(state.begin(), state.end(),
                  [](float value) { return std::fabs(value) > 1.0f; })) {
    return EVR_INVALID_ARGUMENT;
  }
  handle->state = std::move(state);
  handle->previous = std::move(previous);
  handle->steps = readU64(bytes + 16);
  return EVR_OK;
}

extern "C" uint32_t evr_vocab_size(const EVRHandle *handle) {
  return handle ? handle->model.vocabulary : 0;
}

extern "C" int evr_metal_available(const EVRHandle *handle) {
  return handle && handle->metal.available() ? 1 : 0;
}

extern "C" uint32_t evr_hidden_size(const EVRHandle *handle) {
  return handle ? handle->model.hidden : 0;
}

extern "C" void evr_free(EVRHandle *handle) { delete handle; }
