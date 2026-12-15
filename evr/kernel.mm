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
#include <dispatch/dispatch.h>
#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

namespace {

constexpr uint64_t kMaxModelBytes = 32ULL * 1024 * 1024 * 1024;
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
  std::vector<int8_t> i8Values;
  bool isI8 = false;
};

struct ModelData {
  uint32_t vocabulary = 0;
  uint32_t hidden = 0;
  uint32_t layers = 1;
  uint32_t heads = 1;
  uint32_t headSize = 0;
  uint32_t ffnHidden = 0;
  uint32_t stateSize = 0;
  bool legacy = false;
  bool v2 = false;
  bool v3 = false;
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
      mergeCount > vocabulary - 262 || layers == 0 || layers > 48 ||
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
    if ((dtype != EVR_BIN_DTYPE_F32 && dtype != EVR_BIN_DTYPE_I8) ||
        rank == 0 || rank > EVR_BIN_MAX_RANK ||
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
    const size_t elemSize = (dtype == EVR_BIN_DTYPE_I8) ? sizeof(int8_t) : sizeof(float);
    if (elements > std::numeric_limits<uint64_t>::max() / elemSize ||
        bytes != elements * elemSize) {
      throw std::runtime_error("tensor byte length does not match shape");
    }
    ranges.emplace_back(offset, offset + bytes);
    Tensor tensor;
    tensor.dimensions = std::move(dimensions);
    if (dtype == EVR_BIN_DTYPE_I8) {
      tensor.isI8 = true;
      tensor.i8Values.resize(elements);
      std::memcpy(tensor.i8Values.data(), file.data() + offset, elements);
    } else {
      tensor.values.resize(elements);
      for (uint64_t i = 0; i < elements; ++i) {
        const uint32_t bits = readU32(file.data() + offset + i * sizeof(float));
        std::memcpy(&tensor.values[i], &bits, sizeof(bits));
        if (!std::isfinite(tensor.values[i])) {
          throw std::runtime_error("tensor contains non-finite values");
        }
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
  const auto gateIt = model.tensors.find("layers.0.mlp_gate.weight");
  if (!model.legacy && gateIt != model.tensors.end()) {
    if (gateIt->second.dimensions.size() != 2 || gateIt->second.dimensions[1] != hidden) {
      throw std::runtime_error("invalid EVRv2 mlp_gate shape");
    }
    model.v2 = true;
    model.ffnHidden = gateIt->second.dimensions[0];
    const uint32_t metaFfn = metadataUInt(metadata, "ffn_hidden_size", model.ffnHidden);
    if (metaFfn != model.ffnHidden) {
      throw std::runtime_error("ffn_hidden_size metadata mismatch");
    }
    if (model.tensors.find("layers.0.alpha_proj.weight") != model.tensors.end()) {
      model.v3 = true;
    }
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

std::string scaleTensorName(const std::string &weightName) {
  const std::string suffix = ".weight";
  if (weightName.size() > suffix.size() &&
      weightName.compare(weightName.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return weightName.substr(0, weightName.size() - suffix.size()) + ".s";
  }
  return weightName + ".s";
}

std::vector<float> project(const ModelData &model, const std::string &name,
                           const std::vector<float> &input, uint32_t outputs,
                           bool withBias = true) {
  const uint32_t inputs = static_cast<uint32_t>(input.size());
  const auto &weights = tensor(model, name + ".weight", {outputs, inputs});
  std::vector<float> result(outputs);
  if (weights.isI8) {
    const auto &scales = tensor(model, name + ".s", {outputs});
    const int8_t *wPtr = weights.i8Values.data();
    const float *inPtr = input.data();
    const float *sPtr = scales.values.data();
    float *outPtr = result.data();
    const size_t chunkRows = 64;
    const size_t numChunks = (outputs + chunkRows - 1) / chunkRows;
    dispatch_apply(numChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t chunkIdx) {
      const uint32_t rStart = static_cast<uint32_t>(chunkIdx * chunkRows);
      const uint32_t rEnd = std::min<uint32_t>(outputs, rStart + static_cast<uint32_t>(chunkRows));
      for (uint32_t r = rStart; r < rEnd; ++r) {
        const int8_t *rowPtr = wPtr + static_cast<size_t>(r) * inputs;
        uint32_t c = 0;
#if defined(__aarch64__) || defined(__arm64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (; c + 8 <= inputs; c += 8) {
          int8x8_t q8 = vld1_s8(rowPtr + c);
          int16x8_t q16 = vmovl_s8(q8);
          float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
          float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
          acc0 = vfmaq_f32(acc0, f0, vld1q_f32(inPtr + c));
          acc1 = vfmaq_f32(acc1, f1, vld1q_f32(inPtr + c + 4));
        }
        float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
        float acc = 0.0f;
#endif
        for (; c < inputs; ++c) {
          acc += static_cast<float>(rowPtr[c]) * inPtr[c];
        }
        outPtr[r] = acc * sPtr[r];
      }
    });
  } else {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(outputs),
                static_cast<int>(inputs), 1.0f, weights.values.data(),
                static_cast<int>(inputs), input.data(), 1, 0.0f,
                result.data(), 1);
  }
  if (withBias) {
    const auto &bias = tensor(model, name + ".bias", {outputs});
    for (uint32_t i = 0; i < outputs; ++i) {
      result[i] += bias.values[i];
    }
  }
  return result;
}

void rmsNormCPU(const std::vector<float> &input, std::vector<float> &output) {
  double squareSum = 0.0;
  for (float value : input) {
    squareSum += static_cast<double>(value) * value;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(squareSum / input.size()) + 1e-5f);
  for (size_t i = 0; i < input.size(); ++i) {
    output[i] = input[i] * scale;
  }
}

float sigmoid(float value) {
  if (value >= 0.0f) {
    const float z = std::exp(-value);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(value);
  return z / (1.0f + z);
}

float silu(float value) {
  return value * sigmoid(value);
}

float softplus(float value) {
  return std::max(value, 0.0f) + std::log1p(std::exp(-std::fabs(value)));
}

class MetalUpdater {
 public:
  struct WeightBuf {
    id<MTLBuffer> w = nil;
    id<MTLBuffer> scale = nil;
    bool isI8 = false;
    bool valid() const { return w != nil && (!isI8 || scale != nil); }
  };

  struct LayerBuffers {
    WeightBuf queryW, keyW, valueW, writeGateW, timeConstW, writeRateW, outputW;
    WeightBuf alphaW, betaW;
    WeightBuf mlpGateW, mlpUpW, mlpDownW;
    id<MTLBuffer> queryB = nil, keyB = nil, valueB = nil;
    id<MTLBuffer> writeGateB = nil, timeConstB = nil, writeRateB = nil, outputB = nil;
    id<MTLBuffer> alphaB = nil, betaB = nil;
  };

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
    gemvI8Pipeline_ = makePipeline(@"evr_gemv_i8");
    swigluPipeline_ = makePipeline(@"evr_swiglu");
    residualAddPipeline_ = makePipeline(@"evr_residual_add");
    queue_ = [device_ newCommandQueue];
    if (!statePipeline_ || !rmsNormPipeline_ || !gemvPipeline_ || !gemvI8Pipeline_ ||
        !swigluPipeline_ || !residualAddPipeline_ || !queue_) {
      return false;
    }

    auto makeBiasBuf = [&](const std::string &name, std::vector<uint32_t> shape) -> id<MTLBuffer> {
      const auto &t = tensor(model, name, std::move(shape));
      return [device_ newBufferWithBytes:t.values.data()
                                 length:t.values.size() * sizeof(float)
                                options:MTLResourceStorageModeShared];
    };
    auto makeWeightBuf = [&](const std::string &name, std::vector<uint32_t> shape) -> WeightBuf {
      WeightBuf wb;
      const auto &t = tensor(model, name, shape);
      if (t.isI8) {
        wb.isI8 = true;
        wb.w = [device_ newBufferWithBytes:t.i8Values.data()
                                    length:t.i8Values.size()
                                   options:MTLResourceStorageModeShared];
        const auto &sc = tensor(model, scaleTensorName(name), {shape[0]});
        wb.scale = [device_ newBufferWithBytes:sc.values.data()
                                        length:sc.values.size() * sizeof(float)
                                       options:MTLResourceStorageModeShared];
      } else {
        wb.w = [device_ newBufferWithBytes:t.values.data()
                                    length:t.values.size() * sizeof(float)
                                   options:MTLResourceStorageModeShared];
      }
      return wb;
    };

    vocabulary_ = model.vocabulary;
    hidden_ = model.hidden;
    heads_ = model.heads;
    ffnHidden_ = model.ffnHidden;
    v2_ = model.v2;
    v3_ = model.v3;
    legacy_ = model.legacy;

    const std::string head = model.legacy ? "output" : "lm_head";
    outputWeights_ = makeWeightBuf(head + ".weight", {vocabulary_, hidden_});
    outputBias_ = makeBiasBuf(head + ".bias", {vocabulary_});
    if (!outputWeights_.valid() || !outputBias_) {
      return false;
    }

    layerBuffers_.resize(model.layers);
    for (uint32_t l = 0; l < model.layers; ++l) {
      const std::string p = model.legacy ? "" : "layers." + std::to_string(l) + ".";
      auto &lb = layerBuffers_[l];
      if (model.v3) {
        lb.queryW = makeWeightBuf(p + "query.weight", {hidden_, hidden_});
        lb.keyW = makeWeightBuf(p + "key.weight", {hidden_, hidden_});
        lb.valueW = makeWeightBuf(p + "value.weight", {hidden_, hidden_});
        lb.outputW = makeWeightBuf(p + "output.weight", {hidden_, hidden_});
        lb.alphaW = makeWeightBuf(p + "alpha_proj.weight", {heads_, hidden_});
        lb.alphaB = makeBiasBuf(p + "alpha_proj.bias", {heads_});
        lb.betaW = makeWeightBuf(p + "beta_proj.weight", {heads_, hidden_});
        lb.betaB = makeBiasBuf(p + "beta_proj.bias", {heads_});
        lb.mlpGateW = makeWeightBuf(p + "mlp_gate.weight", {ffnHidden_, hidden_});
        lb.mlpUpW = makeWeightBuf(p + "mlp_up.weight", {ffnHidden_, hidden_});
        lb.mlpDownW = makeWeightBuf(p + "mlp_down.weight", {hidden_, ffnHidden_});
        if (!lb.queryW.valid() || !lb.keyW.valid() || !lb.valueW.valid() || !lb.outputW.valid() ||
            !lb.alphaW.valid() || !lb.alphaB || !lb.betaW.valid() || !lb.betaB ||
            !lb.mlpGateW.valid() || !lb.mlpUpW.valid() || !lb.mlpDownW.valid()) {
          return false;
        }
        continue;
      }
      lb.queryW = makeWeightBuf(p + "query.weight", {hidden_, hidden_});
      lb.queryB = makeBiasBuf(p + "query.bias", {hidden_});
      lb.keyW = makeWeightBuf(p + "key.weight", {hidden_, hidden_});
      lb.keyB = makeBiasBuf(p + "key.bias", {hidden_});
      lb.valueW = makeWeightBuf(p + "value.weight", {hidden_, hidden_});
      lb.valueB = makeBiasBuf(p + "value.bias", {hidden_});
      lb.writeGateW = makeWeightBuf(p + "write_gate.weight", {hidden_, hidden_});
      lb.writeGateB = makeBiasBuf(p + "write_gate.bias", {hidden_});
      lb.timeConstW = makeWeightBuf(p + "time_constant.weight", {hidden_, hidden_});
      lb.timeConstB = makeBiasBuf(p + "time_constant.bias", {hidden_});
      lb.writeRateW = makeWeightBuf(p + "write_rate.weight", {hidden_, hidden_});
      lb.writeRateB = makeBiasBuf(p + "write_rate.bias", {hidden_});
      if (!lb.queryW.valid() || !lb.queryB || !lb.keyW.valid() || !lb.keyB ||
          !lb.valueW.valid() || !lb.valueB || !lb.writeGateW.valid() || !lb.writeGateB ||
          !lb.timeConstW.valid() || !lb.timeConstB || !lb.writeRateW.valid() || !lb.writeRateB) {
        return false;
      }
      if (!model.legacy) {
        lb.outputW = makeWeightBuf(p + "output.weight", {hidden_, hidden_});
        lb.outputB = makeBiasBuf(p + "output.bias", {hidden_});
        if (!lb.outputW.valid() || !lb.outputB) {
          return false;
        }
      }
      if (model.v2) {
        lb.mlpGateW = makeWeightBuf(p + "mlp_gate.weight", {ffnHidden_, hidden_});
        lb.mlpUpW = makeWeightBuf(p + "mlp_up.weight", {ffnHidden_, hidden_});
        lb.mlpDownW = makeWeightBuf(p + "mlp_down.weight", {hidden_, ffnHidden_});
        if (!lb.mlpGateW.valid() || !lb.mlpUpW.valid() || !lb.mlpDownW.valid()) {
          return false;
        }
      }
    }

    const size_t hiddenBytes = static_cast<size_t>(hidden_) * sizeof(float);
    const size_t matrixBytes = static_cast<size_t>(model.heads) * model.headSize * model.headSize * sizeof(float);
    const size_t vocabBytes = static_cast<size_t>(vocabulary_) * sizeof(float);
    auto makeScratch = [&](size_t bytes) -> id<MTLBuffer> {
      return [device_ newBufferWithLength:std::max<size_t>(bytes, 4) options:MTLResourceStorageModeShared];
    };
    inputBuf_ = makeScratch(hiddenBytes);
    normBuf_ = makeScratch(hiddenBytes);
    qBuf_ = makeScratch(hiddenBytes);
    kBuf_ = makeScratch(hiddenBytes);
    vBuf_ = makeScratch(hiddenBytes);
    wBuf_ = makeScratch(hiddenBytes);
    tBuf_ = makeScratch(hiddenBytes);
    rBuf_ = makeScratch(hiddenBytes);
    readBuf_ = makeScratch(hiddenBytes);
    outBuf_ = makeScratch(hiddenBytes);
    resBuf_ = makeScratch(hiddenBytes);
    decayBuf_ = makeScratch(hiddenBytes);
    deltaBuf_ = makeScratch(hiddenBytes);
    rateBuf_ = makeScratch(hiddenBytes);
    stateBuf_ = makeScratch(matrixBytes);
    logitsBuf_ = makeScratch(vocabBytes);
    dummyBiasBuf_ = makeScratch(sizeof(float));
    if (model.v2) {
      const size_t ffnBytes = static_cast<size_t>(ffnHidden_) * sizeof(float);
      mlpNormBuf_ = makeScratch(hiddenBytes);
      mlpGateBuf_ = makeScratch(ffnBytes);
      mlpUpBuf_ = makeScratch(ffnBytes);
      mlpActBuf_ = makeScratch(ffnBytes);
      mlpDownBuf_ = makeScratch(hiddenBytes);
    }

    ready_ = inputBuf_ && normBuf_ && qBuf_ && kBuf_ && vBuf_ && wBuf_ && tBuf_ && rBuf_ &&
             readBuf_ && outBuf_ && resBuf_ && decayBuf_ && deltaBuf_ && rateBuf_ &&
             stateBuf_ && logitsBuf_ && dummyBiasBuf_ &&
             (!model.v2 || (mlpNormBuf_ && mlpGateBuf_ && mlpUpBuf_ && mlpActBuf_ && mlpDownBuf_));
    return ready_;
  }

  bool available() const { return ready_; }

  bool projectLayerInputs(uint32_t layer, const std::vector<float> &current,
                          std::vector<float> &normalized,
                          std::vector<float> &q, std::vector<float> &k,
                          std::vector<float> &v, std::vector<float> &w,
                          std::vector<float> &t, std::vector<float> &r) const {
    if (!available() || layer >= layerBuffers_.size() || current.size() != hidden_) {
      return false;
    }
    const size_t bytes = static_cast<size_t>(hidden_) * sizeof(float);
    std::memcpy(inputBuf_.contents, current.data(), bytes);
    const auto &lb = layerBuffers_[layer];

    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];

    [enc setComputePipelineState:rmsNormPipeline_];
    [enc setBuffer:inputBuf_ offset:0 atIndex:0];
    [enc setBuffer:normBuf_ offset:0 atIndex:1];
    [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    auto encodeGemv = [&](const WeightBuf &wb, id<MTLBuffer> bBuf, id<MTLBuffer> outBuf) {
      const uint32_t hasBias = 1;
      if (wb.isI8) {
        [enc setComputePipelineState:gemvI8Pipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:wb.scale offset:0 atIndex:1];
        [enc setBuffer:bBuf offset:0 atIndex:2];
        [enc setBuffer:normBuf_ offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:5];
        [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:6];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:7];
        const NSUInteger width = std::min<NSUInteger>(256, gemvI8Pipeline_.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(hidden_, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      } else {
        [enc setComputePipelineState:gemvPipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:bBuf offset:0 atIndex:1];
        [enc setBuffer:normBuf_ offset:0 atIndex:2];
        [enc setBuffer:outBuf offset:0 atIndex:3];
        [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:4];
        [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:5];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:6];
        const NSUInteger width = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(hidden_, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      }
    };

    encodeGemv(lb.queryW, lb.queryB, qBuf_);
    encodeGemv(lb.keyW, lb.keyB, kBuf_);
    encodeGemv(lb.valueW, lb.valueB, vBuf_);
    encodeGemv(lb.writeGateW, lb.writeGateB, wBuf_);
    encodeGemv(lb.timeConstW, lb.timeConstB, tBuf_);
    encodeGemv(lb.writeRateW, lb.writeRateB, rBuf_);

    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(normalized.data(), normBuf_.contents, bytes);
    std::memcpy(q.data(), qBuf_.contents, bytes);
    std::memcpy(k.data(), kBuf_.contents, bytes);
    std::memcpy(v.data(), vBuf_.contents, bytes);
    std::memcpy(w.data(), wBuf_.contents, bytes);
    std::memcpy(t.data(), tBuf_.contents, bytes);
    std::memcpy(r.data(), rBuf_.contents, bytes);
    return true;
  }

  bool finishLayerAndUpdateState(uint32_t layer, std::vector<float> &layerState,
                                 const std::vector<float> &decay,
                                 const std::vector<float> &delta,
                                 const std::vector<float> &key,
                                 const std::vector<float> &rate,
                                 const std::vector<float> &read,
                                 const std::vector<float> &residualBase,
                                 std::vector<float> &nextHidden,
                                 uint32_t headSize, uint32_t headCount) const {
    const size_t hiddenBytes = static_cast<size_t>(hidden_) * sizeof(float);
    const size_t matrixBytes = layerState.size() * sizeof(float);
    if (!available() || layer >= layerBuffers_.size() || headSize == 0 ||
        read.size() != hidden_ || residualBase.size() != hidden_ || nextHidden.size() != hidden_) {
      return false;
    }
    std::memcpy(stateBuf_.contents, layerState.data(), matrixBytes);
    std::memcpy(decayBuf_.contents, decay.data(), hiddenBytes);
    std::memcpy(deltaBuf_.contents, delta.data(), hiddenBytes);
    std::memcpy(kBuf_.contents, key.data(), hiddenBytes);
    std::memcpy(rateBuf_.contents, rate.data(), hiddenBytes);
    std::memcpy(readBuf_.contents, read.data(), hiddenBytes);
    std::memcpy(inputBuf_.contents, residualBase.data(), hiddenBytes);

    const auto &lb = layerBuffers_[layer];
    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];

    [enc setComputePipelineState:statePipeline_];
    [enc setBuffer:stateBuf_ offset:0 atIndex:0];
    [enc setBuffer:decayBuf_ offset:0 atIndex:1];
    [enc setBuffer:deltaBuf_ offset:0 atIndex:2];
    [enc setBuffer:kBuf_ offset:0 atIndex:3];
    [enc setBuffer:rateBuf_ offset:0 atIndex:4];
    [enc setBytes:&headSize length:sizeof(headSize) atIndex:5];
    [enc setBytes:&headCount length:sizeof(headCount) atIndex:6];
    const NSUInteger total = static_cast<NSUInteger>(layerState.size());
    const NSUInteger stateWidth = std::min<NSUInteger>(256, statePipeline_.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(total, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stateWidth, 1, 1)];

    auto dispatchGemv = [&](const WeightBuf &wb, id<MTLBuffer> bBuf, id<MTLBuffer> inBuf,
                            id<MTLBuffer> outBuf, uint32_t inSize, uint32_t outSize, uint32_t hasBias) {
      if (wb.isI8) {
        const NSUInteger w = std::min<NSUInteger>(256, gemvI8Pipeline_.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:gemvI8Pipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:wb.scale offset:0 atIndex:1];
        [enc setBuffer:bBuf offset:0 atIndex:2];
        [enc setBuffer:inBuf offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        [enc setBytes:&inSize length:sizeof(inSize) atIndex:5];
        [enc setBytes:&outSize length:sizeof(outSize) atIndex:6];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(outSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      } else {
        const NSUInteger w = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:gemvPipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:bBuf offset:0 atIndex:1];
        [enc setBuffer:inBuf offset:0 atIndex:2];
        [enc setBuffer:outBuf offset:0 atIndex:3];
        [enc setBytes:&inSize length:sizeof(inSize) atIndex:4];
        [enc setBytes:&outSize length:sizeof(outSize) atIndex:5];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(outSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      }
    };

    if (v2_) {
      const NSUInteger gemvWidth = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
      dispatchGemv(lb.outputW, lb.outputB, readBuf_, outBuf_, hidden_, hidden_, 1);

      [enc setComputePipelineState:residualAddPipeline_];
      [enc setBuffer:inputBuf_ offset:0 atIndex:0];
      [enc setBuffer:outBuf_ offset:0 atIndex:1];
      [enc setBuffer:resBuf_ offset:0 atIndex:2];
      [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(hidden_, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(gemvWidth, 1, 1)];

      [enc setComputePipelineState:rmsNormPipeline_];
      [enc setBuffer:resBuf_ offset:0 atIndex:0];
      [enc setBuffer:mlpNormBuf_ offset:0 atIndex:1];
      [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      dispatchGemv(lb.mlpGateW, dummyBiasBuf_, mlpNormBuf_, mlpGateBuf_, hidden_, ffnHidden_, 0);
      dispatchGemv(lb.mlpUpW, dummyBiasBuf_, mlpNormBuf_, mlpUpBuf_, hidden_, ffnHidden_, 0);

      [enc setComputePipelineState:swigluPipeline_];
      [enc setBuffer:mlpGateBuf_ offset:0 atIndex:0];
      [enc setBuffer:mlpUpBuf_ offset:0 atIndex:1];
      [enc setBuffer:mlpActBuf_ offset:0 atIndex:2];
      [enc setBytes:&ffnHidden_ length:sizeof(ffnHidden_) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(ffnHidden_, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(gemvWidth, 1, 1)];

      dispatchGemv(lb.mlpDownW, dummyBiasBuf_, mlpActBuf_, mlpDownBuf_, ffnHidden_, hidden_, 0);

      [enc setComputePipelineState:residualAddPipeline_];
      [enc setBuffer:resBuf_ offset:0 atIndex:0];
      [enc setBuffer:mlpDownBuf_ offset:0 atIndex:1];
      [enc setBuffer:outBuf_ offset:0 atIndex:2];
      [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(hidden_, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(gemvWidth, 1, 1)];
    }

    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(layerState.data(), stateBuf_.contents, matrixBytes);
    if (v2_) {
      std::memcpy(nextHidden.data(), outBuf_.contents, hiddenBytes);
    }
    return true;
  }

  bool projectV3Inputs(uint32_t layer, const std::vector<float> &current,
                       std::vector<float> &q, std::vector<float> &k,
                       std::vector<float> &v, std::vector<float> &alphaLogits,
                       std::vector<float> &betaLogits) const {
    if (!available() || !v3_ || layer >= layerBuffers_.size() || current.size() != hidden_) {
      return false;
    }
    const size_t hiddenBytes = static_cast<size_t>(hidden_) * sizeof(float);
    const size_t headBytes = static_cast<size_t>(heads_) * sizeof(float);
    std::memcpy(inputBuf_.contents, current.data(), hiddenBytes);
    const auto &lb = layerBuffers_[layer];

    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];

    [enc setComputePipelineState:rmsNormPipeline_];
    [enc setBuffer:inputBuf_ offset:0 atIndex:0];
    [enc setBuffer:normBuf_ offset:0 atIndex:1];
    [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    auto encodeGemv = [&](const WeightBuf &wb, id<MTLBuffer> bBuf, id<MTLBuffer> outBuf,
                          uint32_t outSize, uint32_t hasBias) {
      if (wb.isI8) {
        const NSUInteger width = std::min<NSUInteger>(256, gemvI8Pipeline_.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:gemvI8Pipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:wb.scale offset:0 atIndex:1];
        [enc setBuffer:bBuf offset:0 atIndex:2];
        [enc setBuffer:normBuf_ offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:5];
        [enc setBytes:&outSize length:sizeof(outSize) atIndex:6];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(outSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      } else {
        const NSUInteger width = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:gemvPipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:bBuf offset:0 atIndex:1];
        [enc setBuffer:normBuf_ offset:0 atIndex:2];
        [enc setBuffer:outBuf offset:0 atIndex:3];
        [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:4];
        [enc setBytes:&outSize length:sizeof(outSize) atIndex:5];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(outSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      }
    };

    encodeGemv(lb.queryW, dummyBiasBuf_, qBuf_, hidden_, 0);
    encodeGemv(lb.keyW, dummyBiasBuf_, kBuf_, hidden_, 0);
    encodeGemv(lb.valueW, dummyBiasBuf_, vBuf_, hidden_, 0);
    encodeGemv(lb.alphaW, lb.alphaB, wBuf_, heads_, 1);
    encodeGemv(lb.betaW, lb.betaB, tBuf_, heads_, 1);

    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(q.data(), qBuf_.contents, hiddenBytes);
    std::memcpy(k.data(), kBuf_.contents, hiddenBytes);
    std::memcpy(v.data(), vBuf_.contents, hiddenBytes);
    std::memcpy(alphaLogits.data(), wBuf_.contents, headBytes);
    std::memcpy(betaLogits.data(), tBuf_.contents, headBytes);
    return true;
  }

  bool finishV3Layer(uint32_t layer, const std::vector<float> &read,
                     const std::vector<float> &residualBase,
                     std::vector<float> &nextHidden) const {
    if (!available() || !v3_ || layer >= layerBuffers_.size() ||
        read.size() != hidden_ || residualBase.size() != hidden_ || nextHidden.size() != hidden_) {
      return false;
    }
    const size_t hiddenBytes = static_cast<size_t>(hidden_) * sizeof(float);
    std::memcpy(readBuf_.contents, read.data(), hiddenBytes);
    std::memcpy(inputBuf_.contents, residualBase.data(), hiddenBytes);
    const auto &lb = layerBuffers_[layer];

    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];

    auto dispatchGemv = [&](const WeightBuf &wb, id<MTLBuffer> inBuf, id<MTLBuffer> outBuf,
                            uint32_t inSize, uint32_t outSize) {
      const uint32_t hasBias = 0;
      if (wb.isI8) {
        const NSUInteger w = std::min<NSUInteger>(256, gemvI8Pipeline_.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:gemvI8Pipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:wb.scale offset:0 atIndex:1];
        [enc setBuffer:dummyBiasBuf_ offset:0 atIndex:2];
        [enc setBuffer:inBuf offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        [enc setBytes:&inSize length:sizeof(inSize) atIndex:5];
        [enc setBytes:&outSize length:sizeof(outSize) atIndex:6];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(outSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      } else {
        const NSUInteger w = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:gemvPipeline_];
        [enc setBuffer:wb.w offset:0 atIndex:0];
        [enc setBuffer:dummyBiasBuf_ offset:0 atIndex:1];
        [enc setBuffer:inBuf offset:0 atIndex:2];
        [enc setBuffer:outBuf offset:0 atIndex:3];
        [enc setBytes:&inSize length:sizeof(inSize) atIndex:4];
        [enc setBytes:&outSize length:sizeof(outSize) atIndex:5];
        [enc setBytes:&hasBias length:sizeof(hasBias) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(outSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      }
    };

    const NSUInteger gemvWidth = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
    dispatchGemv(lb.outputW, readBuf_, outBuf_, hidden_, hidden_);

    [enc setComputePipelineState:residualAddPipeline_];
    [enc setBuffer:inputBuf_ offset:0 atIndex:0];
    [enc setBuffer:outBuf_ offset:0 atIndex:1];
    [enc setBuffer:resBuf_ offset:0 atIndex:2];
    [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(hidden_, 1, 1) threadsPerThreadgroup:MTLSizeMake(gemvWidth, 1, 1)];

    [enc setComputePipelineState:rmsNormPipeline_];
    [enc setBuffer:resBuf_ offset:0 atIndex:0];
    [enc setBuffer:mlpNormBuf_ offset:0 atIndex:1];
    [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    dispatchGemv(lb.mlpGateW, mlpNormBuf_, mlpGateBuf_, hidden_, ffnHidden_);
    dispatchGemv(lb.mlpUpW, mlpNormBuf_, mlpUpBuf_, hidden_, ffnHidden_);

    [enc setComputePipelineState:swigluPipeline_];
    [enc setBuffer:mlpGateBuf_ offset:0 atIndex:0];
    [enc setBuffer:mlpUpBuf_ offset:0 atIndex:1];
    [enc setBuffer:mlpActBuf_ offset:0 atIndex:2];
    [enc setBytes:&ffnHidden_ length:sizeof(ffnHidden_) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(ffnHidden_, 1, 1) threadsPerThreadgroup:MTLSizeMake(gemvWidth, 1, 1)];

    dispatchGemv(lb.mlpDownW, mlpActBuf_, mlpDownBuf_, ffnHidden_, hidden_);

    [enc setComputePipelineState:residualAddPipeline_];
    [enc setBuffer:resBuf_ offset:0 atIndex:0];
    [enc setBuffer:mlpDownBuf_ offset:0 atIndex:1];
    [enc setBuffer:outBuf_ offset:0 atIndex:2];
    [enc setBytes:&hidden_ length:sizeof(hidden_) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(hidden_, 1, 1) threadsPerThreadgroup:MTLSizeMake(gemvWidth, 1, 1)];

    [enc endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(nextHidden.data(), outBuf_.contents, hiddenBytes);
    return true;
  }

  bool gemvOutput(const std::vector<float> &input, float *output) const {
    if (!available() || input.size() != hidden_ || !output) {
      return false;
    }
    const size_t inputBytes = input.size() * sizeof(float);
    const size_t outputBytes = static_cast<size_t>(vocabulary_) * sizeof(float);
    std::memcpy(inputBuf_.contents, input.data(), inputBytes);
    const uint32_t hasBias = 1;
    id<MTLCommandBuffer> command = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (outputWeights_.isI8) {
      [encoder setComputePipelineState:gemvI8Pipeline_];
      [encoder setBuffer:outputWeights_.w offset:0 atIndex:0];
      [encoder setBuffer:outputWeights_.scale offset:0 atIndex:1];
      [encoder setBuffer:outputBias_ offset:0 atIndex:2];
      [encoder setBuffer:inputBuf_ offset:0 atIndex:3];
      [encoder setBuffer:logitsBuf_ offset:0 atIndex:4];
      [encoder setBytes:&hidden_ length:sizeof(hidden_) atIndex:5];
      [encoder setBytes:&vocabulary_ length:sizeof(vocabulary_) atIndex:6];
      [encoder setBytes:&hasBias length:sizeof(hasBias) atIndex:7];
      const NSUInteger width = std::min<NSUInteger>(256, gemvI8Pipeline_.maxTotalThreadsPerThreadgroup);
      [encoder dispatchThreads:MTLSizeMake(vocabulary_, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    } else {
      [encoder setComputePipelineState:gemvPipeline_];
      [encoder setBuffer:outputWeights_.w offset:0 atIndex:0];
      [encoder setBuffer:outputBias_ offset:0 atIndex:1];
      [encoder setBuffer:inputBuf_ offset:0 atIndex:2];
      [encoder setBuffer:logitsBuf_ offset:0 atIndex:3];
      [encoder setBytes:&hidden_ length:sizeof(hidden_) atIndex:4];
      [encoder setBytes:&vocabulary_ length:sizeof(vocabulary_) atIndex:5];
      [encoder setBytes:&hasBias length:sizeof(hasBias) atIndex:6];
      const NSUInteger width = std::min<NSUInteger>(256, gemvPipeline_.maxTotalThreadsPerThreadgroup);
      [encoder dispatchThreads:MTLSizeMake(vocabulary_, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      return false;
    }
    std::memcpy(output, logitsBuf_.contents, outputBytes);
    return true;
  }

 private:
  id<MTLDevice> device_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> statePipeline_ = nil;
  id<MTLComputePipelineState> rmsNormPipeline_ = nil;
  id<MTLComputePipelineState> gemvPipeline_ = nil;
  id<MTLComputePipelineState> gemvI8Pipeline_ = nil;
  id<MTLComputePipelineState> swigluPipeline_ = nil;
  id<MTLComputePipelineState> residualAddPipeline_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  WeightBuf outputWeights_;
  id<MTLBuffer> outputBias_ = nil;
  std::vector<LayerBuffers> layerBuffers_;
  id<MTLBuffer> inputBuf_ = nil, normBuf_ = nil;
  id<MTLBuffer> qBuf_ = nil, kBuf_ = nil, vBuf_ = nil, wBuf_ = nil, tBuf_ = nil, rBuf_ = nil;
  id<MTLBuffer> readBuf_ = nil, outBuf_ = nil, resBuf_ = nil;
  id<MTLBuffer> decayBuf_ = nil, deltaBuf_ = nil, rateBuf_ = nil, stateBuf_ = nil;
  id<MTLBuffer> mlpNormBuf_ = nil, mlpGateBuf_ = nil, mlpUpBuf_ = nil, mlpActBuf_ = nil, mlpDownBuf_ = nil;
  id<MTLBuffer> logitsBuf_ = nil, dummyBiasBuf_ = nil;
  uint32_t hidden_ = 0;
  uint32_t heads_ = 1;
  uint32_t ffnHidden_ = 0;
  uint32_t vocabulary_ = 0;
  bool v2_ = false;
  bool v3_ = false;
  bool legacy_ = false;
  bool ready_ = false;
};

}  // namespace

struct EVRHandle {
  ModelData model;
  std::vector<float> state;
  std::vector<float> previous;
  std::vector<float> lastHidden;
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
    } else if (handle->model.v3) {
      const uint32_t heads = handle->model.heads;
      const uint32_t ffn = handle->model.ffnHidden;
      for (uint32_t layer = 0; layer < handle->model.layers; ++layer) {
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        for (const char *name : {"query", "key", "value", "output"}) {
          tensor(handle->model, prefix + name + ".weight", {hidden, hidden});
        }
        tensor(handle->model, prefix + "alpha_proj.weight", {heads, hidden});
        tensor(handle->model, prefix + "alpha_proj.bias", {heads});
        tensor(handle->model, prefix + "beta_proj.weight", {heads, hidden});
        tensor(handle->model, prefix + "beta_proj.bias", {heads});
        tensor(handle->model, prefix + "conv_q", {hidden, 4});
        tensor(handle->model, prefix + "conv_k", {hidden, 4});
        tensor(handle->model, prefix + "conv_v", {hidden, 4});
        tensor(handle->model, prefix + "mlp_gate.weight", {ffn, hidden});
        tensor(handle->model, prefix + "mlp_up.weight", {ffn, hidden});
        tensor(handle->model, prefix + "mlp_down.weight", {hidden, ffn});
      }
      tensor(handle->model, "lm_head.weight", {vocabulary, hidden});
      tensor(handle->model, "lm_head.bias", {vocabulary});
    } else {
      for (uint32_t layer = 0; layer < handle->model.layers; ++layer) {
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        for (const char *name : {"query", "key", "value", "write_gate", "time_constant", "write_rate", "output"}) {
          tensor(handle->model, prefix + name + ".weight", {hidden, hidden});
          tensor(handle->model, prefix + name + ".bias", {hidden});
        }
        if (handle->model.v2) {
          const uint32_t ffn = handle->model.ffnHidden;
          tensor(handle->model, prefix + "mlp_gate.weight", {ffn, hidden});
          tensor(handle->model, prefix + "mlp_up.weight", {ffn, hidden});
          tensor(handle->model, prefix + "mlp_down.weight", {hidden, ffn});
        }
      }
      tensor(handle->model, "lm_head.weight", {vocabulary, hidden});
      tensor(handle->model, "lm_head.bias", {vocabulary});
    }
    handle->state.assign(handle->model.stateSize, 0.0f);
    const size_t prevStride = handle->model.v3 ? static_cast<size_t>(hidden) * 9 : static_cast<size_t>(hidden);
    handle->previous.assign(static_cast<size_t>(handle->model.layers) * prevStride, 0.0f);
    handle->lastHidden.assign(hidden, 0.0f);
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
    std::vector<float> current(hidden);
    if (embedding.isI8) {
      const auto &embScale = tensor(handle->model, "embedding.s", {vocabulary});
      const size_t rowOffset = static_cast<size_t>(token_id) * hidden;
      const float s = embScale.values[token_id];
      for (uint32_t i = 0; i < hidden; ++i) {
        current[i] = static_cast<float>(embedding.i8Values[rowOffset + i]) * s;
      }
    } else {
      std::copy_n(embedding.values.data() + static_cast<size_t>(token_id) * hidden, hidden, current.data());
    }
    auto nextState = handle->state;
    auto nextPrevious = handle->previous;
    if (handle->model.v3) {
      const size_t matrixCount = static_cast<size_t>(heads) * headSize * headSize;
      auto applyCausalConv = [&](std::vector<float> &vec, const Tensor &w, float *hist) {
        for (uint32_t i = 0; i < hidden; ++i) {
          float *h = hist + static_cast<size_t>(i) * 3;
          const float *wt = w.values.data() + static_cast<size_t>(i) * 4;
          const float raw = vec[i];
          const float y = h[0] * wt[0] + h[1] * wt[1] + h[2] * wt[2] + raw * wt[3];
          h[0] = h[1];
          h[1] = h[2];
          h[2] = raw;
          vec[i] = silu(y);
        }
      };
      for (uint32_t layer = 0; layer < handle->model.layers; ++layer) {
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        std::vector<float> q(hidden), k(hidden), v(hidden), alphaLogits(heads), betaLogits(heads);
        if (!handle->metal.projectV3Inputs(layer, current, q, k, v, alphaLogits, betaLogits)) {
          std::vector<float> normalized(hidden);
          rmsNormCPU(current, normalized);
          q = project(handle->model, prefix + "query", normalized, hidden, false);
          k = project(handle->model, prefix + "key", normalized, hidden, false);
          v = project(handle->model, prefix + "value", normalized, hidden, false);
          alphaLogits = project(handle->model, prefix + "alpha_proj", normalized, heads, true);
          betaLogits = project(handle->model, prefix + "beta_proj", normalized, heads, true);
        }

        const size_t convBase = static_cast<size_t>(layer) * hidden * 9;
        applyCausalConv(q, tensor(handle->model, prefix + "conv_q", {hidden, 4}), nextPrevious.data() + convBase);
        applyCausalConv(k, tensor(handle->model, prefix + "conv_k", {hidden, 4}), nextPrevious.data() + convBase + static_cast<size_t>(hidden) * 3);
        applyCausalConv(v, tensor(handle->model, prefix + "conv_v", {hidden, 4}), nextPrevious.data() + convBase + static_cast<size_t>(hidden) * 6);

        const size_t stateOffset = static_cast<size_t>(layer) * matrixCount;
        std::vector<float> read(hidden, 0.0f);
        std::vector<float> vOld(headSize, 0.0f);
        std::vector<float> delta(headSize, 0.0f);
        for (uint32_t head = 0; head < heads; ++head) {
          const size_t vecOff = static_cast<size_t>(head) * headSize;
          float *qH = q.data() + vecOff;
          float *kH = k.data() + vecOff;
          const float *vH = v.data() + vecOff;
          double qNormSq = 0.0, kNormSq = 0.0;
          for (uint32_t i = 0; i < headSize; ++i) {
            qNormSq += static_cast<double>(qH[i]) * qH[i];
            kNormSq += static_cast<double>(kH[i]) * kH[i];
          }
          const float qInv = 1.0f / std::sqrt(static_cast<float>(qNormSq) + 1e-6f);
          const float kInv = 1.0f / std::sqrt(static_cast<float>(kNormSq) + 1e-6f);
          for (uint32_t i = 0; i < headSize; ++i) {
            qH[i] *= qInv;
            kH[i] *= kInv;
          }
          const float alpha = std::clamp(sigmoid(alphaLogits[head]), 1e-4f, 1.0f - 1e-6f);
          const float beta = sigmoid(betaLogits[head]);
          float *sMat = nextState.data() + stateOffset + static_cast<size_t>(head) * headSize * headSize;
          cblas_sscal(static_cast<int>(headSize * headSize), alpha, sMat, 1);
          cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(headSize), static_cast<int>(headSize),
                      1.0f, sMat, static_cast<int>(headSize), kH, 1, 0.0f, vOld.data(), 1);
          for (uint32_t i = 0; i < headSize; ++i) {
            delta[i] = beta * (vH[i] - vOld[i]);
          }
          cblas_sger(CblasRowMajor, static_cast<int>(headSize), static_cast<int>(headSize),
                     1.0f, delta.data(), 1, kH, 1, sMat, static_cast<int>(headSize));
          float *rH = read.data() + vecOff;
          cblas_sgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(headSize), static_cast<int>(headSize),
                      1.0f, sMat, static_cast<int>(headSize), qH, 1, 0.0f, rH, 1);
          double rSq = 0.0;
          for (uint32_t i = 0; i < headSize; ++i) {
            rSq += static_cast<double>(rH[i]) * rH[i];
          }
          const float rScale = 1.0f / std::sqrt(static_cast<float>(rSq / headSize) + 1e-5f);
          for (uint32_t i = 0; i < headSize; ++i) {
            rH[i] *= rScale;
          }
        }
        std::vector<float> nextHidden(hidden);
        if (!handle->metal.finishV3Layer(layer, read, current, nextHidden)) {
          auto output = project(handle->model, prefix + "output", read, hidden, false);
          std::vector<float> residual(hidden);
          for (uint32_t i = 0; i < hidden; ++i) {
            residual[i] = current[i] + output[i];
          }
          std::vector<float> mlpIn(hidden);
          rmsNormCPU(residual, mlpIn);
          const uint32_t ffn = handle->model.ffnHidden;
          auto gate = project(handle->model, prefix + "mlp_gate", mlpIn, ffn, false);
          auto up = project(handle->model, prefix + "mlp_up", mlpIn, ffn, false);
          std::vector<float> act(ffn);
          for (uint32_t i = 0; i < ffn; ++i) {
            act[i] = silu(gate[i]) * up[i];
          }
          auto down = project(handle->model, prefix + "mlp_down", act, hidden, false);
          for (uint32_t i = 0; i < hidden; ++i) {
            nextHidden[i] = residual[i] + down[i];
          }
        }
        current = std::move(nextHidden);
      }
    } else for (uint32_t layer = 0; layer < handle->model.layers; ++layer) {
      std::vector<float> normalized(hidden), query(hidden), key(hidden), value(hidden),
          write(hidden), tau(hidden), rate(hidden);
      const std::string prefix = handle->model.legacy ? "" : "layers." + std::to_string(layer) + ".";
      if (!handle->metal.projectLayerInputs(layer, current, normalized, query, key, value, write, tau, rate)) {
        rmsNormCPU(current, normalized);
        query = project(handle->model, prefix + "query", normalized, hidden);
        key = project(handle->model, prefix + "key", normalized, hidden);
        value = project(handle->model, prefix + "value", normalized, hidden);
        write = project(handle->model, prefix + "write_gate", normalized, hidden);
        tau = project(handle->model, prefix + "time_constant", normalized, hidden);
        rate = project(handle->model, prefix + "write_rate", normalized, hidden);
      }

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
      std::vector<float> nextHidden(hidden);
      const bool metalFinished = handle->metal.finishLayerAndUpdateState(
          layer, layerState, decay, delta, key, rate, read, current, nextHidden, headSize, heads);
      if (!metalFinished) {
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
        if (handle->model.legacy) {
          for (uint32_t i = 0; i < hidden; ++i) {
            nextHidden[i] = std::tanh(normalized[i] + read[i]);
          }
        } else if (!handle->model.v2) {
          auto output = project(handle->model, prefix + "output", read, hidden);
          for (uint32_t i = 0; i < hidden; ++i) {
            nextHidden[i] = std::tanh(normalized[i] + output[i]);
          }
        } else {
          auto output = project(handle->model, prefix + "output", read, hidden);
          std::vector<float> residual(hidden);
          for (uint32_t i = 0; i < hidden; ++i) {
            residual[i] = current[i] + output[i];
          }
          std::vector<float> mlpIn(hidden);
          rmsNormCPU(residual, mlpIn);
          const uint32_t ffn = handle->model.ffnHidden;
          auto gate = project(handle->model, prefix + "mlp_gate", mlpIn, ffn, false);
          auto up = project(handle->model, prefix + "mlp_up", mlpIn, ffn, false);
          std::vector<float> act(ffn);
          for (uint32_t i = 0; i < ffn; ++i) {
            act[i] = silu(gate[i]) * up[i];
          }
          auto down = project(handle->model, prefix + "mlp_down", act, hidden, false);
          for (uint32_t i = 0; i < hidden; ++i) {
            nextHidden[i] = residual[i] + down[i];
          }
        }
      } else if (handle->model.legacy) {
        for (uint32_t i = 0; i < hidden; ++i) {
          nextHidden[i] = std::tanh(normalized[i] + read[i]);
        }
      } else if (!handle->model.v2) {
        auto output = project(handle->model, prefix + "output", read, hidden);
        for (uint32_t i = 0; i < hidden; ++i) {
          nextHidden[i] = std::tanh(normalized[i] + output[i]);
        }
      }
      current = std::move(nextHidden);
      std::copy(layerState.begin(), layerState.end(), nextState.begin() + stateOffset);
      std::copy(normalized.begin(), normalized.end(), nextPrevious.begin() + previousOffset);
    }
    const std::string headName = handle->model.legacy ? "output" : "lm_head";
    if (!handle->metal.gemvOutput(current, logits)) {
      auto projected = project(handle->model, headName, current, vocabulary);
      std::copy(projected.begin(), projected.end(), logits);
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
    handle->lastHidden = std::move(current);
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
  std::fill(handle->lastHidden.begin(), handle->lastHidden.end(), 0.0f);
  handle->steps = 0;
  return EVR_OK;
}

extern "C" int evr_hidden_state(const EVRHandle *handle, float *output,
                                size_t capacity) {
  if (!handle || !output) {
    return EVR_INVALID_ARGUMENT;
  }
  if (capacity < handle->lastHidden.size()) {
    return EVR_BUFFER_TOO_SMALL;
  }
  std::copy(handle->lastHidden.begin(), handle->lastHidden.end(), output);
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
  if (!handle->model.v3 &&
      std::any_of(state.begin(), state.end(),
                  [](float value) { return std::fabs(value) > 1.0f; })) {
    return EVR_INVALID_ARGUMENT;
  }
  handle->state = std::move(state);
  handle->previous = std::move(previous);
  std::fill(handle->lastHidden.begin(), handle->lastHidden.end(), 0.0f);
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
