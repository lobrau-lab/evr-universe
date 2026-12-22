package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	qwen2ExpectedLayers           = 28
	qwen2ExpectedHiddenSize       = 3584
	qwen2ExpectedIntermediateSize = 18944
	qwen2ExpectedAttentionHeads   = 28
	qwen2ExpectedKVHeads          = 4
	qwen2ExpectedHeadDim          = 128
	qwen2ExpectedVocabSize        = 152064
	qwen2ExpectedQuantBits        = 4
	qwen2ExpectedQuantGroupSize   = 64
	qwen2ExpectedTensorCount      = 735
)

// Qwen2QuantConfig holds the affine quantization parameters from config.json.
type Qwen2QuantConfig struct {
	GroupSize int    `json:"group_size"`
	Bits      int    `json:"bits"`
	Mode      string `json:"mode"`
}

// Qwen2ModelConfig holds the strictly validated Qwen2ForCausalLM architecture config.
type Qwen2ModelConfig struct {
	Architectures         []string          `json:"architectures"`
	ModelType             string            `json:"model_type"`
	HiddenAct             string            `json:"hidden_act"`
	HiddenSize            int               `json:"hidden_size"`
	IntermediateSize      int               `json:"intermediate_size"`
	NumAttentionHeads     int               `json:"num_attention_heads"`
	NumHiddenLayers       int               `json:"num_hidden_layers"`
	NumKeyValueHeads      int               `json:"num_key_value_heads"`
	RMSNormEps            float64           `json:"rms_norm_eps"`
	MaxPositionEmbeddings int               `json:"max_position_embeddings"`
	RopeTheta             float64           `json:"rope_theta"`
	VocabSize             int               `json:"vocab_size"`
	TieWordEmbeddings     bool              `json:"tie_word_embeddings"`
	TorchDType            string            `json:"torch_dtype"`
	Quantization          *Qwen2QuantConfig `json:"quantization"`
	QuantizationConfig    *Qwen2QuantConfig `json:"quantization_config"`
}

// EffectiveQuant returns the active quantization config, checking both fields.
func (c *Qwen2ModelConfig) EffectiveQuant() *Qwen2QuantConfig {
	if c.Quantization != nil {
		return c.Quantization
	}
	return c.QuantizationConfig
}

// HeadDim returns hidden_size / num_attention_heads (128 for evr-qwen).
func (c *Qwen2ModelConfig) HeadDim() int {
	if c.NumAttentionHeads <= 0 {
		return 0
	}
	return c.HiddenSize / c.NumAttentionHeads
}

// Qwen2TensorSpec defines the required dtype and shape for an allowlisted tensor.
type Qwen2TensorSpec struct {
	Name  string
	DType string
	Shape []int
}

// Qwen2TensorMeta holds verified safetensors metadata for a single tensor.
type Qwen2TensorMeta struct {
	Name        string
	DType       string
	Shape       []int
	DataOffsets [2]int64
}

// Qwen2KVCacheSpec describes the exact KV-cache tensor geometry:
// [1, num_key_value_heads, capacity, head_dim] in BF16 per layer.
type Qwen2KVCacheSpec struct {
	BatchSize  int
	NumKVHeads int
	Capacity   int
	HeadDim    int
	NumLayers  int
	DType      string
}

// NewQwen2KVCacheSpec builds the canonical [1, 4, capacity, 128] BF16 KV-cache spec.
func NewQwen2KVCacheSpec(cfg *Qwen2ModelConfig, capacity int) (Qwen2KVCacheSpec, error) {
	if cfg == nil {
		return Qwen2KVCacheSpec{}, errors.New("nil Qwen2ModelConfig")
	}
	if capacity <= 0 {
		return Qwen2KVCacheSpec{}, fmt.Errorf("invalid KV-cache capacity %d", capacity)
	}
	return Qwen2KVCacheSpec{
		BatchSize:  1,
		NumKVHeads: cfg.NumKeyValueHeads,
		Capacity:   capacity,
		HeadDim:    cfg.HeadDim(),
		NumLayers:  cfg.NumHiddenLayers,
		DType:      "BF16",
	}, nil
}

// Shape returns [1, 4, capacity, 128].
func (k Qwen2KVCacheSpec) Shape() [4]int {
	return [4]int{k.BatchSize, k.NumKVHeads, k.Capacity, k.HeadDim}
}

// PerLayerBytes returns the combined K+V byte size for one layer in BF16 (2 bytes/elem).
func (k Qwen2KVCacheSpec) PerLayerBytes() int64 {
	elemsPerTensor := int64(k.BatchSize) * int64(k.NumKVHeads) * int64(k.Capacity) * int64(k.HeadDim)
	return elemsPerTensor * 2 * 2 // 2 bytes (BF16) * 2 (K and V)
}

// TotalBytes returns the total KV-cache byte footprint across all layers.
func (k Qwen2KVCacheSpec) TotalBytes() int64 {
	return k.PerLayerBytes() * int64(k.NumLayers)
}

// Qwen2SafetensorsManifest is the validated, allowlist-checked model manifest
// paired with the verified tokenizer hash.
type Qwen2SafetensorsManifest struct {
	ModelDir            string
	WeightsPath         string
	Config              Qwen2ModelConfig
	TensorCount         int
	Tensors             map[string]Qwen2TensorMeta
	WeightsFileSize     int64
	ConfigSHA256        string
	WeightsHeaderSHA256 string
	TokenizerHash       string
	PairedIdentityHash  string
}

// LoadAndValidateQwen2Config reads and strictly validates config.json for the
// Phase 3B-A Qwen2ForCausalLM 4-bit affine contract.
func LoadAndValidateQwen2Config(modelDir string) (Qwen2ModelConfig, string, error) {
	cfgBytes, err := readRegularFileNoSymlink(filepath.Join(filepath.Clean(modelDir), "config.json"))
	if err != nil {
		return Qwen2ModelConfig{}, "", fmt.Errorf("read config.json: %w", err)
	}
	var cfg Qwen2ModelConfig
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		return Qwen2ModelConfig{}, "", fmt.Errorf("parse config.json: %w", err)
	}

	hasQwen2Arch := false
	for _, a := range cfg.Architectures {
		if a == "Qwen2ForCausalLM" {
			hasQwen2Arch = true
			break
		}
	}
	if !hasQwen2Arch {
		return cfg, "", fmt.Errorf("unsupported architecture %v (expected Qwen2ForCausalLM)", cfg.Architectures)
	}
	if cfg.ModelType != "qwen2" {
		return cfg, "", fmt.Errorf("unsupported model_type %q (expected qwen2)", cfg.ModelType)
	}
	if cfg.NumHiddenLayers != qwen2ExpectedLayers {
		return cfg, "", fmt.Errorf("unsupported num_hidden_layers %d (expected %d)", cfg.NumHiddenLayers, qwen2ExpectedLayers)
	}
	if cfg.HiddenSize != qwen2ExpectedHiddenSize {
		return cfg, "", fmt.Errorf("unsupported hidden_size %d (expected %d)", cfg.HiddenSize, qwen2ExpectedHiddenSize)
	}
	if cfg.IntermediateSize != qwen2ExpectedIntermediateSize {
		return cfg, "", fmt.Errorf("unsupported intermediate_size %d (expected %d)", cfg.IntermediateSize, qwen2ExpectedIntermediateSize)
	}
	if cfg.NumAttentionHeads != qwen2ExpectedAttentionHeads {
		return cfg, "", fmt.Errorf("unsupported num_attention_heads %d (expected %d)", cfg.NumAttentionHeads, qwen2ExpectedAttentionHeads)
	}
	if cfg.NumKeyValueHeads != qwen2ExpectedKVHeads {
		return cfg, "", fmt.Errorf("unsupported num_key_value_heads %d (expected %d)", cfg.NumKeyValueHeads, qwen2ExpectedKVHeads)
	}
	if cfg.HeadDim() != qwen2ExpectedHeadDim {
		return cfg, "", fmt.Errorf("unsupported head_dim %d (expected %d)", cfg.HeadDim(), qwen2ExpectedHeadDim)
	}
	if cfg.VocabSize != qwen2ExpectedVocabSize {
		return cfg, "", fmt.Errorf("unsupported vocab_size %d (expected %d)", cfg.VocabSize, qwen2ExpectedVocabSize)
	}
	if cfg.TieWordEmbeddings {
		return cfg, "", errors.New("unsupported tie_word_embeddings=true (expected false with separate lm_head)")
	}
	if cfg.HiddenAct != "silu" {
		return cfg, "", fmt.Errorf("unsupported hidden_act %q (expected silu)", cfg.HiddenAct)
	}
	q := cfg.EffectiveQuant()
	if q == nil {
		return cfg, "", errors.New("missing quantization config (expected 4-bit affine group_size=64)")
	}
	if q.Mode != "affine" || q.Bits != qwen2ExpectedQuantBits || q.GroupSize != qwen2ExpectedQuantGroupSize {
		return cfg, "", fmt.Errorf("unsupported quantization mode=%q bits=%d group_size=%d (expected affine 4-bit group_size=64)", q.Mode, q.Bits, q.GroupSize)
	}
	if cfg.RMSNormEps <= 0 {
		return cfg, "", fmt.Errorf("invalid rms_norm_eps %g", cfg.RMSNormEps)
	}
	if cfg.RopeTheta <= 0 {
		return cfg, "", fmt.Errorf("invalid rope_theta %g", cfg.RopeTheta)
	}
	return cfg, sha256HexBytes(cfgBytes), nil
}

// BuildQwen2TensorAllowlist constructs the exact 735-tensor allowlist for
// evr-qwen (Qwen2ForCausalLM, 28 layers, 4-bit affine group_size=64).
func BuildQwen2TensorAllowlist(cfg Qwen2ModelConfig) map[string]Qwen2TensorSpec {
	q := cfg.EffectiveQuant()
	packFactor := 32 / q.Bits // 8 values per U32 for 4-bit
	groupSize := q.GroupSize  // 64

	h := cfg.HiddenSize                           // 3584
	hPacked := h / packFactor                     // 448
	hGroups := h / groupSize                      // 56
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim() // 512
	inter := cfg.IntermediateSize                 // 18944
	interPacked := inter / packFactor             // 2368
	interGroups := inter / groupSize              // 296
	vocab := cfg.VocabSize                        // 152064

	allow := make(map[string]Qwen2TensorSpec, qwen2ExpectedTensorCount)
	add := func(name, dtype string, shape ...int) {
		allow[name] = Qwen2TensorSpec{Name: name, DType: dtype, Shape: shape}
	}
	addQuantLinear := func(prefix string, outDim, inPacked, inGroups int) {
		add(prefix+".weight", "U32", outDim, inPacked)
		add(prefix+".scales", "BF16", outDim, inGroups)
		add(prefix+".biases", "BF16", outDim, inGroups)
	}

	// Non-layer tensors (7)
	addQuantLinear("model.embed_tokens", vocab, hPacked, hGroups)
	add("model.norm.weight", "BF16", h)
	addQuantLinear("lm_head", vocab, hPacked, hGroups)

	// Per-layer tensors (28 * 26 = 728)
	for layer := 0; layer < cfg.NumHiddenLayers; layer++ {
		p := fmt.Sprintf("model.layers.%d", layer)
		add(p+".input_layernorm.weight", "BF16", h)
		add(p+".post_attention_layernorm.weight", "BF16", h)

		addQuantLinear(p+".self_attn.q_proj", h, hPacked, hGroups)
		add(p+".self_attn.q_proj.bias", "BF16", h)

		addQuantLinear(p+".self_attn.k_proj", kvDim, hPacked, hGroups)
		add(p+".self_attn.k_proj.bias", "BF16", kvDim)

		addQuantLinear(p+".self_attn.v_proj", kvDim, hPacked, hGroups)
		add(p+".self_attn.v_proj.bias", "BF16", kvDim)

		addQuantLinear(p+".self_attn.o_proj", h, hPacked, hGroups)

		addQuantLinear(p+".mlp.gate_proj", inter, hPacked, hGroups)
		addQuantLinear(p+".mlp.up_proj", inter, hPacked, hGroups)
		addQuantLinear(p+".mlp.down_proj", h, interPacked, interGroups)
	}
	return allow
}

// ValidateQwen2Safetensors strictly validates model.safetensors in modelDir
// against the exact 735-tensor allowlist, verifies byte offsets/bounds/overlaps,
// and enforces exact model/tokenizer hash pairing when expectedTokenizerHash is non-empty.
func ValidateQwen2Safetensors(modelDir string, expectedTokenizerHash string) (*Qwen2SafetensorsManifest, error) {
	cleanDir := filepath.Clean(modelDir)
	cfg, cfgSHA, err := LoadAndValidateQwen2Config(cleanDir)
	if err != nil {
		return nil, err
	}

	// Verify tokenizer presence and hash pairing.
	tok, err := LoadQwen2Tokenizer(cleanDir)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer for hash pairing: %w", err)
	}
	if expectedTokenizerHash != "" && tok.combinedHash != expectedTokenizerHash {
		return nil, fmt.Errorf("model/tokenizer hash pairing mismatch: got %s, expected %s", tok.combinedHash, expectedTokenizerHash)
	}

	weightsPath := filepath.Join(cleanDir, "model.safetensors")
	st, err := os.Lstat(weightsPath)
	if err != nil {
		return nil, fmt.Errorf("stat model.safetensors: %w", err)
	}
	if st.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%s is a symlink", weightsPath)
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", weightsPath)
	}
	fileSize := st.Size()
	if fileSize < 8 {
		return nil, fmt.Errorf("model.safetensors too small (%d bytes)", fileSize)
	}

	f, err := os.Open(weightsPath)
	if err != nil {
		return nil, fmt.Errorf("open model.safetensors: %w", err)
	}
	defer f.Close()

	var hdrLen uint64
	if err := binary.Read(f, binary.LittleEndian, &hdrLen); err != nil {
		return nil, fmt.Errorf("read safetensors header length: %w", err)
	}
	const maxHeaderBytes = 64 * 1024 * 1024
	if hdrLen == 0 || hdrLen > maxHeaderBytes || int64(8+hdrLen) > fileSize {
		return nil, fmt.Errorf("invalid safetensors header length %d (file size %d)", hdrLen, fileSize)
	}

	hdrBytes := make([]byte, hdrLen)
	if _, err := io.ReadFull(f, hdrBytes); err != nil {
		return nil, fmt.Errorf("read safetensors header: %w", err)
	}
	hdrSHA := sha256HexBytes(hdrBytes)

	var rawHeader map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &rawHeader); err != nil {
		return nil, fmt.Errorf("parse safetensors header JSON: %w", err)
	}

	allowlist := BuildQwen2TensorAllowlist(cfg)
	dataSectionLen := fileSize - int64(8+hdrLen)

	tensors := make(map[string]Qwen2TensorMeta, len(allowlist))
	type byteRange struct {
		name  string
		start int64
		end   int64
	}
	ranges := make([]byteRange, 0, len(allowlist))

	var unexpected []string
	for name, rawVal := range rawHeader {
		if name == "__metadata__" {
			continue
		}
		spec, allowed := allowlist[name]
		if !allowed {
			unexpected = append(unexpected, name)
			continue
		}
		var entry struct {
			DType       string   `json:"dtype"`
			Shape       []int    `json:"shape"`
			DataOffsets [2]int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(rawVal, &entry); err != nil {
			return nil, fmt.Errorf("parse tensor %q metadata: %w", name, err)
		}
		if entry.DType != spec.DType {
			return nil, fmt.Errorf("tensor %q dtype mismatch: got %s, expected %s", name, entry.DType, spec.DType)
		}
		if !intSlicesEqual(entry.Shape, spec.Shape) {
			return nil, fmt.Errorf("tensor %q shape mismatch: got %v, expected %v", name, entry.Shape, spec.Shape)
		}
		elemSize, ok := safetensorsDTypeBytes[entry.DType]
		if !ok {
			return nil, fmt.Errorf("tensor %q unsupported dtype %q", name, entry.DType)
		}
		var elems int64 = 1
		for _, d := range entry.Shape {
			if d <= 0 {
				return nil, fmt.Errorf("tensor %q has non-positive dim %d", name, d)
			}
			elems *= int64(d)
		}
		expectedBytes := elems * int64(elemSize)
		start, end := entry.DataOffsets[0], entry.DataOffsets[1]
		if start < 0 || end < start || end > dataSectionLen {
			return nil, fmt.Errorf("tensor %q offsets [%d,%d] out of bounds (data len %d)", name, start, end, dataSectionLen)
		}
		if end-start != expectedBytes {
			return nil, fmt.Errorf("tensor %q byte length %d != expected %d", name, end-start, expectedBytes)
		}
		tensors[name] = Qwen2TensorMeta{
			Name:        name,
			DType:       entry.DType,
			Shape:       entry.Shape,
			DataOffsets: entry.DataOffsets,
		}
		ranges = append(ranges, byteRange{name: name, start: start, end: end})
	}

	if len(unexpected) > 0 {
		sort.Strings(unexpected)
		return nil, fmt.Errorf("unexpected tensor(s) not in 735-tensor allowlist (first: %s, total unexpected: %d)", unexpected[0], len(unexpected))
	}

	var missing []string
	for name := range allowlist {
		if _, ok := tensors[name]; !ok {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		sort.Strings(missing)
		return nil, fmt.Errorf("missing %d required tensor(s) from 735-tensor allowlist (first: %s)", len(missing), missing[0])
	}
	if len(tensors) != qwen2ExpectedTensorCount {
		return nil, fmt.Errorf("tensor count %d != expected %d", len(tensors), qwen2ExpectedTensorCount)
	}

	// Verify non-overlapping tensor byte ranges.
	sort.Slice(ranges, func(i, j int) bool {
		return ranges[i].start < ranges[j].start
	})
	for i := 1; i < len(ranges); i++ {
		if ranges[i].start < ranges[i-1].end {
			return nil, fmt.Errorf("overlapping tensor byte ranges: %q [%d,%d] and %q [%d,%d]",
				ranges[i-1].name, ranges[i-1].start, ranges[i-1].end,
				ranges[i].name, ranges[i].start, ranges[i].end)
		}
	}

	pairSum := sha256.Sum256([]byte(strings.Join([]string{cfgSHA, hdrSHA, tok.combinedHash}, "\n")))
	return &Qwen2SafetensorsManifest{
		ModelDir:            cleanDir,
		WeightsPath:         weightsPath,
		Config:              cfg,
		TensorCount:         len(tensors),
		Tensors:             tensors,
		WeightsFileSize:     fileSize,
		ConfigSHA256:        cfgSHA,
		WeightsHeaderSHA256: hdrSHA,
		TokenizerHash:       tok.combinedHash,
		PairedIdentityHash:  "sha256:" + hex.EncodeToString(pairSum[:]),
	}, nil
}
