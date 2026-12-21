package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	safetensorsMaxHeaderBytes = 64 << 20 // 64 MiB cap on safetensors JSON header
	safetensorsMaxTensors     = 1 << 20  // 1M tensors sanity cap
	mlxDefaultCtxLen          = 4096
)

// Explicit supported-architecture registry for Phase 3A MLX native candidates.
// Unknown architectures are always classified as "unsupported architecture".
var supportedMLXArchitectures = map[string]bool{
	"Qwen2ForCausalLM":   true,
	"Qwen3ForCausalLM":   true,
	"LlamaForCausalLM":   true,
	"MistralForCausalLM": true,
	"Gemma2ForCausalLM":  true,
	"Gemma3ForCausalLM":  true,
}

var safetensorsDTypeBytes = map[string]uint64{
	"BOOL":    1,
	"U8":      1,
	"I8":      1,
	"F8_E4M3": 1,
	"F8_E5M2": 1,
	"U16":     2,
	"I16":     2,
	"F16":     2,
	"BF16":    2,
	"U32":     4,
	"I32":     4,
	"F32":     4,
	"U64":     8,
	"I64":     8,
	"F64":     8,
}

// MLXProbeResult reports the runtime capability probe of libmlxc.dylib.
type MLXProbeResult struct {
	CGOEnabled       bool            `json:"cgo_enabled"`
	LibraryLoaded    bool            `json:"library_loaded"`
	LibraryPath      string          `json:"library_path,omitempty"`
	Version          string          `json:"version,omitempty"`
	MetalAvailable   bool            `json:"metal_available"`
	NAXAvailable     bool            `json:"nax_available"`
	MinimalOpPassed  bool            `json:"minimal_op_passed"`
	MinimalOpValue   float32         `json:"minimal_op_value,omitempty"`
	SymbolsAvailable map[string]bool `json:"symbols_available,omitempty"`
	ProbeError       string          `json:"probe_error,omitempty"`
	Error            string          `json:"error,omitempty"`
}

// MLXConfigInfo holds validated fields parsed from a candidate's config.json.
type MLXConfigInfo struct {
	Architectures      []string       `json:"architectures,omitempty"`
	PrimaryArch        string         `json:"primary_architecture,omitempty"`
	ModelType          string         `json:"model_type,omitempty"`
	HiddenSize         uint64         `json:"hidden_size,omitempty"`
	NumHiddenLayers    uint64         `json:"num_hidden_layers,omitempty"`
	NumAttentionHeads  uint64         `json:"num_attention_heads,omitempty"`
	NumKeyValueHeads   uint64         `json:"num_key_value_heads,omitempty"`
	VocabSize          uint64         `json:"vocab_size,omitempty"`
	ContextLength      uint64         `json:"context_length,omitempty"`
	Quantization       map[string]any `json:"quantization,omitempty"`
	TokenizerClass     string         `json:"tokenizer_class,omitempty"`
	HasMultimodal      bool           `json:"has_multimodal"`
	MultimodalSignals  []string       `json:"multimodal_signals,omitempty"`
	ArchitectureStatus string         `json:"architecture_status"`
}

// MLXTokenizerInfo summarizes tokenizer files and compatibility without
// modifying any files on disk.
type MLXTokenizerInfo struct {
	PresentFiles  []string          `json:"present_files,omitempty"`
	MissingFiles  []string          `json:"missing_files,omitempty"`
	VocabSize     uint64            `json:"vocab_size,omitempty"`
	SpecialTokens map[string]string `json:"special_tokens,omitempty"`
	HasChatTmpl   bool              `json:"has_chat_template"`
	TokenizerHash string            `json:"tokenizer_hash,omitempty"`
	CompatStatus  string            `json:"compatibility_status"`
	CompatReason  string            `json:"compatibility_reason,omitempty"`
}

// MLXMemoryEstimate breaks down UMA residency memory for an MLX model directory.
type MLXMemoryEstimate struct {
	WeightsMB         int `json:"weights_mb"`
	KVHeadroomMB      int `json:"kv_headroom_mb"`
	RuntimeOverheadMB int `json:"runtime_overhead_mb"`
	TokenizerMB       int `json:"tokenizer_mb"`
	SafetyMarginMB    int `json:"safety_margin_mb"`
	TotalMB           int `json:"total_mb"`
}

// SafetensorsValidation summarizes one validated .safetensors file without
// loading tensor data into memory.
type SafetensorsValidation struct {
	Path        string   `json:"path"`
	FileBytes   int64    `json:"file_bytes"`
	HeaderBytes uint64   `json:"header_bytes"`
	TensorCount int      `json:"tensor_count"`
	TensorNames []string `json:"-"`
}

// MLXCandidateStatus enumerates the explicit discovery/probe status of a
// discovered MLX model directory.
const (
	MLXStatusNativeCandidate   = "native_candidate"
	MLXStatusNativeProbePassed = "native_probe_passed"
	MLXStatusUnsupported       = "unsupported"
	MLXStatusFallbackAvailable = "fallback_available"
)

// MLXCandidate is a conservatively discovered and validated MLX model directory.
type MLXCandidate struct {
	ID                string                  `json:"id"`
	Dir               string                  `json:"dir"`
	Config            MLXConfigInfo           `json:"config"`
	Tokenizer         MLXTokenizerInfo        `json:"tokenizer"`
	SafetensorsFiles  []SafetensorsValidation `json:"safetensors_files"`
	TotalWeightBytes  int64                   `json:"total_weight_bytes"`
	Memory            MLXMemoryEstimate       `json:"memory"`
	EstimatedMemoryMB int                     `json:"estimated_memory_mb"`
	Status            string                  `json:"status"`
	FallbackAvailable bool                    `json:"fallback_available"`
	FallbackBackend   string                  `json:"fallback_backend"`
	Reason            string                  `json:"reason"`
	Probe             *MLXProbeResult         `json:"probe,omitempty"`
}

// ValidateSafetensorsFile validates a .safetensors file's header length, UTF-8,
// JSON schema, dtypes, shapes, data offsets, overflow, bounds against stat.st_size,
// and non-overlap without loading any tensor weights into memory.
func ValidateSafetensorsFile(path string) (SafetensorsValidation, error) {
	clean := filepath.Clean(path)
	linfo, err := os.Lstat(clean)
	if err != nil {
		return SafetensorsValidation{}, fmt.Errorf("lstat: %w", err)
	}
	if linfo.Mode()&os.ModeSymlink != 0 {
		return SafetensorsValidation{}, errors.New("symlinks are skipped by default")
	}
	if !linfo.Mode().IsRegular() {
		return SafetensorsValidation{}, errors.New("not a regular file")
	}
	fileSize := linfo.Size()
	if fileSize < 8 {
		return SafetensorsValidation{}, fmt.Errorf("file too small (%d bytes) for safetensors header", fileSize)
	}

	f, err := os.Open(clean)
	if err != nil {
		return SafetensorsValidation{}, fmt.Errorf("open: %w", err)
	}
	defer f.Close()

	var lenBuf [8]byte
	if _, err := io.ReadFull(f, lenBuf[:]); err != nil {
		return SafetensorsValidation{}, fmt.Errorf("read header length: %w", err)
	}
	headerLen := binary.LittleEndian.Uint64(lenBuf[:])
	if headerLen == 0 || headerLen > safetensorsMaxHeaderBytes {
		return SafetensorsValidation{}, fmt.Errorf("invalid safetensors header length %d", headerLen)
	}
	payloadStart, ok := addU64(8, headerLen)
	if !ok || payloadStart > uint64(fileSize) {
		return SafetensorsValidation{}, fmt.Errorf("safetensors header length %d exceeds file size %d", headerLen, fileSize)
	}

	headerBytes := make([]byte, headerLen)
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return SafetensorsValidation{}, fmt.Errorf("read safetensors header: %w", err)
	}
	if !utf8.Valid(headerBytes) {
		return SafetensorsValidation{}, errors.New("safetensors header contains invalid UTF-8")
	}

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &rawMap); err != nil {
		return SafetensorsValidation{}, fmt.Errorf("invalid safetensors header JSON: %w", err)
	}
	if len(rawMap) == 0 {
		return SafetensorsValidation{}, errors.New("safetensors header has no entries")
	}
	if len(rawMap) > safetensorsMaxTensors {
		return SafetensorsValidation{}, fmt.Errorf("safetensors entry count %d exceeds cap %d", len(rawMap), safetensorsMaxTensors)
	}

	type tensorEntry struct {
		DType       string   `json:"dtype"`
		Shape       []int64  `json:"shape"`
		DataOffsets []uint64 `json:"data_offsets"`
	}
	type span struct {
		name  string
		start uint64
		end   uint64
	}

	var spans []span
	var names []string
	for name, rawVal := range rawMap {
		if name == "__metadata__" {
			continue
		}
		if strings.TrimSpace(name) == "" {
			return SafetensorsValidation{}, errors.New("safetensors contains empty tensor name")
		}
		var te tensorEntry
		if err := json.Unmarshal(rawVal, &te); err != nil {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q invalid metadata: %w", name, err)
		}
		elemSize, known := safetensorsDTypeBytes[strings.ToUpper(strings.TrimSpace(te.DType))]
		if !known {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q unsupported dtype %q", name, te.DType)
		}
		elems := uint64(1)
		for axis, d := range te.Shape {
			if d < 0 {
				return SafetensorsValidation{}, fmt.Errorf("tensor %q negative dim %d at axis %d", name, d, axis)
			}
			var ok bool
			elems, ok = mulU64(elems, uint64(d))
			if !ok {
				return SafetensorsValidation{}, fmt.Errorf("tensor %q shape element count overflow", name)
			}
		}
		expectedBytes, ok := mulU64(elems, elemSize)
		if !ok {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q byte size overflow", name)
		}
		if len(te.DataOffsets) != 2 {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q data_offsets must have 2 elements, got %d", name, len(te.DataOffsets))
		}
		relStart, relEnd := te.DataOffsets[0], te.DataOffsets[1]
		if relEnd < relStart {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q inverted data_offsets [%d, %d)", name, relStart, relEnd)
		}
		if relEnd-relStart != expectedBytes {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q byte span %d != expected %d", name, relEnd-relStart, expectedBytes)
		}
		absStart, ok := addU64(payloadStart, relStart)
		if !ok {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q start offset overflow", name)
		}
		absEnd, ok := addU64(payloadStart, relEnd)
		if !ok {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q end offset overflow", name)
		}
		if absEnd > uint64(fileSize) {
			return SafetensorsValidation{}, fmt.Errorf("tensor %q range [%d..%d) outside file bounds [%d..%d)", name, absStart, absEnd, payloadStart, fileSize)
		}
		spans = append(spans, span{name: name, start: absStart, end: absEnd})
		names = append(names, name)
	}
	if len(spans) == 0 {
		return SafetensorsValidation{}, errors.New("safetensors file contains zero tensors")
	}

	sort.Slice(spans, func(i, j int) bool {
		if spans[i].start != spans[j].start {
			return spans[i].start < spans[j].start
		}
		return spans[i].end < spans[j].end
	})
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return SafetensorsValidation{}, fmt.Errorf("overlapping tensors %q and %q", spans[i-1].name, spans[i].name)
		}
	}
	sort.Strings(names)
	return SafetensorsValidation{
		Path:        clean,
		FileBytes:   fileSize,
		HeaderBytes: headerLen,
		TensorCount: len(spans),
		TensorNames: names,
	}, nil
}

func jsonUint64(m map[string]any, keys ...string) uint64 {
	for _, k := range keys {
		v, ok := m[k]
		if !ok || v == nil {
			continue
		}
		switch n := v.(type) {
		case float64:
			if n >= 0 {
				return uint64(n)
			}
		case json.Number:
			if i, err := n.Int64(); err == nil && i >= 0 {
				return uint64(i)
			}
		}
	}
	return 0
}

// ValidateMLXConfig parses and validates config.json in dir against the
// explicit supported-architecture registry.
func ValidateMLXConfig(dir string) (MLXConfigInfo, error) {
	cfgPath := filepath.Join(dir, "config.json")
	linfo, err := os.Lstat(cfgPath)
	if err != nil {
		return MLXConfigInfo{}, fmt.Errorf("missing config.json: %w", err)
	}
	if linfo.Mode()&os.ModeSymlink != 0 {
		return MLXConfigInfo{}, errors.New("config.json symlink skipped by default")
	}
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return MLXConfigInfo{}, fmt.Errorf("read config.json: %w", err)
	}
	if !utf8.Valid(raw) {
		return MLXConfigInfo{}, errors.New("config.json contains invalid UTF-8")
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		return MLXConfigInfo{}, fmt.Errorf("parse config.json: %w", err)
	}

	info := MLXConfigInfo{}
	if rawArches, ok := obj["architectures"].([]any); ok {
		for _, a := range rawArches {
			if s, ok := a.(string); ok && strings.TrimSpace(s) != "" {
				info.Architectures = append(info.Architectures, strings.TrimSpace(s))
			}
		}
	}
	if len(info.Architectures) > 0 {
		info.PrimaryArch = info.Architectures[0]
	}
	if s, ok := obj["model_type"].(string); ok {
		info.ModelType = strings.TrimSpace(s)
	}
	if s, ok := obj["tokenizer_class"].(string); ok {
		info.TokenizerClass = strings.TrimSpace(s)
	}

	// Support text_config nested blocks (e.g., multimodal configs) for honest detection.
	textObj := obj
	if tc, ok := obj["text_config"].(map[string]any); ok {
		textObj = tc
	}
	info.HiddenSize = jsonUint64(textObj, "hidden_size", "d_model")
	info.NumHiddenLayers = jsonUint64(textObj, "num_hidden_layers", "n_layer")
	info.NumAttentionHeads = jsonUint64(textObj, "num_attention_heads", "n_head")
	info.NumKeyValueHeads = jsonUint64(textObj, "num_key_value_heads")
	info.VocabSize = jsonUint64(textObj, "vocab_size")
	info.ContextLength = jsonUint64(textObj, "max_position_embeddings", "max_seq_len", "n_positions")

	if q, ok := obj["quantization"].(map[string]any); ok {
		info.Quantization = q
	} else if q, ok := obj["quantization_config"].(map[string]any); ok {
		info.Quantization = q
	}

	for _, key := range []string{"vision_config", "visual", "vision_tower", "mm_projector", "audio_config", "image_token_index", "image_token_id"} {
		if v, exists := obj[key]; exists && v != nil {
			info.HasMultimodal = true
			info.MultimodalSignals = append(info.MultimodalSignals, key)
		}
	}
	sort.Strings(info.MultimodalSignals)

	if info.HasMultimodal {
		info.ArchitectureStatus = "unsupported multimodal/vision architecture"
	} else if info.PrimaryArch != "" && supportedMLXArchitectures[info.PrimaryArch] {
		info.ArchitectureStatus = "supported"
	} else {
		info.ArchitectureStatus = "unsupported architecture"
	}
	return info, nil
}

func extractTokenString(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case map[string]any:
		if c, ok := t["content"].(string); ok {
			return c
		}
	}
	return ""
}

// InspectMLXTokenizer inspects tokenizer files in dir without modifying them,
// recording presence, vocab/special-token metadata, chat template presence,
// and a deterministic SHA-256 tokenizer hash.
func InspectMLXTokenizer(dir string, cfg MLXConfigInfo) MLXTokenizerInfo {
	candidates := []string{
		"tokenizer.json",
		"tokenizer_config.json",
		"vocab.json",
		"merges.txt",
		"tokenizer.model",
		"chat_template.jinja",
	}
	info := MLXTokenizerInfo{
		SpecialTokens: make(map[string]string),
	}
	hasher := sha256.New()
	hashedAny := false

	for _, name := range candidates {
		p := filepath.Join(dir, name)
		st, err := os.Lstat(p)
		if err != nil || st.Mode()&os.ModeSymlink != 0 || !st.Mode().IsRegular() {
			info.MissingFiles = append(info.MissingFiles, name)
			continue
		}
		info.PresentFiles = append(info.PresentFiles, name)
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		hasher.Write([]byte(name))
		hasher.Write([]byte{0})
		hasher.Write(data)
		hasher.Write([]byte{0})
		hashedAny = true

		switch name {
		case "chat_template.jinja":
			if strings.TrimSpace(string(data)) != "" {
				info.HasChatTmpl = true
			}
		case "tokenizer_config.json":
			var tc map[string]any
			if json.Unmarshal(data, &tc) == nil {
				if ct, ok := tc["chat_template"].(string); ok && strings.TrimSpace(ct) != "" {
					info.HasChatTmpl = true
				}
				for _, sk := range []string{"bos_token", "eos_token", "pad_token", "unk_token"} {
					if tok := extractTokenString(tc[sk]); tok != "" {
						info.SpecialTokens[sk] = tok
					}
				}
			}
		case "tokenizer.json":
			var tj map[string]any
			if json.Unmarshal(data, &tj) == nil {
				if model, ok := tj["model"].(map[string]any); ok {
					if vocab, ok := model["vocab"].(map[string]any); ok {
						info.VocabSize = uint64(len(vocab))
					}
				}
			}
		}
	}

	if hashedAny {
		info.TokenizerHash = "sha256:" + hex.EncodeToString(hasher.Sum(nil))
	}

	hasPrimaryTokenizer := false
	for _, f := range info.PresentFiles {
		if f == "tokenizer.json" || f == "tokenizer.model" || f == "vocab.json" {
			hasPrimaryTokenizer = true
			break
		}
	}
	if !hasPrimaryTokenizer {
		info.CompatStatus = "missing_tokenizer"
		info.CompatReason = "no tokenizer.json, tokenizer.model, or vocab.json present"
	} else if cfg.VocabSize > 0 && info.VocabSize > 0 && info.VocabSize > cfg.VocabSize {
		info.CompatStatus = "incompatible"
		info.CompatReason = fmt.Sprintf("tokenizer vocab (%d) exceeds model vocab_size (%d)", info.VocabSize, cfg.VocabSize)
	} else {
		info.CompatStatus = "compatible"
		info.CompatReason = "tokenizer artifacts present"
	}
	return info
}

// EstimateMLXMemoryMB computes the UMA residency estimate for an MLX candidate:
// weights + KV-cache headroom + Metal/runtime scratch + tokenizer overhead + safety margin.
func EstimateMLXMemoryMB(totalWeightBytes int64, cfg MLXConfigInfo, effectiveCtx int) MLXMemoryEstimate {
	if effectiveCtx <= 0 {
		effectiveCtx = mlxDefaultCtxLen
	}
	if cfg.ContextLength > 0 && uint64(effectiveCtx) > cfg.ContextLength {
		effectiveCtx = int(cfg.ContextLength)
	}
	weightsMB := int(math.Ceil(float64(totalWeightBytes) / (1024 * 1024)))
	if weightsMB < 1 {
		weightsMB = 1
	}

	kvBytes := uint64(0)
	if cfg.NumHiddenLayers > 0 && cfg.HiddenSize > 0 {
		kvHeads := cfg.NumKeyValueHeads
		if kvHeads == 0 {
			kvHeads = cfg.NumAttentionHeads
		}
		if kvHeads == 0 {
			kvHeads = 8
		}
		headDim := uint64(128)
		if cfg.NumAttentionHeads > 0 {
			headDim = cfg.HiddenSize / cfg.NumAttentionHeads
			if headDim == 0 {
				headDim = 128
			}
		}
		// 2 (K+V) * layers * kvHeads * headDim * 2 bytes (fp16) * effectiveCtx
		kvBytes = 2 * cfg.NumHiddenLayers * kvHeads * headDim * 2 * uint64(effectiveCtx)
	}
	kvMB := int(math.Ceil(float64(kvBytes) / (1024 * 1024)))
	if kvMB < 64 {
		kvMB = 64
	}

	runtimeMB := int(math.Ceil(float64(weightsMB) * 0.15))
	if runtimeMB < 128 {
		runtimeMB = 128
	}
	tokenizerMB := 32
	if cfg.VocabSize > 100000 {
		tokenizerMB = 64
	}
	safetyMB := int(math.Ceil(float64(weightsMB+kvMB) * 0.05))
	if safetyMB < 128 {
		safetyMB = 128
	}

	totalMB := weightsMB + kvMB + runtimeMB + tokenizerMB + safetyMB
	return MLXMemoryEstimate{
		WeightsMB:         weightsMB,
		KVHeadroomMB:      kvMB,
		RuntimeOverheadMB: runtimeMB,
		TokenizerMB:       tokenizerMB,
		SafetyMarginMB:    safetyMB,
		TotalMB:           totalMB,
	}
}

// CheckMLXUMAAdmission verifies whether an MLX candidate fits inside the
// existing ProviderRegistry UMA residency budget without loading tensors.
func CheckMLXUMAAdmission(registry *ProviderRegistry, cand MLXCandidate) error {
	if registry == nil {
		return nil
	}
	if err := registry.AdmitResident(cand.ID, cand.EstimatedMemoryMB, func() bool { return true }); err != nil {
		return err
	}
	registry.releaseResident(cand.ID)
	return nil
}

func validateMLXDir(dir string, probe *MLXProbeResult) (MLXCandidate, error) {
	cfg, err := ValidateMLXConfig(dir)
	if err != nil {
		return MLXCandidate{}, err
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return MLXCandidate{}, fmt.Errorf("read dir: %w", err)
	}
	var sfFiles []string
	for _, entry := range entries {
		if !strings.EqualFold(filepath.Ext(entry.Name()), ".safetensors") {
			continue
		}
		if entry.Type()&os.ModeSymlink != 0 {
			return MLXCandidate{}, fmt.Errorf("safetensors symlink %q skipped by default", entry.Name())
		}
		sfFiles = append(sfFiles, filepath.Join(dir, entry.Name()))
	}
	if len(sfFiles) == 0 {
		return MLXCandidate{}, errors.New("no .safetensors files in directory")
	}
	sort.Strings(sfFiles)

	var validations []SafetensorsValidation
	var totalBytes int64
	tensorToShard := make(map[string]string)
	for _, sf := range sfFiles {
		val, err := ValidateSafetensorsFile(sf)
		if err != nil {
			return MLXCandidate{}, fmt.Errorf("%s: %w", filepath.Base(sf), err)
		}
		shardBase := filepath.Base(sf)
		for _, tName := range val.TensorNames {
			if prev, dup := tensorToShard[tName]; dup {
				return MLXCandidate{}, fmt.Errorf("duplicate tensor %q across shards %s and %s", tName, prev, shardBase)
			}
			tensorToShard[tName] = shardBase
		}
		totalBytes += val.FileBytes
		validations = append(validations, val)
	}

	// If sharded index exists, verify shard/tensor consistency.
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if st, err := os.Lstat(indexPath); err == nil {
		if st.Mode()&os.ModeSymlink != 0 {
			return MLXCandidate{}, errors.New("model.safetensors.index.json symlink skipped by default")
		}
		rawIdx, err := os.ReadFile(indexPath)
		if err != nil {
			return MLXCandidate{}, fmt.Errorf("read safetensors index: %w", err)
		}
		var idxDoc struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(rawIdx, &idxDoc); err != nil {
			return MLXCandidate{}, fmt.Errorf("parse safetensors index: %w", err)
		}
		for tName, expectedShard := range idxDoc.WeightMap {
			actualShard, ok := tensorToShard[tName]
			if !ok {
				return MLXCandidate{}, fmt.Errorf("index references missing tensor %q in shard %q", tName, expectedShard)
			}
			if actualShard != expectedShard {
				return MLXCandidate{}, fmt.Errorf("index maps tensor %q to %q but found in %q", tName, expectedShard, actualShard)
			}
		}
	}

	// Verify at least one embedding/layer tensor exists.
	hasEmbedOrLayer := false
	for tName := range tensorToShard {
		low := strings.ToLower(tName)
		if strings.Contains(low, "embed") || strings.Contains(low, "layers.") || strings.Contains(low, "weight") {
			hasEmbedOrLayer = true
			break
		}
	}
	if !hasEmbedOrLayer {
		return MLXCandidate{}, errors.New("safetensors missing required model tensors")
	}

	tok := InspectMLXTokenizer(dir, cfg)
	mem := EstimateMLXMemoryMB(totalBytes, cfg, mlxDefaultCtxLen)
	id := "mlx/" + filepath.Base(dir)

	status := MLXStatusNativeCandidate
	reason := "supported architecture and validated safetensors; libmlxc probe not yet run"
	if cfg.HasMultimodal {
		status = MLXStatusUnsupported
		reason = fmt.Sprintf("multimodal/vision layout (%s) is not supported natively", strings.Join(cfg.MultimodalSignals, ","))
	} else if cfg.ArchitectureStatus != "supported" {
		status = MLXStatusUnsupported
		reason = "architecture not in the native registry"
	} else if tok.CompatStatus != "compatible" {
		status = MLXStatusFallbackAvailable
		reason = tok.CompatReason
	} else if probe != nil {
		if probe.LibraryLoaded && probe.MetalAvailable && probe.MinimalOpPassed {
			status = MLXStatusNativeProbePassed
			reason = "libmlxc loaded and supported architecture recognized (inference not yet implemented; use mlx_provider.py)"
		} else {
			status = MLXStatusFallbackAvailable
			if probe.Error != "" {
				reason = fmt.Sprintf("libmlxc probe unavailable (%s); fallback to mlx_provider.py", probe.Error)
			} else {
				reason = "libmlxc Metal probe did not pass; fallback to mlx_provider.py"
			}
		}
	}

	return MLXCandidate{
		ID:                id,
		Dir:               dir,
		Config:            cfg,
		Tokenizer:         tok,
		SafetensorsFiles:  validations,
		TotalWeightBytes:  totalBytes,
		Memory:            mem,
		EstimatedMemoryMB: mem.TotalMB,
		Status:            status,
		FallbackAvailable: true,
		FallbackBackend:   "mlx_provider.py",
		Reason:            reason,
		Probe:             probe,
	}, nil
}

// ScanMLXModelRoot conservatively discovers directories containing config.json
// and one or more .safetensors files without following symlinks or loading
// tensors into memory.
func ScanMLXModelRoot(root string, probe *MLXProbeResult) ([]MLXCandidate, []ScanWarning, error) {
	root = strings.TrimSpace(root)
	if root == "" {
		return nil, nil, nil
	}
	cleanRoot := filepath.Clean(root)
	info, err := os.Lstat(cleanRoot)
	if err != nil {
		return nil, nil, fmt.Errorf("stat model root %q: %w", cleanRoot, err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, nil, fmt.Errorf("model root %q must not be a symlink", cleanRoot)
	}
	if !info.IsDir() {
		return nil, nil, fmt.Errorf("model root %q is not a directory", cleanRoot)
	}

	var candidates []MLXCandidate
	var warnings []ScanWarning

	err = filepath.WalkDir(cleanRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			warnings = append(warnings, ScanWarning{Path: path, Reason: walkErr.Error()})
			return nil
		}
		if path != cleanRoot {
			name := d.Name()
			if strings.HasPrefix(name, ".") || name == "_archive_unused" {
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}
		}
		if d.Type()&os.ModeSymlink != 0 {
			warnings = append(warnings, ScanWarning{Path: path, Reason: "symlink skipped by default"})
			return nil
		}
		if !d.IsDir() {
			return nil
		}

		entries, readErr := os.ReadDir(path)
		if readErr != nil || len(entries) == 0 {
			return nil
		}
		hasConfig := false
		hasSafetensors := false
		for _, e := range entries {
			if e.Name() == "config.json" {
				hasConfig = true
			}
			if strings.EqualFold(filepath.Ext(e.Name()), ".safetensors") {
				hasSafetensors = true
			}
		}
		if !hasConfig && !hasSafetensors {
			return nil
		}
		if !hasConfig {
			warnings = append(warnings, ScanWarning{Path: path, Reason: "directory has .safetensors but missing config.json"})
			return nil
		}
		if !hasSafetensors {
			return nil
		}

		cand, valErr := validateMLXDir(path, probe)
		if valErr != nil {
			warnings = append(warnings, ScanWarning{Path: path, Reason: valErr.Error()})
			return nil
		}
		candidates = append(candidates, cand)
		return filepath.SkipDir
	})
	if err != nil {
		return candidates, warnings, err
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].ID < candidates[j].ID })
	return candidates, warnings, nil
}
