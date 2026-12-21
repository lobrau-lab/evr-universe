package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	ggufMagic            = "GGUF"
	ggufMinVersion       = 2
	ggufMaxVersion       = 3
	ggufDefaultAlignment = 32
	ggufMaxTensorCount   = 1 << 20  // 1M tensor entries sanity cap
	ggufMaxKVCount       = 1 << 20  // 1M metadata entries sanity cap
	ggufMaxStringBytes   = 16 << 20 // 16 MiB cap per metadata string
	ggufMaxArrayLen      = 1 << 22  // 4M elements cap per metadata array
	ggufMaxArrayDepth    = 4        // prevent nested array stack exhaustion
	ggufMaxDims          = 4
	ggufDefaultCtxLen    = 4096
)

// GGUF metadata value types per the GGUF v2/v3 specification.
const (
	ggufTypeUint8   uint32 = 0
	ggufTypeInt8    uint32 = 1
	ggufTypeUint16  uint32 = 2
	ggufTypeInt16   uint32 = 3
	ggufTypeUint32  uint32 = 4
	ggufTypeInt32   uint32 = 5
	ggufTypeFloat32 uint32 = 6
	ggufTypeBool    uint32 = 7
	ggufTypeString  uint32 = 8
	ggufTypeArray   uint32 = 9
	ggufTypeUint64  uint32 = 10
	ggufTypeInt64   uint32 = 11
	ggufTypeFloat64 uint32 = 12
)

// ggmlTypeInfo holds block size (elements per block) and byte size per block
// for every GGML quantization/data type defined in ggml.h (llama.cpp 1.2.0 / ggml 1.3.0).
type ggmlTypeInfo struct {
	blockSize uint64
	typeSize  uint64
}

var ggmlTypeTable = map[uint32]ggmlTypeInfo{
	0:   {1, 4},     // GGML_TYPE_F32
	1:   {1, 2},     // GGML_TYPE_F16
	2:   {32, 18},   // GGML_TYPE_Q4_0
	3:   {32, 20},   // GGML_TYPE_Q4_1
	6:   {32, 22},   // GGML_TYPE_Q5_0
	7:   {32, 24},   // GGML_TYPE_Q5_1
	8:   {32, 34},   // GGML_TYPE_Q8_0
	9:   {32, 36},   // GGML_TYPE_Q8_1
	10:  {256, 84},  // GGML_TYPE_Q2_K
	11:  {256, 110}, // GGML_TYPE_Q3_K
	12:  {256, 144}, // GGML_TYPE_Q4_K
	13:  {256, 176}, // GGML_TYPE_Q5_K
	14:  {256, 210}, // GGML_TYPE_Q6_K
	15:  {256, 292}, // GGML_TYPE_Q8_K
	16:  {256, 66},  // GGML_TYPE_IQ2_XXS
	17:  {256, 74},  // GGML_TYPE_IQ2_XS
	18:  {256, 98},  // GGML_TYPE_IQ3_XXS
	19:  {256, 50},  // GGML_TYPE_IQ1_S
	20:  {32, 18},   // GGML_TYPE_IQ4_NL
	21:  {256, 110}, // GGML_TYPE_IQ3_S
	22:  {256, 82},  // GGML_TYPE_IQ2_S
	23:  {256, 136}, // GGML_TYPE_IQ4_XS
	24:  {1, 1},     // GGML_TYPE_I8
	25:  {1, 2},     // GGML_TYPE_I16
	26:  {1, 4},     // GGML_TYPE_I32
	27:  {1, 8},     // GGML_TYPE_I64
	28:  {1, 8},     // GGML_TYPE_F64
	29:  {256, 56},  // GGML_TYPE_IQ1_M
	30:  {1, 2},     // GGML_TYPE_BF16
	34:  {256, 54},  // GGML_TYPE_TQ1_0
	35:  {256, 66},  // GGML_TYPE_TQ2_0
	39:  {32, 17},   // GGML_TYPE_MXFP4
	40:  {64, 36},   // GGML_TYPE_NVFP4
	41:  {128, 18},  // GGML_TYPE_Q1_0
	42:  {32, 10},   // GGML_TYPE_Q2_0
	43:  {1, 1},     // GGML_TYPE_F8_E4M3
	143: {128, 22},  // GGML_TYPE_PTQ1_0
}

// GGUFHeader holds validated header and key architectural metadata extracted
// from a GGUF v2/v3 file.
type GGUFHeader struct {
	Version          uint32 `json:"version"`
	TensorCount      uint64 `json:"tensor_count"`
	MetadataKVCount  uint64 `json:"metadata_kv_count"`
	Alignment        uint64 `json:"alignment"`
	TensorDataOffset uint64 `json:"tensor_data_offset"`
	Architecture     string `json:"architecture,omitempty"`
	ModelName        string `json:"model_name,omitempty"`
	ContextLength    uint64 `json:"context_length,omitempty"`
	BlockCount       uint64 `json:"block_count,omitempty"`
	EmbeddingLength  uint64 `json:"embedding_length,omitempty"`
	HeadCount        uint64 `json:"head_count,omitempty"`
	HeadCountKV      uint64 `json:"head_count_kv,omitempty"`
	KeyLength        uint64 `json:"key_length,omitempty"`
	ValueLength      uint64 `json:"value_length,omitempty"`
	SplitCount       uint64 `json:"split_count,omitempty"`
	HasChatTemplate  bool   `json:"has_chat_template"`
}

// GGUFMemoryEstimate breaks down the full UMA residency footprint for admission
// control (weights + KV cache + Metal/runtime scratch + safety margin).
type GGUFMemoryEstimate struct {
	WeightsMB         int `json:"weights_mb"`
	KVHeadroomMB      int `json:"kv_headroom_mb"`
	RuntimeOverheadMB int `json:"runtime_overhead_mb"`
	SafetyMarginMB    int `json:"safety_margin_mb"`
	TotalMB           int `json:"total_mb"`
}

// GGUFArtifact is a validated native GGUF model discovered on disk.
type GGUFArtifact struct {
	ID                string              `json:"id"`
	Path              string              `json:"path"`
	SHA256            string              `json:"sha256"`
	FileBytes         int64               `json:"file_bytes"`
	Header            GGUFHeader          `json:"header"`
	Memory            GGUFMemoryEstimate  `json:"memory"`
	EstimatedMemoryMB int                 `json:"estimated_memory_mb"`
	Capabilities      BackendCapabilities `json:"capabilities"`
	Compatibility     ModelCompatibility  `json:"compatibility"`
}

// ChatMLFallbackWarning is emitted whenever EVR_ALLOW_CHATML_FALLBACK=1 is
// explicitly enabled for a model with a missing or unsupported chat template.
type ChatMLFallbackWarning struct {
	ModelID         string `json:"model_id"`
	TemplateState   string `json:"template_state"`
	DevelopmentOnly bool   `json:"development_only"`
	Reason          string `json:"reason"`
}

// NativeGGUFCapabilities returns the accurate capability record for the
// in-process libllama GGUF backend.
func NativeGGUFCapabilities() BackendCapabilities {
	return BackendCapabilities{
		TextStreaming:            true,
		ToolCallStreaming:        false,
		ToolCallMode:             "buffered_until_finish",
		SingleFileNative:         true,
		SplitGGUFNative:          false,
		MultimodalNative:         false,
		MMProjNative:             false,
		CancellationBeforeDecode: true,
		CancellationDuringDecode: true,
		UnloadReload:             true,
		NativeBackend:            "libllama",
		FallbackBackend:          "gguf_provider.py",
	}
}

var splitGGUFNameRe = regexp.MustCompile(`(?i)-\d{5}-of-\d{5}\.gguf$`)

func isSplitGGUF(hdr GGUFHeader, filename string) bool {
	if hdr.SplitCount > 1 {
		return true
	}
	return splitGGUFNameRe.MatchString(strings.TrimSpace(filename))
}

// EvaluateGGUFCompatibility classifies a validated GGUF file's native
// compatibility honestly without over-claiming split GGUF, mmproj, or
// missing-template support.
func EvaluateGGUFCompatibility(hdr GGUFHeader, filename string) ModelCompatibility {
	if isNonChatGGUFArchitecture(hdr.Architecture, filename) {
		return ModelCompatibility{
			Compatible:        false,
			Unsupported:       true,
			FallbackAvailable: true,
			Reason:            "mmproj/vision projector is not supported natively",
		}
	}
	if isSplitGGUF(hdr, filename) {
		return ModelCompatibility{
			Compatible:        false,
			Unsupported:       true,
			FallbackAvailable: true,
			Reason:            "split GGUF is not yet supported natively",
		}
	}
	if !hdr.HasChatTemplate {
		devFallback := os.Getenv("EVR_ALLOW_CHATML_FALLBACK") == "1"
		reason := "missing chat template"
		if devFallback {
			reason = "missing chat template (development-only ChatML fallback enabled via EVR_ALLOW_CHATML_FALLBACK=1)"
		}
		return ModelCompatibility{
			Compatible:        false,
			Unsupported:       true,
			FallbackAvailable: true,
			Reason:            reason,
			TemplateState:     "missing",
			DevFallbackOnly:   devFallback,
		}
	}
	return ModelCompatibility{
		Compatible:        true,
		Unsupported:       false,
		FallbackAvailable: true,
		Reason:            "native single-file text GGUF supported",
		TemplateState:     "present",
	}
}

// FormatGGUFChatPrompt applies a model's native llama.cpp chat template and
// fails closed on missing or unsupported templates unless the explicit
// development-only EVR_ALLOW_CHATML_FALLBACK=1 flag is enabled.
func FormatGGUFChatPrompt(
	modelID string,
	messages []Message,
	applyTemplate func([]Message) (prompt string, templateState string, err error),
	onWarn func(ChatMLFallbackWarning),
) (string, string, error) {
	if len(messages) == 0 {
		return "", "", NewNonFallbackError(errors.New("messages must not be empty"))
	}
	prompt, state, err := applyTemplate(messages)
	if err == nil && state == "supported" && strings.TrimSpace(prompt) != "" {
		return prompt, "supported", nil
	}
	if state == "" {
		state = "unsupported"
	}
	if os.Getenv("EVR_ALLOW_CHATML_FALLBACK") != "1" {
		reason := "unsupported chat template"
		if state == "missing" {
			reason = "missing chat template"
		}
		return "", state, NewNonFallbackError(fmt.Errorf(
			"native GGUF model %q incompatible: %s (set EVR_ALLOW_CHATML_FALLBACK=1 for development-only ChatML fallback, or use gguf_provider.py)",
			modelID, reason,
		))
	}
	warn := ChatMLFallbackWarning{
		ModelID:         modelID,
		TemplateState:   state,
		DevelopmentOnly: true,
		Reason:          fmt.Sprintf("using development-only ChatML fallback because chat template is %s", state),
	}
	if raw, mErr := json.Marshal(warn); mErr == nil {
		log.Printf("WARNING native GGUF chat template fallback: %s", string(raw))
	}
	if onWarn != nil {
		onWarn(warn)
	}
	var sb strings.Builder
	for _, m := range messages {
		role := strings.TrimSpace(m.Role)
		if role == "" {
			role = "user"
		}
		sb.WriteString("<|im_start|>")
		sb.WriteString(role)
		sb.WriteByte('\n')
		sb.WriteString(m.Content)
		sb.WriteString("<|im_end|>\n")
	}
	sb.WriteString("<|im_start|>assistant\n")
	return sb.String(), state, nil
}

// EstimateGGUFMemoryMB computes a conservative UMA footprint for a GGUF model
// running at effectiveCtx tokens with FP16 KV cache and Metal compute scratch.
func EstimateGGUFMemoryMB(fileBytes int64, hdr GGUFHeader, effectiveCtx int) GGUFMemoryEstimate {
	if effectiveCtx <= 0 {
		effectiveCtx = ggufDefaultCtxLen
	}
	if hdr.ContextLength > 0 && uint64(effectiveCtx) > hdr.ContextLength {
		effectiveCtx = int(hdr.ContextLength)
	}

	weightsMB := int(math.Ceil(float64(fileBytes) / (1024 * 1024)))
	if weightsMB < 1 {
		weightsMB = 1
	}

	// KV cache estimate: 2 (K+V) * layers * kv_heads * head_dim * 2 bytes (f16) * ctx.
	kvBytes := uint64(0)
	layers := hdr.BlockCount
	if layers > 0 {
		kvHeads := hdr.HeadCountKV
		if kvHeads == 0 {
			kvHeads = hdr.HeadCount
		}
		if kvHeads == 0 {
			kvHeads = 8
		}
		keyLen := hdr.KeyLength
		valLen := hdr.ValueLength
		if keyLen == 0 || valLen == 0 {
			headDim := uint64(128)
			if hdr.EmbeddingLength > 0 && hdr.HeadCount > 0 {
				headDim = hdr.EmbeddingLength / hdr.HeadCount
				if headDim == 0 {
					headDim = 128
				}
			}
			if keyLen == 0 {
				keyLen = headDim
			}
			if valLen == 0 {
				valLen = headDim
			}
		}
		// (keyLen + valLen) * 2 bytes (FP16) per layer per kvHead per token.
		kvBytes = layers * kvHeads * (keyLen + valLen) * 2 * uint64(effectiveCtx)
	}
	kvMB := int(math.Ceil(float64(kvBytes) / (1024 * 1024)))
	if kvMB < 64 {
		kvMB = 64
	}

	// Metal compute graph buffers, logits, tokenizer, and runtime allocations.
	runtimeMB := int(math.Ceil(float64(weightsMB) * 0.15))
	if runtimeMB < 128 {
		runtimeMB = 128
	}

	// Safety margin: max(128 MB, 5% of weights+kv).
	safetyMB := int(math.Ceil(float64(weightsMB+kvMB) * 0.05))
	if safetyMB < 128 {
		safetyMB = 128
	}

	totalMB := weightsMB + kvMB + runtimeMB + safetyMB
	return GGUFMemoryEstimate{
		WeightsMB:         weightsMB,
		KVHeadroomMB:      kvMB,
		RuntimeOverheadMB: runtimeMB,
		SafetyMarginMB:    safetyMB,
		TotalMB:           totalMB,
	}
}

func alignUpU64(n, alignment uint64) (uint64, bool) {
	if alignment <= 1 {
		return n, true
	}
	rem := n % alignment
	if rem == 0 {
		return n, true
	}
	pad := alignment - rem
	if n > math.MaxUint64-pad {
		return 0, false
	}
	return n + pad, true
}

// ggufReader tracks byte position against fileSize to prevent unbounded reads
// or integer overflows on malformed GGUF files.
type ggufReader struct {
	r        *bufio.Reader
	pos      uint64
	fileSize uint64
}

func (g *ggufReader) remaining() uint64 {
	if g.pos >= g.fileSize {
		return 0
	}
	return g.fileSize - g.pos
}

func (g *ggufReader) readFull(buf []byte) error {
	if uint64(len(buf)) > g.remaining() {
		return fmt.Errorf("unexpected EOF at offset %d (need %d bytes, %d remaining)", g.pos, len(buf), g.remaining())
	}
	n, err := io.ReadFull(g.r, buf)
	g.pos += uint64(n)
	if err != nil {
		return fmt.Errorf("read at offset %d: %w", g.pos, err)
	}
	return nil
}

func (g *ggufReader) skip(n uint64) error {
	if n > g.remaining() {
		return fmt.Errorf("skip %d bytes exceeds remaining file size %d at offset %d", n, g.remaining(), g.pos)
	}
	for n > 0 {
		step := int64(n)
		if step > 1<<20 {
			step = 1 << 20
		}
		discarded, err := io.CopyN(io.Discard, g.r, step)
		g.pos += uint64(discarded)
		if err != nil {
			return fmt.Errorf("skip at offset %d: %w", g.pos, err)
		}
		n -= uint64(discarded)
	}
	return nil
}

func (g *ggufReader) readU8() (uint8, error) {
	var b [1]byte
	if err := g.readFull(b[:]); err != nil {
		return 0, err
	}
	return b[0], nil
}

func (g *ggufReader) readU16() (uint16, error) {
	var b [2]byte
	if err := g.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b[:]), nil
}

func (g *ggufReader) readU32() (uint32, error) {
	var b [4]byte
	if err := g.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (g *ggufReader) readU64() (uint64, error) {
	var b [8]byte
	if err := g.readFull(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func (g *ggufReader) readString(maxLen uint64) (string, error) {
	n, err := g.readU64()
	if err != nil {
		return "", err
	}
	if n > maxLen {
		return "", fmt.Errorf("gguf string length %d exceeds cap %d", n, maxLen)
	}
	if n > g.remaining() {
		return "", fmt.Errorf("gguf string length %d exceeds remaining bytes %d", n, g.remaining())
	}
	buf := make([]byte, n)
	if err := g.readFull(buf); err != nil {
		return "", err
	}
	if !utf8.Valid(buf) {
		return "", errors.New("gguf string contains invalid UTF-8")
	}
	return string(buf), nil
}

func ggufScalarSize(vtype uint32) (uint64, bool) {
	switch vtype {
	case ggufTypeUint8, ggufTypeInt8, ggufTypeBool:
		return 1, true
	case ggufTypeUint16, ggufTypeInt16:
		return 2, true
	case ggufTypeUint32, ggufTypeInt32, ggufTypeFloat32:
		return 4, true
	case ggufTypeUint64, ggufTypeInt64, ggufTypeFloat64:
		return 8, true
	default:
		return 0, false
	}
}

func (g *ggufReader) readValue(vtype uint32, capture bool, depth int) (any, error) {
	if depth > ggufMaxArrayDepth {
		return nil, errors.New("gguf metadata array nesting exceeds maximum depth")
	}
	switch vtype {
	case ggufTypeUint8:
		v, err := g.readU8()
		return uint64(v), err
	case ggufTypeInt8:
		v, err := g.readU8()
		return int64(int8(v)), err
	case ggufTypeBool:
		v, err := g.readU8()
		if err != nil {
			return nil, err
		}
		if v > 1 {
			return nil, fmt.Errorf("invalid gguf bool value %d", v)
		}
		return v == 1, nil
	case ggufTypeUint16:
		v, err := g.readU16()
		return uint64(v), err
	case ggufTypeInt16:
		v, err := g.readU16()
		return int64(int16(v)), err
	case ggufTypeUint32:
		v, err := g.readU32()
		return uint64(v), err
	case ggufTypeInt32:
		v, err := g.readU32()
		return int64(int32(v)), err
	case ggufTypeFloat32:
		v, err := g.readU32()
		return math.Float32frombits(v), err
	case ggufTypeUint64:
		return g.readU64()
	case ggufTypeInt64:
		v, err := g.readU64()
		return int64(v), err
	case ggufTypeFloat64:
		v, err := g.readU64()
		return math.Float64frombits(v), err
	case ggufTypeString:
		if capture {
			return g.readString(ggufMaxStringBytes)
		}
		n, err := g.readU64()
		if err != nil {
			return nil, err
		}
		if n > ggufMaxStringBytes {
			return nil, fmt.Errorf("gguf string length %d exceeds cap %d", n, ggufMaxStringBytes)
		}
		return nil, g.skip(n)
	case ggufTypeArray:
		elemType, err := g.readU32()
		if err != nil {
			return nil, err
		}
		if elemType > ggufTypeFloat64 {
			return nil, fmt.Errorf("unknown gguf array element type %d", elemType)
		}
		count, err := g.readU64()
		if err != nil {
			return nil, err
		}
		if count > ggufMaxArrayLen {
			return nil, fmt.Errorf("gguf array length %d exceeds cap %d", count, ggufMaxArrayLen)
		}
		if sz, isScalar := ggufScalarSize(elemType); isScalar {
			totalBytes, ok := mulU64(count, sz)
			if !ok {
				return nil, errors.New("gguf array byte size overflow")
			}
			return nil, g.skip(totalBytes)
		}
		for i := uint64(0); i < count; i++ {
			if _, err := g.readValue(elemType, false, depth+1); err != nil {
				return nil, err
			}
		}
		return nil, nil
	default:
		return nil, fmt.Errorf("unknown gguf metadata value type %d", vtype)
	}
}

func asUint64(v any) (uint64, bool) {
	switch n := v.(type) {
	case uint64:
		return n, true
	case int64:
		if n >= 0 {
			return uint64(n), true
		}
	}
	return 0, false
}

// ValidateGGUF performs strict GGUF v2/v3 magic, header, metadata KV, tensor
// table, overflow, bounds, and non-overlap validation against the file's actual
// size, and computes the full artifact SHA-256 hash.
func ValidateGGUF(path string) (GGUFArtifact, error) {
	clean := filepath.Clean(path)
	linfo, err := os.Lstat(clean)
	if err != nil {
		return GGUFArtifact{}, fmt.Errorf("lstat: %w", err)
	}
	if linfo.Mode()&os.ModeSymlink != 0 {
		return GGUFArtifact{}, errors.New("symlinks are skipped by default")
	}
	if !linfo.Mode().IsRegular() {
		return GGUFArtifact{}, errors.New("not a regular file")
	}
	fileSize := linfo.Size()
	if fileSize < 24 {
		return GGUFArtifact{}, fmt.Errorf("file too small (%d bytes) for GGUF header", fileSize)
	}

	f, err := os.Open(clean)
	if err != nil {
		return GGUFArtifact{}, fmt.Errorf("open: %w", err)
	}
	defer f.Close()

	gr := &ggufReader{
		r:        bufio.NewReaderSize(f, 64*1024),
		fileSize: uint64(fileSize),
	}

	var magic [4]byte
	if err := gr.readFull(magic[:]); err != nil {
		return GGUFArtifact{}, fmt.Errorf("read magic: %w", err)
	}
	if string(magic[:]) != ggufMagic {
		return GGUFArtifact{}, fmt.Errorf("invalid GGUF magic %q", string(magic[:]))
	}

	version, err := gr.readU32()
	if err != nil {
		return GGUFArtifact{}, fmt.Errorf("read version: %w", err)
	}
	if version < ggufMinVersion || version > ggufMaxVersion {
		return GGUFArtifact{}, fmt.Errorf("unsupported GGUF version %d (supported: %d..%d)", version, ggufMinVersion, ggufMaxVersion)
	}

	tensorCount, err := gr.readU64()
	if err != nil {
		return GGUFArtifact{}, fmt.Errorf("read tensor_count: %w", err)
	}
	if tensorCount == 0 || tensorCount > ggufMaxTensorCount {
		return GGUFArtifact{}, fmt.Errorf("invalid tensor_count %d", tensorCount)
	}

	kvCount, err := gr.readU64()
	if err != nil {
		return GGUFArtifact{}, fmt.Errorf("read metadata_kv_count: %w", err)
	}
	if kvCount > ggufMaxKVCount {
		return GGUFArtifact{}, fmt.Errorf("metadata_kv_count %d exceeds cap %d", kvCount, ggufMaxKVCount)
	}

	hdr := GGUFHeader{
		Version:         version,
		TensorCount:     tensorCount,
		MetadataKVCount: kvCount,
		Alignment:       ggufDefaultAlignment,
	}

	capturedNums := make(map[string]uint64, 16)
	for i := uint64(0); i < kvCount; i++ {
		key, err := gr.readString(4096)
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("metadata key %d: %w", i, err)
		}
		if key == "" {
			return GGUFArtifact{}, fmt.Errorf("metadata key %d is empty", i)
		}
		vtype, err := gr.readU32()
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("metadata %q value type: %w", key, err)
		}
		capture := key == "general.architecture" ||
			key == "general.name" ||
			key == "general.alignment" ||
			key == "split.count" ||
			key == "tokenizer.chat_template" ||
			strings.HasSuffix(key, ".context_length") ||
			strings.HasSuffix(key, ".block_count") ||
			strings.HasSuffix(key, ".embedding_length") ||
			strings.HasSuffix(key, ".attention.head_count") ||
			strings.HasSuffix(key, ".attention.head_count_kv") ||
			strings.HasSuffix(key, ".attention.key_length") ||
			strings.HasSuffix(key, ".attention.value_length")

		val, err := gr.readValue(vtype, capture, 0)
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("metadata %q: %w", key, err)
		}
		switch key {
		case "general.architecture":
			if s, ok := val.(string); ok {
				hdr.Architecture = strings.TrimSpace(s)
			}
		case "general.name":
			if s, ok := val.(string); ok {
				hdr.ModelName = strings.TrimSpace(s)
			}
		case "general.alignment":
			n, ok := asUint64(val)
			if !ok || n == 0 || (n&(n-1)) != 0 || n > 1<<20 {
				return GGUFArtifact{}, fmt.Errorf("invalid general.alignment %v", val)
			}
			hdr.Alignment = n
		case "split.count":
			if n, ok := asUint64(val); ok {
				hdr.SplitCount = n
			}
		case "tokenizer.chat_template":
			if s, ok := val.(string); ok && strings.TrimSpace(s) != "" {
				hdr.HasChatTemplate = true
			}
		default:
			if capture {
				if n, ok := asUint64(val); ok {
					capturedNums[key] = n
				}
			}
		}
	}

	if hdr.Architecture != "" {
		arch := hdr.Architecture
		hdr.ContextLength = capturedNums[arch+".context_length"]
		hdr.BlockCount = capturedNums[arch+".block_count"]
		hdr.EmbeddingLength = capturedNums[arch+".embedding_length"]
		hdr.HeadCount = capturedNums[arch+".attention.head_count"]
		hdr.HeadCountKV = capturedNums[arch+".attention.head_count_kv"]
		hdr.KeyLength = capturedNums[arch+".attention.key_length"]
		hdr.ValueLength = capturedNums[arch+".attention.value_length"]
	}

	type rawTensor struct {
		name   string
		offset uint64
		nbytes uint64
	}
	tensors := make([]rawTensor, 0, tensorCount)
	seenTensors := make(map[string]struct{}, tensorCount)

	for i := uint64(0); i < tensorCount; i++ {
		name, err := gr.readString(4096)
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("tensor %d name: %w", i, err)
		}
		if name == "" {
			return GGUFArtifact{}, fmt.Errorf("tensor %d has empty name", i)
		}
		if _, dup := seenTensors[name]; dup {
			return GGUFArtifact{}, fmt.Errorf("duplicate tensor name %q", name)
		}
		seenTensors[name] = struct{}{}

		nDims, err := gr.readU32()
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("tensor %q n_dims: %w", name, err)
		}
		if nDims == 0 || nDims > ggufMaxDims {
			return GGUFArtifact{}, fmt.Errorf("tensor %q invalid n_dims %d", name, nDims)
		}
		var dims [ggufMaxDims]uint64
		elems := uint64(1)
		for d := uint32(0); d < nDims; d++ {
			dim, err := gr.readU64()
			if err != nil {
				return GGUFArtifact{}, fmt.Errorf("tensor %q dim[%d]: %w", name, d, err)
			}
			if dim == 0 {
				return GGUFArtifact{}, fmt.Errorf("tensor %q has zero dim at axis %d", name, d)
			}
			dims[d] = dim
			var ok bool
			elems, ok = mulU64(elems, dim)
			if !ok {
				return GGUFArtifact{}, fmt.Errorf("tensor %q element count overflow", name)
			}
		}

		ggmlType, err := gr.readU32()
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("tensor %q type: %w", name, err)
		}
		info, known := ggmlTypeTable[ggmlType]
		if !known {
			return GGUFArtifact{}, fmt.Errorf("tensor %q unsupported ggml_type %d", name, ggmlType)
		}
		if info.blockSize > 1 && dims[0]%info.blockSize != 0 {
			return GGUFArtifact{}, fmt.Errorf("tensor %q dim[0]=%d not divisible by block_size=%d", name, dims[0], info.blockSize)
		}
		blocks := elems / info.blockSize
		nbytes, ok := mulU64(blocks, info.typeSize)
		if !ok {
			return GGUFArtifact{}, fmt.Errorf("tensor %q byte size overflow", name)
		}

		offset, err := gr.readU64()
		if err != nil {
			return GGUFArtifact{}, fmt.Errorf("tensor %q offset: %w", name, err)
		}
		tensors = append(tensors, rawTensor{name: name, offset: offset, nbytes: nbytes})
	}

	tensorDataOffset, ok := alignUpU64(gr.pos, hdr.Alignment)
	if !ok || tensorDataOffset > uint64(fileSize) {
		return GGUFArtifact{}, fmt.Errorf("tensor data offset %d exceeds file size %d", tensorDataOffset, fileSize)
	}
	hdr.TensorDataOffset = tensorDataOffset

	type span struct {
		name  string
		start uint64
		end   uint64
	}
	spans := make([]span, 0, len(tensors))
	for _, t := range tensors {
		absStart, ok := addU64(tensorDataOffset, t.offset)
		if !ok {
			return GGUFArtifact{}, fmt.Errorf("tensor %q offset overflow (%d + %d)", t.name, tensorDataOffset, t.offset)
		}
		absEnd, ok := addU64(absStart, t.nbytes)
		if !ok {
			return GGUFArtifact{}, fmt.Errorf("tensor %q end overflow (%d + %d)", t.name, absStart, t.nbytes)
		}
		if absStart < tensorDataOffset || absEnd > uint64(fileSize) {
			return GGUFArtifact{}, fmt.Errorf("tensor %q range [%d..%d) outside file bounds [%d..%d)", t.name, absStart, absEnd, tensorDataOffset, fileSize)
		}
		spans = append(spans, span{name: t.name, start: absStart, end: absEnd})
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return GGUFArtifact{}, fmt.Errorf("overlapping tensors %q and %q", spans[i-1].name, spans[i].name)
		}
	}

	// Compute full artifact SHA-256 for auditable provenance.
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return GGUFArtifact{}, fmt.Errorf("seek for sha256: %w", err)
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return GGUFArtifact{}, fmt.Errorf("sha256: %w", err)
	}

	mem := EstimateGGUFMemoryMB(fileSize, hdr, ggufDefaultCtxLen)
	stem := strings.TrimSuffix(filepath.Base(clean), filepath.Ext(clean))
	compat := EvaluateGGUFCompatibility(hdr, filepath.Base(clean))
	return GGUFArtifact{
		ID:                "gguf/" + stem,
		Path:              clean,
		SHA256:            "sha256:" + hex.EncodeToString(h.Sum(nil)),
		FileBytes:         fileSize,
		Header:            hdr,
		Memory:            mem,
		EstimatedMemoryMB: mem.TotalMB,
		Capabilities:      NativeGGUFCapabilities(),
		Compatibility:     compat,
	}, nil
}

// hasGGUFMagicPrefix reads only the first 4 bytes of path to avoid opening or
// hashing unrelated files during model-root discovery.
func hasGGUFMagicPrefix(path string) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	var prefix [4]byte
	n, err := io.ReadFull(f, prefix[:])
	if err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return false, nil
		}
		return false, err
	}
	return n == 4 && string(prefix[:]) == ggufMagic, nil
}

func isNonChatGGUFArchitecture(arch, filename string) bool {
	lowArch := strings.ToLower(strings.TrimSpace(arch))
	lowName := strings.ToLower(strings.TrimSpace(filename))
	if lowArch == "clip" || strings.HasPrefix(lowArch, "mmproj") {
		return true
	}
	return strings.HasPrefix(lowName, "mmproj")
}

// ScanGGUFModelRoot walks root without following symlinks, sniffs 4-byte GGUF
// magic headers, validates every candidate's metadata and tensor bounds, and
// skips invalid or non-chat projector files with structured warnings.
func ScanGGUFModelRoot(root string) ([]GGUFArtifact, []ScanWarning, error) {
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

	var artifacts []GGUFArtifact
	var warnings []ScanWarning
	seenIDs := make(map[string]string)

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
			if strings.EqualFold(filepath.Ext(path), ".gguf") {
				warnings = append(warnings, ScanWarning{Path: path, Reason: "symlink skipped by default"})
			}
			return nil
		}
		if d.IsDir() {
			return nil
		}
		isGGUFExt := strings.EqualFold(filepath.Ext(path), ".gguf")
		matched, prefixErr := hasGGUFMagicPrefix(path)
		if prefixErr != nil {
			if isGGUFExt {
				warnings = append(warnings, ScanWarning{Path: path, Reason: prefixErr.Error()})
			}
			return nil
		}
		if !matched {
			if isGGUFExt {
				warnings = append(warnings, ScanWarning{Path: path, Reason: "file has .gguf extension but lacks GGUF magic"})
			}
			return nil
		}
		art, valErr := ValidateGGUF(path)
		if valErr != nil {
			warnings = append(warnings, ScanWarning{Path: path, Reason: valErr.Error()})
			return nil
		}
		if isNonChatGGUFArchitecture(art.Header.Architecture, filepath.Base(path)) {
			warnings = append(warnings, ScanWarning{
				Path:   path,
				Reason: art.Compatibility.Reason,
			})
			return nil
		}
		if isSplitGGUF(art.Header, filepath.Base(path)) {
			warnings = append(warnings, ScanWarning{
				Path:   path,
				Reason: art.Compatibility.Reason,
			})
			return nil
		}
		if prev, dup := seenIDs[art.ID]; dup {
			warnings = append(warnings, ScanWarning{
				Path:   path,
				Reason: fmt.Sprintf("duplicate model ID %q (already discovered at %s)", art.ID, prev),
			})
			return nil
		}
		seenIDs[art.ID] = path
		artifacts = append(artifacts, art)
		return nil
	})
	if err != nil {
		return artifacts, warnings, err
	}
	sort.Slice(artifacts, func(i, j int) bool { return artifacts[i].ID < artifacts[j].ID })
	return artifacts, warnings, nil
}

// RegisterNativeGGUFModels scans root for validated GGUF artifacts and registers
// them as native in-process libllama backends (lazy-loaded on first use,
// unloadable via the UMA residency manager). Invalid models are skipped with
// structured warnings so startup never crashes.
func RegisterNativeGGUFModels(root string, registry *ProviderRegistry) ([]GGUFArtifact, []ScanWarning, error) {
	artifacts, warnings, err := ScanGGUFModelRoot(root)
	if err != nil {
		return nil, warnings, err
	}
	var registered []GGUFArtifact
	for _, art := range artifacts {
		backend, err := NewGGUFBackend(art.Path, art)
		if err != nil {
			warnings = append(warnings, ScanWarning{Path: art.Path, Reason: fmt.Sprintf("native GGUF init failed: %v", err)})
			continue
		}
		if binder, ok := backend.(interface {
			BindRegistry(r *ProviderRegistry, id string, memoryMB int)
		}); ok {
			binder.BindRegistry(registry, art.ID, art.EstimatedMemoryMB)
		}
		if err := registry.Register(art.ID, "gguf-native", backend); err != nil {
			warnings = append(warnings, ScanWarning{Path: art.Path, Reason: fmt.Sprintf("register skipped: %v", err)})
			continue
		}
		log.Printf("registered native GGUF model %s (arch=%s, %d MB est. [w=%d kv=%d rt=%d m=%d], %s) from %s",
			art.ID, art.Header.Architecture, art.EstimatedMemoryMB,
			art.Memory.WeightsMB, art.Memory.KVHeadroomMB, art.Memory.RuntimeOverheadMB, art.Memory.SafetyMarginMB,
			art.SHA256[:19], art.Path)
		registered = append(registered, art)
	}
	return registered, warnings, nil
}
