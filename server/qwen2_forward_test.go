package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type qwen2ForwardGoldenStep struct {
	TokenIDs           []int     `json:"token_ids"`
	Offset             int       `json:"offset"`
	EmbeddingFirst64   []float32 `json:"embedding_first_64,omitempty"`
	EmbeddingL2Norm    float64   `json:"embedding_l2_norm,omitempty"`
	Layer0First64      []float32 `json:"layer0_first_64,omitempty"`
	Layer0L2Norm       float64   `json:"layer0_l2_norm,omitempty"`
	FinalHiddenFirst64 []float32 `json:"final_hidden_first_64,omitempty"`
	FinalHiddenL2Norm  float64   `json:"final_hidden_l2_norm,omitempty"`
	NextTokenID        int       `json:"next_token_id"`
	NextTokenText      string    `json:"next_token_text"`
	Top5TokenIDs       []int     `json:"top5_token_ids"`
	Top5Logits         []float32 `json:"top5_logits"`
	LogitsFirst64      []float32 `json:"logits_first_64"`
}

type qwen2ForwardGoldenFile struct {
	SchemaVersion       string                 `json:"schema_version"`
	ModelDir            string                 `json:"model_dir"`
	OracleBackend       string                 `json:"oracle_backend"`
	ConfigSHA256        string                 `json:"config_sha256"`
	WeightsHeaderSHA256 string                 `json:"weights_header_sha256"`
	TokenizerHash       string                 `json:"tokenizer_hash"`
	Prompt              string                 `json:"prompt"`
	Prefill             qwen2ForwardGoldenStep `json:"prefill"`
	DecodeStep1         qwen2ForwardGoldenStep `json:"decode_step1"`
}

func vecL2Norm(v []float32) float64 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	return math.Sqrt(sum)
}

func vecMaxAbsDiff(a, b []float32) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	maxD := 0.0
	for i := 0; i < n; i++ {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > maxD {
			maxD = d
		}
	}
	return maxD
}

func vecCosineSim(a, b []float32) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var dot, na, nb float64
	for i := 0; i < n; i++ {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestQwen2SafetensorsAllowlistAndRejections(t *testing.T) {
	modelDir := "/Users/tk/projects/models/evr-qwen"
	if _, err := os.Stat(filepath.Join(modelDir, "model.safetensors")); err != nil {
		t.Skipf("evr-qwen not present at %s: %v", modelDir, err)
	}

	goldenPath := filepath.Join("testdata", "qwen2_forward_golden_v1.json")
	rawGolden, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read forward golden fixture: %v", err)
	}
	var golden qwen2ForwardGoldenFile
	if err := json.Unmarshal(rawGolden, &golden); err != nil {
		t.Fatalf("parse forward golden fixture: %v", err)
	}

	// 1. Real model must pass strict 735-tensor allowlist + tokenizer hash pairing.
	manifest, err := ValidateQwen2Safetensors(modelDir, golden.TokenizerHash)
	if err != nil {
		t.Fatalf("ValidateQwen2Safetensors failed on evr-qwen: %v", err)
	}
	if manifest.TensorCount != 735 {
		t.Fatalf("tensor count = %d, want 735", manifest.TensorCount)
	}
	if manifest.ConfigSHA256 != golden.ConfigSHA256 {
		t.Fatalf("config sha mismatch: %s vs %s", manifest.ConfigSHA256, golden.ConfigSHA256)
	}
	if manifest.WeightsHeaderSHA256 != golden.WeightsHeaderSHA256 {
		t.Fatalf("weights header sha mismatch: %s vs %s", manifest.WeightsHeaderSHA256, golden.WeightsHeaderSHA256)
	}

	// Verify KV-cache spec [1, 4, capacity, 128] in BF16 across 28 layers.
	kvSpec, err := NewQwen2KVCacheSpec(&manifest.Config, 2048)
	if err != nil {
		t.Fatalf("NewQwen2KVCacheSpec: %v", err)
	}
	wantShape := [4]int{1, 4, 2048, 128}
	if kvSpec.Shape() != wantShape || kvSpec.DType != "BF16" {
		t.Fatalf("KV cache spec = %v %s, want %v BF16", kvSpec.Shape(), kvSpec.DType, wantShape)
	}
	wantTotalBytes := int64(28) * int64(2) * int64(2) * int64(4*2048*128)
	if kvSpec.TotalBytes() != wantTotalBytes {
		t.Fatalf("KV cache total bytes = %d, want %d", kvSpec.TotalBytes(), wantTotalBytes)
	}

	// 2. Tokenizer hash mismatch must fail closed.
	if _, err := ValidateQwen2Safetensors(modelDir, "sha256:deadbeef"); err == nil {
		t.Fatal("expected tokenizer hash pairing mismatch error, got nil")
	}

	// 3. Synthetic safetensors rejections (missing tensor, extra tensor, dtype mismatch).
	tmpDir := t.TempDir()
	for _, fn := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"} {
		data, err := os.ReadFile(filepath.Join(modelDir, fn))
		if err != nil {
			t.Fatalf("read %s: %v", fn, err)
		}
		if err := os.WriteFile(filepath.Join(tmpDir, fn), data, 0o644); err != nil {
			t.Fatalf("write %s: %v", fn, err)
		}
	}

	writeFakeSF := func(hdr map[string]any, dataLen int) {
		hdrBytes, err := json.Marshal(hdr)
		if err != nil {
			t.Fatalf("marshal fake hdr: %v", err)
		}
		f, err := os.Create(filepath.Join(tmpDir, "model.safetensors"))
		if err != nil {
			t.Fatalf("create fake sf: %v", err)
		}
		defer f.Close()
		_ = binary.Write(f, binary.LittleEndian, uint64(len(hdrBytes)))
		_, _ = f.Write(hdrBytes)
		if dataLen > 0 {
			_, _ = f.Write(make([]byte, dataLen))
		}
	}

	// Missing tensors (only 1 tensor present)
	writeFakeSF(map[string]any{
		"model.norm.weight": map[string]any{
			"dtype":        "BF16",
			"shape":        []int{3584},
			"data_offsets": []int{0, 7168},
		},
	}, 7168)
	if _, err := ValidateQwen2Safetensors(tmpDir, ""); err == nil || !strings.Contains(err.Error(), "missing") {
		t.Fatalf("expected missing tensor error, got: %v", err)
	}

	// Unexpected tensor not in 735-tensor allowlist
	writeFakeSF(map[string]any{
		"rogue.extra.weight": map[string]any{
			"dtype":        "BF16",
			"shape":        []int{4},
			"data_offsets": []int{0, 8},
		},
	}, 8)
	if _, err := ValidateQwen2Safetensors(tmpDir, ""); err == nil || !strings.Contains(err.Error(), "unexpected tensor") {
		t.Fatalf("expected unexpected tensor error, got: %v", err)
	}

	// Dtype mismatch on allowlisted tensor
	writeFakeSF(map[string]any{
		"model.norm.weight": map[string]any{
			"dtype":        "F32",
			"shape":        []int{3584},
			"data_offsets": []int{0, 14336},
		},
	}, 14336)
	if _, err := ValidateQwen2Safetensors(tmpDir, ""); err == nil || !strings.Contains(err.Error(), "dtype mismatch") {
		t.Fatalf("expected dtype mismatch error, got: %v", err)
	}

	t.Logf("PASS 735-tensor allowlist & hash pairing verified (paired=%s, kv_2048=%d MiB)",
		manifest.PairedIdentityHash[:23], kvSpec.TotalBytes()/(1024*1024))
}

func TestQwen2MLXForwardParity(t *testing.T) {
	modelDir := "/Users/tk/projects/models/evr-qwen"
	if _, err := os.Stat(filepath.Join(modelDir, "model.safetensors")); err != nil {
		t.Skipf("evr-qwen not present at %s: %v", modelDir, err)
	}

	goldenPath := filepath.Join("testdata", "qwen2_forward_golden_v1.json")
	rawGolden, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read forward golden fixture: %v", err)
	}
	var golden qwen2ForwardGoldenFile
	if err := json.Unmarshal(rawGolden, &golden); err != nil {
		t.Fatalf("parse forward golden fixture: %v", err)
	}

	// Ensure zero Python execution in Go test runtime.
	t.Setenv("PATH", "")

	model, err := LoadQwen2MLXModel(modelDir, golden.TokenizerHash, Qwen2DeviceAuto)
	if err != nil {
		if strings.Contains(err.Error(), "requires macOS with CGO_ENABLED=1 -tags evr") {
			t.Skipf("skipping native mlx-c forward test in non-CGO build: %v", err)
		}
		t.Fatalf("LoadQwen2MLXModel failed: %v", err)
	}
	defer model.Close()

	// 1. Standalone Embedding test
	embVec, err := model.ForwardEmbedding(golden.Prefill.TokenIDs)
	if err != nil {
		if strings.Contains(err.Error(), "No Metal device available") && os.Getenv("EVR_REQUIRE_METAL") != "1" {
			t.Skipf("735-tensor mlx_load_safetensors + unload succeeded; skipping live Metal forward parity in sandboxed session (run with EVR_REQUIRE_METAL=1 on live Mac terminal): %v", err)
		}
		t.Fatalf("ForwardEmbedding failed: %v", err)
	}
	embDiff := vecMaxAbsDiff(embVec[:64], golden.Prefill.EmbeddingFirst64)
	embCos := vecCosineSim(embVec[:64], golden.Prefill.EmbeddingFirst64)
	if embDiff > 1e-3 || embCos < 0.99999 {
		t.Fatalf("embedding mismatch: max_diff=%g cos=%g", embDiff, embCos)
	}

	// 2. Standalone One-Layer (layer 0) test
	kvOne, err := model.NewKVCache(64)
	if err != nil {
		t.Fatalf("NewKVCache(one-layer) failed: %v", err)
	}
	l0Vec, err := model.ForwardOneLayer(golden.Prefill.TokenIDs, 0, kvOne, 0)
	_ = kvOne.Close()
	if err != nil {
		t.Fatalf("ForwardOneLayer(0) failed: %v", err)
	}
	l0Diff := vecMaxAbsDiff(l0Vec[:64], golden.Prefill.Layer0First64)
	l0Cos := vecCosineSim(l0Vec[:64], golden.Prefill.Layer0First64)
	if l0Cos < 0.999 {
		t.Fatalf("layer 0 mismatch: max_diff=%g cos=%g", l0Diff, l0Cos)
	}

	// 3. Full 28-layer Prefill Forward Pass with KV-cache [1, 4, 128, 128] BF16
	kv, err := model.NewKVCache(128)
	if err != nil {
		t.Fatalf("NewKVCache(full) failed: %v", err)
	}
	defer kv.Close()

	trace0, err := model.ForwardFull(golden.Prefill.TokenIDs, kv, 0, true)
	if err != nil {
		t.Fatalf("ForwardFull(prefill) failed: %v", err)
	}
	if trace0.KVCacheLen != len(golden.Prefill.TokenIDs) {
		t.Fatalf("KVCacheLen = %d, want %d", trace0.KVCacheLen, len(golden.Prefill.TokenIDs))
	}

	fhDiff := vecMaxAbsDiff(trace0.FinalHiddenLastToken[:64], golden.Prefill.FinalHiddenFirst64)
	fhCos := vecCosineSim(trace0.FinalHiddenLastToken[:64], golden.Prefill.FinalHiddenFirst64)
	logitsDiff := vecMaxAbsDiff(trace0.LogitsLastToken[:64], golden.Prefill.LogitsFirst64)
	logitsCos := vecCosineSim(trace0.LogitsLastToken[:64], golden.Prefill.LogitsFirst64)

	if fhCos < 0.999 {
		t.Fatalf("final hidden mismatch: max_diff=%g cos=%g", fhDiff, fhCos)
	}
	if logitsCos < 0.999 {
		t.Fatalf("prefill logits mismatch: max_diff=%g cos=%g", logitsDiff, logitsCos)
	}
	if trace0.NextTokenID != golden.Prefill.NextTokenID {
		t.Fatalf("prefill next_token_id = %d (top5=%v), want %d (top5=%v)",
			trace0.NextTokenID, trace0.Top5TokenIDs, golden.Prefill.NextTokenID, golden.Prefill.Top5TokenIDs)
	}

	// 4. Incremental KV-Cache Decode Step 1 (offset = len(prefill))
	trace1, err := model.ForwardFull(golden.DecodeStep1.TokenIDs, kv, golden.DecodeStep1.Offset, false)
	if err != nil {
		t.Fatalf("ForwardFull(decode step 1) failed: %v", err)
	}
	if trace1.KVCacheLen != len(golden.Prefill.TokenIDs)+1 {
		t.Fatalf("decode step 1 KVCacheLen = %d, want %d", trace1.KVCacheLen, len(golden.Prefill.TokenIDs)+1)
	}
	step1Cos := vecCosineSim(trace1.LogitsLastToken[:64], golden.DecodeStep1.LogitsFirst64)
	step1Diff := vecMaxAbsDiff(trace1.LogitsLastToken[:64], golden.DecodeStep1.LogitsFirst64)
	if step1Cos < 0.999 {
		t.Fatalf("decode step 1 logits mismatch: max_diff=%g cos=%g", step1Diff, step1Cos)
	}
	if trace1.NextTokenID != golden.DecodeStep1.NextTokenID {
		t.Fatalf("decode step 1 next_token_id = %d (top5=%v), want %d (top5=%v)",
			trace1.NextTokenID, trace1.Top5TokenIDs, golden.DecodeStep1.NextTokenID, golden.DecodeStep1.Top5TokenIDs)
	}

	t.Logf("PASS native mlx-c Qwen2 forward parity (device=%s, oracle=%s):", trace0.DeviceUsed, golden.OracleBackend)
	t.Logf("  embedding:    max_diff=%.6f cos=%.6f l2=%.4f (ref=%.4f)", embDiff, embCos, vecL2Norm(embVec), golden.Prefill.EmbeddingL2Norm)
	t.Logf("  layer 0:      max_diff=%.6f cos=%.6f l2=%.4f (ref=%.4f)", l0Diff, l0Cos, vecL2Norm(l0Vec), golden.Prefill.Layer0L2Norm)
	t.Logf("  final hidden: max_diff=%.6f cos=%.6f l2=%.4f (ref=%.4f)", fhDiff, fhCos, vecL2Norm(trace0.FinalHiddenLastToken), golden.Prefill.FinalHiddenL2Norm)
	t.Logf("  prefill:      max_diff=%.6f cos=%.6f next_token=%d (%q) top5=%v", logitsDiff, logitsCos, trace0.NextTokenID, golden.Prefill.NextTokenText, trace0.Top5TokenIDs)
	t.Logf("  decode_step1: max_diff=%.6f cos=%.6f next_token=%d (%q) top5=%v kv_len=%d", step1Diff, step1Cos, trace1.NextTokenID, golden.DecodeStep1.NextTokenText, trace1.Top5TokenIDs, trace1.KVCacheLen)
}
