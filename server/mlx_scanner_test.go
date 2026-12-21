package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type syntheticSafetensorsOpts struct {
	badHeaderLen   bool
	invalidJSON    bool
	invalidUTF8    bool
	offsetOverflow bool
	outOfBounds    bool
	overlap        bool
}

func buildSyntheticSafetensors(t *testing.T, opts syntheticSafetensorsOpts) []byte {
	t.Helper()
	var header []byte
	switch {
	case opts.invalidJSON:
		header = []byte(`{not valid json`)
	case opts.invalidUTF8:
		header = []byte("{\"model.embed_tokens.\xffweight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}")
	case opts.offsetOverflow:
		header = []byte(`{"model.embed_tokens.weight":{"dtype":"F32","shape":[4],"data_offsets":[18446744073709551600,18446744073709551615]}}`)
	case opts.outOfBounds:
		header = []byte(`{"model.embed_tokens.weight":{"dtype":"F32","shape":[4],"data_offsets":[1024,1040]}}`)
	case opts.overlap:
		header = []byte(`{"model.embed_tokens.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"model.layers.0.weight":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}`)
	default:
		header = []byte(`{"__metadata__":{"format":"mlx"},"model.embed_tokens.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"model.layers.0.weight":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}`)
	}

	var buf bytes.Buffer
	var lenBuf [8]byte
	if opts.badHeaderLen {
		binary.LittleEndian.PutUint64(lenBuf[:], math.MaxUint64-10)
	} else {
		binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(header)))
	}
	buf.Write(lenBuf[:])
	buf.Write(header)
	buf.Write(make([]byte, 32))
	return buf.Bytes()
}

func writeValidMLXModelDir(t *testing.T, dir string, arch string, withTokenizer bool, extraCfg map[string]any) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := map[string]any{
		"architectures":           []string{arch},
		"model_type":              "qwen2",
		"hidden_size":             1024,
		"num_hidden_layers":       4,
		"num_attention_heads":     8,
		"num_key_value_heads":     4,
		"vocab_size":              32000,
		"max_position_embeddings": 4096,
		"quantization":            map[string]any{"bits": 4, "group_size": 64},
	}
	for k, v := range extraCfg {
		cfg[k] = v
	}
	rawCfg, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), rawCfg, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buildSyntheticSafetensors(t, syntheticSafetensorsOpts{}), 0o600); err != nil {
		t.Fatal(err)
	}
	if withTokenizer {
		tokCfg := `{"bos_token":"<s>","eos_token":"</s>","chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}`
		tokJSON := `{"model":{"vocab":{"a":0,"b":1,"c":2}}}`
		if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(tokCfg), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tokJSON), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func TestValidateSafetensorsValidAndRejections(t *testing.T) {
	dir := t.TempDir()

	goodPath := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(goodPath, buildSyntheticSafetensors(t, syntheticSafetensorsOpts{}), 0o600); err != nil {
		t.Fatal(err)
	}
	val, err := ValidateSafetensorsFile(goodPath)
	if err != nil {
		t.Fatalf("expected valid safetensors, got error: %v", err)
	}
	if val.TensorCount != 2 {
		t.Fatalf("expected 2 tensors, got %d", val.TensorCount)
	}

	// Symlink must be rejected.
	linkPath := filepath.Join(dir, "link.safetensors")
	if err := os.Symlink(goodPath, linkPath); err != nil {
		t.Fatal(err)
	}
	if _, err := ValidateSafetensorsFile(linkPath); err == nil {
		t.Fatal("expected symlink rejection")
	}

	cases := []struct {
		name string
		opts syntheticSafetensorsOpts
	}{
		{"bad-header-len", syntheticSafetensorsOpts{badHeaderLen: true}},
		{"invalid-json", syntheticSafetensorsOpts{invalidJSON: true}},
		{"invalid-utf8", syntheticSafetensorsOpts{invalidUTF8: true}},
		{"offset-overflow", syntheticSafetensorsOpts{offsetOverflow: true}},
		{"out-of-bounds", syntheticSafetensorsOpts{outOfBounds: true}},
		{"overlap", syntheticSafetensorsOpts{overlap: true}},
	}
	for _, tc := range cases {
		p := filepath.Join(dir, tc.name+".safetensors")
		if err := os.WriteFile(p, buildSyntheticSafetensors(t, tc.opts), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := ValidateSafetensorsFile(p); err == nil {
			t.Fatalf("case %s: expected safetensors validation error, got nil", tc.name)
		}
	}
}

func TestScanMLXModelRootDiscoveryArchitecturesTokenizerAndUMA(t *testing.T) {
	root := t.TempDir()

	// 1. Valid supported architecture + tokenizer.
	goodDir := filepath.Join(root, "evr-qwen-demo")
	writeValidMLXModelDir(t, goodDir, "Qwen2ForCausalLM", true, nil)

	// 2. Unknown architecture -> discovered as unsupported with fallback_available.
	unknownDir := filepath.Join(root, "exotic-arch")
	writeValidMLXModelDir(t, unknownDir, "AlienTransformerForCausalLM", true, nil)

	// 3. Multimodal/vision config -> unsupported natively.
	visionDir := filepath.Join(root, "vision-model")
	writeValidMLXModelDir(t, visionDir, "Qwen2ForCausalLM", true, map[string]any{
		"vision_config": map[string]any{"hidden_size": 768},
	})

	// 4. Missing tokenizer -> fallback_available with missing_tokenizer status.
	noTokDir := filepath.Join(root, "no-tokenizer")
	writeValidMLXModelDir(t, noTokDir, "LlamaForCausalLM", false, nil)

	// 5. Missing config.json -> skipped with warning.
	noCfgDir := filepath.Join(root, "missing-config")
	if err := os.MkdirAll(noCfgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(noCfgDir, "model.safetensors"), buildSyntheticSafetensors(t, syntheticSafetensorsOpts{}), 0o600); err != nil {
		t.Fatal(err)
	}

	// 6. Symlink directory -> skipped with warning.
	if err := os.Symlink(goodDir, filepath.Join(root, "symlink-model")); err != nil {
		t.Fatal(err)
	}

	passedProbe := &MLXProbeResult{
		CGOEnabled:      true,
		LibraryLoaded:   true,
		MetalAvailable:  true,
		MinimalOpPassed: true,
		Version:         "0.8.0",
	}
	cands, warns, err := ScanMLXModelRoot(root, passedProbe)
	if err != nil {
		t.Fatalf("ScanMLXModelRoot: %v", err)
	}
	if len(warns) < 2 {
		t.Fatalf("expected warnings for missing config.json and symlink, got %+v", warns)
	}

	byID := make(map[string]MLXCandidate)
	for _, c := range cands {
		byID[c.ID] = c
	}

	good, ok := byID["mlx/evr-qwen-demo"]
	if !ok {
		t.Fatalf("expected mlx/evr-qwen-demo in candidates, got %+v", cands)
	}
	if good.Status != MLXStatusNativeProbePassed || !good.FallbackAvailable || good.FallbackBackend != "mlx_provider.py" {
		t.Fatalf("unexpected good candidate status: %+v", good)
	}
	if !strings.HasPrefix(good.Tokenizer.TokenizerHash, "sha256:") || !good.Tokenizer.HasChatTmpl {
		t.Fatalf("expected tokenizer hash and chat template recorded: %+v", good.Tokenizer)
	}
	if good.Memory.TotalMB != good.Memory.WeightsMB+good.Memory.KVHeadroomMB+good.Memory.RuntimeOverheadMB+good.Memory.TokenizerMB+good.Memory.SafetyMarginMB {
		t.Fatalf("UMA memory sum mismatch: %+v", good.Memory)
	}

	// UMA admission check through ProviderRegistry.
	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(good.EstimatedMemoryMB + 100)
	if err := CheckMLXUMAAdmission(reg, good); err != nil {
		t.Fatalf("expected UMA admission to pass: %v", err)
	}
	reg.SetResidencyBudgetMB(good.EstimatedMemoryMB - 1)
	if err := CheckMLXUMAAdmission(reg, good); err == nil || !IsNonFallbackError(err) {
		t.Fatalf("expected UMA admission rejection with NonFallbackError, got %v", err)
	}

	unk, ok := byID["mlx/exotic-arch"]
	if !ok || unk.Status != MLXStatusUnsupported || unk.Config.ArchitectureStatus != "unsupported architecture" {
		t.Fatalf("expected unknown architecture to be unsupported, got %+v", unk)
	}

	vis, ok := byID["mlx/vision-model"]
	if !ok || vis.Status != MLXStatusUnsupported || !vis.Config.HasMultimodal {
		t.Fatalf("expected multimodal model to be unsupported, got %+v", vis)
	}

	noTok, ok := byID["mlx/no-tokenizer"]
	if !ok || noTok.Status != MLXStatusFallbackAvailable || noTok.Tokenizer.CompatStatus != "missing_tokenizer" {
		t.Fatalf("expected missing tokenizer to report fallback_available, got %+v", noTok)
	}
}

func TestMLXRuntimeProbe(t *testing.T) {
	res := ProbeMLXRuntime()
	if !res.CGOEnabled {
		// Non-CGO stub build path.
		if res.LibraryLoaded || res.Error == "" || res.ProbeError == "" {
			t.Fatalf("expected stub probe to report CGOEnabled=false and error/probe_error, got %+v", res)
		}
		t.Logf("MLX stub probe: %+v", res)
		return
	}
	if !res.LibraryLoaded {
		t.Fatalf("expected libmlxc.dylib to load in CGO build, got %+v", res)
	}
	if !res.SymbolsAvailable["mlx_set_error_handler"] || !res.SymbolsAvailable["mlx_version"] || !res.SymbolsAvailable["mlx_metal_is_available"] || !res.SymbolsAvailable["mlx_add"] {
		t.Fatalf("expected core mlx-c symbols available, got %+v", res.SymbolsAvailable)
	}
	if res.MetalAvailable {
		if !res.MinimalOpPassed {
			t.Fatalf("expected minimal mlx_add op to pass when Metal is available, got %+v", res)
		}
		t.Logf("MLX native probe (Metal available): version=%s metal=%v nax=%v op_val=%.2f", res.Version, res.MetalAvailable, res.NAXAvailable, res.MinimalOpValue)
	} else {
		// In headless/sandboxed sessions Metal may be inaccessible; the probe MUST
		// return structured results instead of aborting the process.
		if res.NAXAvailable || res.ProbeError == "" {
			t.Fatalf("expected structured Metal-unavailable probe_error and nax_available=false, got %+v", res)
		}
		t.Logf("MLX native probe (Metal unavailable, handled safely): version=%s probe_error=%q", res.Version, res.ProbeError)
	}
}

func TestMLXRuntimeProbeMissingLibrary(t *testing.T) {
	res := probeMLXRuntimeWithOptions("/nonexistent/path/to/libmlxc.dylib", "", false)
	if !res.CGOEnabled {
		if res.LibraryLoaded || res.ProbeError == "" {
			t.Fatalf("expected stub behavior, got %+v", res)
		}
		return
	}
	if res.LibraryLoaded {
		t.Fatalf("expected library_loaded=false for missing library, got %+v", res)
	}
	if res.MetalAvailable || res.NAXAvailable || res.MinimalOpPassed {
		t.Fatalf("expected all runtime flags false for missing library, got %+v", res)
	}
	if res.ProbeError == "" || !strings.Contains(res.ProbeError, "dlopen") {
		t.Fatalf("expected dlopen probe_error, got %+v", res)
	}
}

func TestMLXRuntimeProbeMissingSymbols(t *testing.T) {
	// /usr/lib/libSystem.B.dylib loads on macOS but has none of the mlx_* symbols.
	res := probeMLXRuntimeWithOptions("/usr/lib/libSystem.B.dylib", "", false)
	if !res.CGOEnabled {
		return
	}
	if !res.LibraryLoaded {
		t.Fatalf("expected libSystem.B.dylib to dlopen, got %+v", res)
	}
	if res.SymbolsAvailable["mlx_version"] || res.SymbolsAvailable["mlx_metal_is_available"] {
		t.Fatalf("expected mlx symbols false on libSystem, got %+v", res.SymbolsAvailable)
	}
	if res.MetalAvailable || res.MinimalOpPassed {
		t.Fatalf("expected metal_available=false and minimal_op_passed=false, got %+v", res)
	}
	if !strings.Contains(res.ProbeError, "missing required libmlxc symbols") {
		t.Fatalf("expected missing-symbols probe_error, got %+v", res)
	}
}

func TestMLXRuntimeProbeMetalUnavailable(t *testing.T) {
	res := probeMLXRuntimeWithOptions(defaultMLXCPathForTest(), "", true)
	if !res.CGOEnabled {
		return
	}
	if !res.LibraryLoaded {
		t.Fatalf("expected libmlxc.dylib to load, got %+v", res)
	}
	if res.MetalAvailable || res.NAXAvailable || res.MinimalOpPassed {
		t.Fatalf("expected Metal-unavailable fields all false, got %+v", res)
	}
	if res.ProbeError == "" {
		t.Fatalf("expected non-empty probe_error when Metal is unavailable, got %+v", res)
	}
}

func TestMLXRuntimeProbeErrorCallbackPath(t *testing.T) {
	res := probeMLXRuntimeWithOptions(defaultMLXCPathForTest(), "simulated MLX Metal failure", false)
	if !res.CGOEnabled {
		return
	}
	if !res.LibraryLoaded {
		t.Fatalf("expected libmlxc.dylib to load, got %+v", res)
	}
	if res.MetalAvailable || res.NAXAvailable || res.MinimalOpPassed {
		t.Fatalf("expected probe to stop cleanly on error callback, got %+v", res)
	}
	if !strings.Contains(res.ProbeError, "simulated MLX Metal failure") {
		t.Fatalf("expected injected MLX error in probe_error, got %+v", res)
	}
}

func defaultMLXCPathForTest() string {
	if p := strings.TrimSpace(os.Getenv("EVR_MLXC_LIB_PATH")); p != "" {
		return p
	}
	return "/opt/homebrew/lib/libmlxc.dylib"
}
