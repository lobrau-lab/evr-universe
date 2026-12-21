package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type syntheticGGUFOpts struct {
	magic          string
	version        uint32
	arch           string
	alignment      uint32
	badKVType      bool
	badUTF8Key     bool
	badAlignment   bool
	truncateHeader bool
	truncateData   bool
	offsetOverflow bool
	outOfBounds    bool
	overlap        bool
}

func appendGGUFString(buf *bytes.Buffer, s string) {
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(s)))
	buf.Write(lenBuf[:])
	buf.WriteString(s)
}

func appendGGUFU32(buf *bytes.Buffer, v uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	buf.Write(b[:])
}

func appendGGUFU64(buf *bytes.Buffer, v uint64) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	buf.Write(b[:])
}

func buildSyntheticGGUF(t *testing.T, opts syntheticGGUFOpts) []byte {
	t.Helper()
	magic := opts.magic
	if magic == "" {
		magic = ggufMagic
	}
	version := opts.version
	if version == 0 {
		version = 3
	}
	arch := opts.arch
	if arch == "" {
		arch = "llama"
	}
	align := opts.alignment
	if align == 0 {
		align = 32
	}

	var buf bytes.Buffer
	buf.WriteString(magic)
	appendGGUFU32(&buf, version)
	appendGGUFU64(&buf, 2) // tensor_count = 2

	kvCount := uint64(6)
	if opts.badAlignment {
		kvCount++
	}
	appendGGUFU64(&buf, kvCount)

	// KV 1: general.architecture
	if opts.badUTF8Key {
		appendGGUFString(&buf, "general.\xffarch")
	} else {
		appendGGUFString(&buf, "general.architecture")
	}
	if opts.badKVType {
		appendGGUFU32(&buf, 999) // invalid gguf metadata value type
		return buf.Bytes()
	}
	appendGGUFU32(&buf, ggufTypeString)
	appendGGUFString(&buf, arch)

	// KV 2: general.name
	appendGGUFString(&buf, "general.name")
	appendGGUFU32(&buf, ggufTypeString)
	appendGGUFString(&buf, "tiny-test-gguf")

	// KV 3: <arch>.context_length
	appendGGUFString(&buf, arch+".context_length")
	appendGGUFU32(&buf, ggufTypeUint32)
	appendGGUFU32(&buf, 4096)

	// KV 4: <arch>.block_count
	appendGGUFString(&buf, arch+".block_count")
	appendGGUFU32(&buf, ggufTypeUint32)
	appendGGUFU32(&buf, 2)

	// KV 5: <arch>.embedding_length
	appendGGUFString(&buf, arch+".embedding_length")
	appendGGUFU32(&buf, ggufTypeUint32)
	appendGGUFU32(&buf, 256)

	// KV 6: <arch>.attention.head_count
	appendGGUFString(&buf, arch+".attention.head_count")
	appendGGUFU32(&buf, ggufTypeUint32)
	appendGGUFU32(&buf, 4)

	if opts.badAlignment {
		appendGGUFString(&buf, "general.alignment")
		appendGGUFU32(&buf, ggufTypeUint32)
		appendGGUFU32(&buf, 17) // not a power of 2
	}

	if opts.truncateHeader {
		return buf.Bytes()[:16]
	}

	// Tensor 0: 4 float32s = 16 bytes at offset 0
	t0Offset := uint64(0)
	t1Offset := uint64(align)
	if opts.overlap {
		t1Offset = 8 // overlaps tensor 0 [0..16)
	}
	if opts.offsetOverflow {
		t1Offset = math.MaxUint64 - 4
	}
	if opts.outOfBounds {
		t1Offset = 1024 * 1024
	}

	writeTensor := func(name string, offset uint64) {
		appendGGUFString(&buf, name)
		appendGGUFU32(&buf, 1) // n_dims = 1
		appendGGUFU64(&buf, 4) // dim[0] = 4
		appendGGUFU32(&buf, 0) // GGML_TYPE_F32 (4 bytes/elem -> 16 bytes)
		appendGGUFU64(&buf, offset)
	}
	writeTensor("blk.0.attn_q.weight", t0Offset)
	writeTensor("blk.0.attn_k.weight", t1Offset)

	// Pad to alignment boundary for tensor data section.
	dataStart, _ := alignUpU64(uint64(buf.Len()), uint64(align))
	for uint64(buf.Len()) < dataStart {
		buf.WriteByte(0)
	}

	// Payload: enough bytes for t0 [0..16) and t1 [align..align+16).
	payloadLen := int(align) + 16
	if opts.truncateData {
		payloadLen = 10 // smaller than t0 (16 bytes)
	}
	buf.Write(make([]byte, payloadLen))
	return buf.Bytes()
}

func TestValidateGGUFValidAndRejections(t *testing.T) {
	dir := t.TempDir()

	validBytes := buildSyntheticGGUF(t, syntheticGGUFOpts{})
	validPath := filepath.Join(dir, "tiny-model.gguf")
	if err := os.WriteFile(validPath, validBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	art, err := ValidateGGUF(validPath)
	if err != nil {
		t.Fatalf("expected valid GGUF, got error: %v", err)
	}
	if art.ID != "gguf/tiny-model" {
		t.Fatalf("unexpected ID %q", art.ID)
	}
	if art.Header.Version != 3 || art.Header.Architecture != "llama" || art.Header.BlockCount != 2 || art.Header.ContextLength != 4096 {
		t.Fatalf("unexpected parsed header: %+v", art.Header)
	}
	if !strings.HasPrefix(art.SHA256, "sha256:") || len(art.SHA256) != len("sha256:")+64 {
		t.Fatalf("unexpected sha256 %q", art.SHA256)
	}
	if art.Memory.TotalMB != art.Memory.WeightsMB+art.Memory.KVHeadroomMB+art.Memory.RuntimeOverheadMB+art.Memory.SafetyMarginMB {
		t.Fatalf("memory estimate sum mismatch: %+v", art.Memory)
	}
	if art.EstimatedMemoryMB != art.Memory.TotalMB || art.EstimatedMemoryMB < 320 {
		t.Fatalf("unexpected memory estimate: %+v", art.Memory)
	}

	// SHA-256 stability across repeated validations.
	art2, err := ValidateGGUF(validPath)
	if err != nil {
		t.Fatalf("second ValidateGGUF failed: %v", err)
	}
	if art.SHA256 != art2.SHA256 {
		t.Fatalf("SHA-256 not stable: %s vs %s", art.SHA256, art2.SHA256)
	}
	// Mutating one byte in payload changes SHA-256.
	mutated := append([]byte(nil), validBytes...)
	mutated[len(mutated)-1] ^= 0xff
	mutPath := filepath.Join(dir, "tiny-model-mut.gguf")
	if err := os.WriteFile(mutPath, mutated, 0o600); err != nil {
		t.Fatal(err)
	}
	artMut, err := ValidateGGUF(mutPath)
	if err != nil {
		t.Fatalf("mutated GGUF validation failed: %v", err)
	}
	if artMut.SHA256 == art.SHA256 {
		t.Fatal("expected SHA-256 to change when payload byte changed")
	}

	// Reject symlink.
	linkPath := filepath.Join(dir, "link.gguf")
	if err := os.Symlink(validPath, linkPath); err != nil {
		t.Fatal(err)
	}
	if _, err := ValidateGGUF(linkPath); err == nil {
		t.Fatal("expected symlink rejection")
	}

	// Reject malformed / adversarial GGUF inputs.
	cases := []struct {
		name string
		data []byte
	}{
		{"bad-magic", buildSyntheticGGUF(t, syntheticGGUFOpts{magic: "EVR\x01"})},
		{"unsupported-version", buildSyntheticGGUF(t, syntheticGGUFOpts{version: 99})},
		{"truncated-header", buildSyntheticGGUF(t, syntheticGGUFOpts{truncateHeader: true})},
		{"truncated-data", buildSyntheticGGUF(t, syntheticGGUFOpts{truncateData: true})},
		{"invalid-kv-type", buildSyntheticGGUF(t, syntheticGGUFOpts{badKVType: true})},
		{"invalid-utf8-key", buildSyntheticGGUF(t, syntheticGGUFOpts{badUTF8Key: true})},
		{"invalid-alignment", buildSyntheticGGUF(t, syntheticGGUFOpts{badAlignment: true})},
		{"tensor-offset-overflow", buildSyntheticGGUF(t, syntheticGGUFOpts{offsetOverflow: true})},
		{"tensor-out-of-bounds", buildSyntheticGGUF(t, syntheticGGUFOpts{outOfBounds: true})},
		{"tensor-overlap", buildSyntheticGGUF(t, syntheticGGUFOpts{overlap: true})},
	}
	for _, tc := range cases {
		p := filepath.Join(dir, tc.name+".gguf")
		if err := os.WriteFile(p, tc.data, 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := ValidateGGUF(p); err == nil {
			t.Fatalf("case %s: expected validation error, got nil", tc.name)
		}
	}
}

func TestScanGGUFModelRootDiscoveryAndFiltering(t *testing.T) {
	root := t.TempDir()
	sub := filepath.Join(root, "gemma3")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	goodPath := filepath.Join(sub, "demo-q4.gguf")
	if err := os.WriteFile(goodPath, buildSyntheticGGUF(t, syntheticGGUFOpts{arch: "gemma3"}), 0o600); err != nil {
		t.Fatal(err)
	}
	// Vision projector (arch=clip) should be skipped with a warning, not registered as a chat model.
	projPath := filepath.Join(sub, "mmproj-f16.gguf")
	if err := os.WriteFile(projPath, buildSyntheticGGUF(t, syntheticGGUFOpts{arch: "clip"}), 0o600); err != nil {
		t.Fatal(err)
	}
	// Broken .gguf should be skipped with a warning.
	brokenPath := filepath.Join(sub, "broken.gguf")
	if err := os.WriteFile(brokenPath, []byte("not-gguf"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Symlink should be skipped with a warning.
	if err := os.Symlink(goodPath, filepath.Join(sub, "alias.gguf")); err != nil {
		t.Fatal(err)
	}
	// Unrelated file should be ignored silently.
	if err := os.WriteFile(filepath.Join(sub, "notes.txt"), []byte("hi"), 0o600); err != nil {
		t.Fatal(err)
	}

	arts, warns, err := ScanGGUFModelRoot(root)
	if err != nil {
		t.Fatalf("ScanGGUFModelRoot: %v", err)
	}
	if len(arts) != 1 || arts[0].ID != "gguf/demo-q4" {
		t.Fatalf("expected 1 valid GGUF artifact gguf/demo-q4, got %+v", arts)
	}
	if len(warns) != 3 {
		t.Fatalf("expected 3 warnings (mmproj, broken, symlink), got %d: %+v", len(warns), warns)
	}
}

func TestUMAAdmissionEvictionAndRejectionNoSilentFallback(t *testing.T) {
	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(1000)

	evicted := false
	if err := reg.AdmitResident("idle-model", 600, func() bool {
		evicted = true
		return true
	}); err != nil {
		t.Fatalf("admit idle-model: %v", err)
	}

	// Admitting a 700 MB model should evict idle-model (600 MB) and succeed.
	if err := reg.AdmitResident("busy-model", 700, func() bool { return false }); err != nil {
		t.Fatalf("admit busy-model after eviction: %v", err)
	}
	if !evicted {
		t.Fatal("expected idle-model to be evicted to satisfy UMA budget")
	}

	// Admitting a 500 MB model while 700 MB busy-model cannot be evicted must fail with NonFallbackError.
	err := reg.AdmitResident("second-model", 500, func() bool { return true })
	if err == nil {
		t.Fatal("expected UMA admission rejection when busy worker leaves insufficient headroom")
	}
	if !IsNonFallbackError(err) {
		t.Fatalf("expected NonFallbackError, got %T: %v", err, err)
	}

	// Single model larger than total budget must also fail with NonFallbackError.
	errOversize := reg.AdmitResident("oversize-model", 1500, func() bool { return true })
	if errOversize == nil || !IsNonFallbackError(errOversize) {
		t.Fatalf("expected NonFallbackError for oversize model, got %v", errOversize)
	}

	// Verify router does NOT silently fall back to another model on NonFallbackError.
	denied := &failingToolBackend{err: errOversize}
	smallBackup := &failingToolBackend{reply: "should-not-be-selected"}
	_ = reg.Register("native-denied", "gguf-native", denied)
	_ = reg.Register("small-backup", "backup", smallBackup)
	handler := NewRouterWithRegistry(reg, "test-token", nil, nil)
	rec := doChat(t, handler, map[string]any{
		"model":    "native-denied",
		"messages": []Message{{Role: "user", Content: "Hello"}},
	}, nil)
	if rec.Code == http.StatusOK {
		t.Fatalf("expected explicit error without silent fallback, got 200: %s", rec.Body.String())
	}
	if rec.Header().Get("X-EVR-Fallback-To") != "" {
		t.Fatalf("unexpected silent fallback to %q", rec.Header().Get("X-EVR-Fallback-To"))
	}
}

func TestPythonGGUFFallbackCoexistsWithNativeGGUF(t *testing.T) {
	// Verify gguf_provider.py remains intact on disk and loadable via ProviderSpec.
	adapterPath := filepath.Join("adapters", "gguf_provider.py")
	if _, err := os.Stat(adapterPath); err != nil {
		t.Fatalf("expected Python fallback adapter %s to remain intact: %v", adapterPath, err)
	}

	reg := NewProviderRegistry("", nil)
	pySpec := ProviderSpec{
		ID:       "llamacpp/demo-python-fallback",
		Kind:     "command",
		Command:  "python3",
		Args:     []string{adapterPath, "--model", "demo.gguf"},
		MemoryMB: 4096,
	}
	pyBackend, err := NewProviderBackend(pySpec)
	if err != nil {
		t.Fatalf("NewProviderBackend for Python fallback: %v", err)
	}
	if err := reg.Register(pySpec.ID, pySpec.ID, pyBackend); err != nil {
		t.Fatalf("register Python fallback: %v", err)
	}

	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "demo.gguf")
	if err := os.WriteFile(ggufPath, buildSyntheticGGUF(t, syntheticGGUFOpts{}), 0o600); err != nil {
		t.Fatal(err)
	}
	arts, _, err := ScanGGUFModelRoot(dir)
	if err != nil || len(arts) != 1 {
		t.Fatalf("ScanGGUFModelRoot: arts=%d err=%v", len(arts), err)
	}
	nativeBackend, nativeErr := NewGGUFBackend(ggufPath, arts[0])
	if nativeErr != nil {
		// Non-CGO build: verify stub error and that Python fallback is still registered.
		if _, ok := reg.Get(pySpec.ID); !ok {
			t.Fatal("Python fallback missing from registry")
		}
		return
	}
	if err := reg.Register(arts[0].ID, "gguf-native", nativeBackend); err != nil {
		t.Fatalf("register native GGUF alongside Python fallback: %v", err)
	}
	if _, ok := reg.Get(pySpec.ID); !ok {
		t.Fatal("Python fallback should remain registered alongside native GGUF")
	}
	if _, ok := reg.Get(arts[0].ID); !ok {
		t.Fatal("native GGUF model should be registered")
	}
}

func findRealGGUFModelForTest(t *testing.T) (string, string) {
	t.Helper()
	if explicit := strings.TrimSpace(os.Getenv("EVR_TEST_GGUF_PATH")); explicit != "" {
		if _, err := os.Stat(explicit); err == nil {
			return filepath.Dir(explicit), explicit
		}
	}
	candidates := []string{
		strings.TrimSpace(os.Getenv("EVR_MODEL_ROOT")),
		filepath.Clean(filepath.Join("..", "..", "models")),
	}
	for _, root := range candidates {
		if root == "" {
			continue
		}
		if info, err := os.Stat(root); err != nil || !info.IsDir() {
			continue
		}
		// Pick the smallest valid chat GGUF file present for fast test execution.
		var bestPath string
		var bestSize int64 = math.MaxInt64
		_ = filepath.WalkDir(root, func(p string, d os.DirEntry, walkErr error) error {
			if walkErr != nil || d.IsDir() || d.Type()&os.ModeSymlink != 0 {
				return nil
			}
			if !strings.EqualFold(filepath.Ext(p), ".gguf") {
				return nil
			}
			if strings.HasPrefix(strings.ToLower(filepath.Base(p)), "mmproj") {
				return nil
			}
			if st, err := d.Info(); err == nil && st.Size() > 0 && st.Size() < bestSize {
				bestSize = st.Size()
				bestPath = p
			}
			return nil
		})
		if bestPath != "" {
			return filepath.Dir(bestPath), bestPath
		}
	}
	return "", ""
}

func TestPhase2NativeGGUFAcceptance(t *testing.T) {
	scanRoot, realPath := findRealGGUFModelForTest(t)
	if realPath == "" {
		t.Skip("no local GGUF model found (set EVR_TEST_GGUF_PATH or EVR_MODEL_ROOT to run live native GGUF acceptance)")
	}
	t.Setenv("EVR_GGUF_CTX_SIZE", "512")

	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(24576)

	// Register a sentinel Python command provider that MUST NOT be started during native GGUF inference.
	sentinelFile := filepath.Join(t.TempDir(), "python_started.marker")
	sentinelBackend, err := NewCommandBackend(ProviderSpec{
		ID:       "llamacpp/sentinel-python",
		Kind:     "command",
		Command:  "sh",
		Args:     []string{"-c", "touch " + sentinelFile + " && exit 1"},
		MemoryMB: 4096,
	})
	if err != nil {
		t.Fatalf("sentinel backend: %v", err)
	}
	if err := reg.Register("llamacpp/sentinel-python", "llamacpp/sentinel-python", sentinelBackend); err != nil {
		t.Fatalf("register sentinel: %v", err)
	}

	registered, warns, err := RegisterNativeGGUFModels(scanRoot, reg)
	if err != nil {
		t.Fatalf("RegisterNativeGGUFModels: %v", err)
	}
	if len(registered) == 0 {
		t.Skipf("native GGUF backend not enabled in this build (warnings=%+v)", warns)
	}
	target := registered[0]
	t.Logf("discovered native GGUF %s (arch=%s, est=%d MB, %s)", target.ID, target.Header.Architecture, target.EstimatedMemoryMB, target.SHA256[:19])

	backend, ok := reg.Get(target.ID)
	if !ok {
		t.Fatalf("expected %s in registry", target.ID)
	}
	streamer, ok := backend.(StreamingBackend)
	if !ok {
		t.Fatalf("expected %s to implement StreamingBackend", target.ID)
	}
	lifecycle, ok := backend.(interface {
		IsLoaded() bool
		Load(context.Context) error
		Unload() error
		Reload(context.Context) error
	})
	if !ok {
		t.Fatalf("expected %s to expose Load/IsLoaded/Unload/Reload lifecycle", target.ID)
	}
	defer lifecycle.Unload()

	// 1. Verify lazy initial state, explicit Load, and UMA residency tracking.
	if lifecycle.IsLoaded() {
		t.Fatal("expected lazy-loaded native GGUF model to start unloaded")
	}
	if err := lifecycle.Load(context.Background()); err != nil {
		t.Fatalf("native GGUF Load failed: %v", err)
	}
	if !lifecycle.IsLoaded() {
		t.Fatal("expected IsLoaded() == true after Load()")
	}
	snap := reg.ResidencyStats()
	if snap.UsedMB < target.EstimatedMemoryMB {
		t.Fatalf("expected residency UsedMB >= %d, got %d", target.EstimatedMemoryMB, snap.UsedMB)
	}

	// 2. Full authenticated HTTP router -> structured SSE -> telemetry path.
	const authToken = "evr_phase2_gguf_acceptance_token_0123456789"
	telemetryFile := filepath.Join(t.TempDir(), "telemetry.jsonl")
	telemetry := NewTelemetryCollector(true, telemetryFile)
	handler := NewRouterWithTelemetry(reg, authToken, nil, nil, nil, telemetry)

	reqModels := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	reqModels.Header.Set("Authorization", "Bearer "+authToken)
	recModels := httptest.NewRecorder()
	handler.ServeHTTP(recModels, reqModels)
	if recModels.Code != http.StatusOK {
		t.Fatalf("GET /v1/models status=%d body=%s", recModels.Code, recModels.Body.String())
	}
	var modelsResp struct {
		Data []ModelInfo `json:"data"`
	}
	if err := json.Unmarshal(recModels.Body.Bytes(), &modelsResp); err != nil {
		t.Fatalf("decode /v1/models: %v", err)
	}
	foundNative := false
	for _, m := range modelsResp.Data {
		if m.ID == target.ID && m.Provider == "gguf-native" {
			foundNative = true
		}
	}
	if !foundNative {
		t.Fatalf("expected %s (owned_by=gguf-native) in /v1/models, got %+v", target.ID, modelsResp.Data)
	}

	chatPayload := `{"model":"` + target.ID + `","stream":true,"max_tokens":12,"temperature":0,"messages":[{"role":"user","content":"Reply with one word: hello"}]}`
	reqChat := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(chatPayload))
	reqChat.Header.Set("Authorization", "Bearer "+authToken)
	reqChat.Header.Set("Content-Type", "application/json")
	recChat := httptest.NewRecorder()
	handler.ServeHTTP(recChat, reqChat)
	if recChat.Code != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status=%d body=%s", recChat.Code, recChat.Body.String())
	}
	if recChat.Header().Get("X-EVR-Fallback-To") != "" {
		t.Fatalf("unexpected fallback during native GGUF inference: %q", recChat.Header().Get("X-EVR-Fallback-To"))
	}
	if ct := recChat.Header().Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("expected text/event-stream, got %q", ct)
	}
	body := recChat.Body.String()
	dataLines := 0
	for _, line := range strings.Split(body, "\n") {
		if strings.HasPrefix(line, "data: ") && line != "data: [DONE]" {
			dataLines++
		}
	}
	if dataLines < 2 || !strings.Contains(body, "data: [DONE]") {
		t.Fatalf("expected streamed SSE chunks + [DONE], got dataLines=%d:\n%s", dataLines, body)
	}

	// Verify telemetry JSONL recorded native TTFT, ITL, token counts, and model ID.
	rawTel, err := os.ReadFile(telemetryFile)
	if err != nil {
		t.Fatalf("read telemetry: %v", err)
	}
	telLine := strings.TrimSpace(string(rawTel))
	if !strings.Contains(telLine, target.ID) || !strings.Contains(telLine, `"ttft_ms"`) || !strings.Contains(telLine, `"finish_reason"`) {
		t.Fatalf("unexpected telemetry record: %s", telLine)
	}
	t.Logf("Phase 2 HTTP SSE chunks=%d telemetry=%s", dataLines, telLine)

	// 3. Cancellation check: pre-canceled context must abort cleanly before decoding.
	cancelCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := streamer.GenerateChatStream(cancelCtx, []Message{{Role: "user", Content: "Count to 100"}}, GenerateOptions{MaxTokens: 32}, nil, nil); err == nil {
		t.Fatal("expected canceled context to return error")
	}

	// 4. Unload -> verify unloaded -> Reload -> verify streaming still works.
	if err := lifecycle.Unload(); err != nil {
		t.Fatalf("Unload failed: %v", err)
	}
	if lifecycle.IsLoaded() {
		t.Fatal("expected IsLoaded() == false after Unload()")
	}
	if err := lifecycle.Reload(context.Background()); err != nil {
		t.Fatalf("Reload failed: %v", err)
	}
	if !lifecycle.IsLoaded() {
		t.Fatal("expected IsLoaded() == true after Reload()")
	}
	var gotDone bool
	var streamedPieces int
	reloadRes, err := streamer.GenerateChatStream(
		context.Background(),
		[]Message{{Role: "user", Content: "Say ok."}},
		GenerateOptions{MaxTokens: 6, Temperature: 0},
		nil,
		func(ch StreamChunk) error {
			if ch.DeltaContent != "" {
				streamedPieces++
			}
			if ch.Done {
				gotDone = true
			}
			return nil
		},
	)
	if err != nil {
		t.Fatalf("post-reload GenerateChatStream failed: %v", err)
	}
	if reloadRes.PromptTokens == 0 || reloadRes.CompletionTokens == 0 || reloadRes.TTFTMS <= 0 || !gotDone {
		t.Fatalf("unexpected post-reload result: pieces=%d done=%v res=%+v", streamedPieces, gotDone, reloadRes)
	}
	t.Logf("post-reload stream: pieces=%d prompt=%d completion=%d ttft=%.2fms itl=%.2fms",
		streamedPieces, reloadRes.PromptTokens, reloadRes.CompletionTokens, reloadRes.TTFTMS, reloadRes.ITLMS)

	// 5. Verify zero Python fallback process was started.
	if _, err := os.Stat(sentinelFile); err == nil {
		t.Fatal("sentinel Python fallback process was started unexpectedly during native GGUF inference")
	}
}

func TestGGUFChatTemplateFailClosedAndDevFallback(t *testing.T) {
	msgs := []Message{{Role: "user", Content: "Hello"}}

	// 1. Supported template succeeds cleanly without warnings.
	var warned bool
	prompt, state, err := FormatGGUFChatPrompt("gguf/demo", msgs, func([]Message) (string, string, error) {
		return "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\n", "supported", nil
	}, func(ChatMLFallbackWarning) {
		warned = true
	})
	if err != nil || state != "supported" || !strings.Contains(prompt, "Hello") || warned {
		t.Fatalf("expected supported template to succeed cleanly: prompt=%q state=%q warned=%v err=%v", prompt, state, warned, err)
	}

	// 2. Missing template fails closed by default with NonFallbackError.
	t.Setenv("EVR_ALLOW_CHATML_FALLBACK", "")
	_, state, err = FormatGGUFChatPrompt("gguf/no-tmpl", msgs, func([]Message) (string, string, error) {
		return "", "missing", os.ErrNotExist
	}, nil)
	if err == nil || !IsNonFallbackError(err) || state != "missing" {
		t.Fatalf("expected missing template to fail closed with NonFallbackError, got state=%q err=%v", state, err)
	}

	// 3. Unsupported template fails closed by default with NonFallbackError.
	_, state, err = FormatGGUFChatPrompt("gguf/bad-tmpl", msgs, func([]Message) (string, string, error) {
		return "", "unsupported", os.ErrInvalid
	}, nil)
	if err == nil || !IsNonFallbackError(err) || state != "unsupported" {
		t.Fatalf("expected unsupported template to fail closed with NonFallbackError, got state=%q err=%v", state, err)
	}

	// 4. EVR_ALLOW_CHATML_FALLBACK=1 enables development-only fallback and emits structured warning.
	t.Setenv("EVR_ALLOW_CHATML_FALLBACK", "1")
	var captured ChatMLFallbackWarning
	prompt, state, err = FormatGGUFChatPrompt("gguf/bad-tmpl", msgs, func([]Message) (string, string, error) {
		return "", "unsupported", os.ErrInvalid
	}, func(w ChatMLFallbackWarning) {
		captured = w
	})
	if err != nil {
		t.Fatalf("expected EVR_ALLOW_CHATML_FALLBACK=1 to succeed, got err=%v", err)
	}
	if !strings.Contains(prompt, "<|im_start|>user\nHello<|im_end|>") {
		t.Fatalf("expected ChatML formatted prompt, got %q", prompt)
	}
	if captured.ModelID != "gguf/bad-tmpl" || captured.TemplateState != "unsupported" || !captured.DevelopmentOnly {
		t.Fatalf("expected structured dev-only fallback warning, got %+v", captured)
	}
}

func TestGGUFCapabilitiesAndCompatibilityClassification(t *testing.T) {
	caps := NativeGGUFCapabilities()
	if !caps.TextStreaming || caps.ToolCallStreaming || caps.ToolCallMode != "buffered_until_finish" ||
		!caps.SingleFileNative || caps.SplitGGUFNative || caps.MultimodalNative || caps.MMProjNative ||
		!caps.CancellationBeforeDecode || !caps.CancellationDuringDecode || !caps.UnloadReload ||
		caps.NativeBackend != "libllama" || caps.FallbackBackend != "gguf_provider.py" {
		t.Fatalf("unexpected NativeGGUFCapabilities: %+v", caps)
	}

	// Single-file text GGUF with chat template -> compatible.
	cOK := EvaluateGGUFCompatibility(GGUFHeader{Architecture: "gemma3", HasChatTemplate: true}, "gemma-3-12b.gguf")
	if !cOK.Compatible || cOK.Unsupported || !cOK.FallbackAvailable {
		t.Fatalf("expected compatible single-file text GGUF, got %+v", cOK)
	}

	// Split GGUF (by filename or split.count) -> unsupported natively, fallback available.
	cSplitName := EvaluateGGUFCompatibility(GGUFHeader{Architecture: "llama", HasChatTemplate: true}, "model-00001-of-00002.gguf")
	if cSplitName.Compatible || !cSplitName.Unsupported || !cSplitName.FallbackAvailable || !strings.Contains(cSplitName.Reason, "split GGUF") {
		t.Fatalf("expected split GGUF filename to be unsupported natively, got %+v", cSplitName)
	}
	cSplitMeta := EvaluateGGUFCompatibility(GGUFHeader{Architecture: "llama", SplitCount: 2, HasChatTemplate: true}, "model.gguf")
	if cSplitMeta.Compatible || !cSplitMeta.Unsupported || !cSplitMeta.FallbackAvailable {
		t.Fatalf("expected split.count>1 GGUF to be unsupported natively, got %+v", cSplitMeta)
	}

	// mmproj/vision file -> unsupported natively, fallback available.
	cMMProj := EvaluateGGUFCompatibility(GGUFHeader{Architecture: "clip"}, "mmproj-model-f16.gguf")
	if cMMProj.Compatible || !cMMProj.Unsupported || !cMMProj.FallbackAvailable || !strings.Contains(cMMProj.Reason, "mmproj") {
		t.Fatalf("expected mmproj to be unsupported natively, got %+v", cMMProj)
	}

	// Missing chat template -> never presented as compatible, even with EVR_ALLOW_CHATML_FALLBACK=1.
	t.Setenv("EVR_ALLOW_CHATML_FALLBACK", "1")
	cMissing := EvaluateGGUFCompatibility(GGUFHeader{Architecture: "llama", HasChatTemplate: false}, "base.gguf")
	if cMissing.Compatible || !cMissing.Unsupported || !cMissing.DevFallbackOnly || cMissing.TemplateState != "missing" {
		t.Fatalf("expected missing-template model never to report Compatible=true, got %+v", cMissing)
	}

	// Verify ScanGGUFModelRoot skips split GGUF with structured warning.
	root := t.TempDir()
	splitPath := filepath.Join(root, "big-00001-of-00002.gguf")
	if err := os.WriteFile(splitPath, buildSyntheticGGUF(t, syntheticGGUFOpts{arch: "llama"}), 0o600); err != nil {
		t.Fatal(err)
	}
	arts, warns, err := ScanGGUFModelRoot(root)
	if err != nil {
		t.Fatalf("ScanGGUFModelRoot: %v", err)
	}
	if len(arts) != 0 || len(warns) != 1 || !strings.Contains(warns[0].Reason, "split GGUF") {
		t.Fatalf("expected split GGUF to be skipped with structured warning, got arts=%d warns=%+v", len(arts), warns)
	}
}
