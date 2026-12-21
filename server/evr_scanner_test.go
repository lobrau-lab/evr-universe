package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildSyntheticEVRBin(t *testing.T, opts struct {
	magic       string
	flags       uint32
	corruptJSON bool
	badOffset   bool
	overlap     bool
}) []byte {
	t.Helper()
	magic := opts.magic
	if magic == "" {
		magic = evrBinMagic
	}
	meta := []byte(`{"hidden_size":4,"num_layers":1,"num_heads":1,"head_size":4,"vocab_size":8}`)
	if opts.corruptJSON {
		meta = []byte(`{not valid json`)
	}
	tableStart, _ := align64(uint64(evrBinHeaderSize + len(meta)))
	tensorCount := uint32(2)
	payloadStart, _ := align64(tableStart + uint64(tensorCount)*evrBinTensorSize)
	t0Offset := payloadStart
	t0Bytes := uint64(16) // 4 float32
	t1Offset, _ := align64(t0Offset + t0Bytes)
	if opts.overlap {
		t1Offset = t0Offset
	}
	t1Bytes := uint64(16)
	payloadBytes := (t1Offset + t1Bytes) - payloadStart
	totalSize := t1Offset + t1Bytes
	if opts.badOffset {
		t1Offset = totalSize + 64
	}

	buf := make([]byte, totalSize)
	copy(buf[0:4], magic)
	binary.LittleEndian.PutUint32(buf[4:8], evrBinHeaderSize)
	binary.LittleEndian.PutUint32(buf[8:12], opts.flags)
	binary.LittleEndian.PutUint32(buf[12:16], 8)  // vocab_size
	binary.LittleEndian.PutUint32(buf[16:20], 4)  // hidden_size
	binary.LittleEndian.PutUint32(buf[20:24], 16) // state_size
	binary.LittleEndian.PutUint32(buf[24:28], 1)  // num_layers
	binary.LittleEndian.PutUint32(buf[28:32], 0)  // num_merges
	binary.LittleEndian.PutUint32(buf[32:36], tensorCount)
	binary.LittleEndian.PutUint64(buf[36:44], uint64(len(meta)))
	binary.LittleEndian.PutUint64(buf[44:52], payloadBytes)
	copy(buf[evrBinHeaderSize:], meta)

	writeEntry := func(idx uint64, name string, offset, nbytes uint64) {
		base := tableStart + idx*evrBinTensorSize
		copy(buf[base:base+32], name)
		binary.LittleEndian.PutUint32(buf[base+32:base+36], evrBinDTypeF32)
		binary.LittleEndian.PutUint32(buf[base+36:base+40], 1) // rank 1
		binary.LittleEndian.PutUint32(buf[base+40:base+44], 4) // dim[0] = 4
		binary.LittleEndian.PutUint64(buf[base+56:base+64], offset)
		binary.LittleEndian.PutUint64(buf[base+64:base+72], nbytes)
	}
	writeEntry(0, "w0", t0Offset, t0Bytes)
	writeEntry(1, "w1", t1Offset, t1Bytes)
	return buf
}

func TestValidateEVRBinValidAndRejections(t *testing.T) {
	dir := t.TempDir()

	validPath := filepath.Join(dir, "tiny-model.evrbin")
	if err := os.WriteFile(validPath, buildSyntheticEVRBin(t, struct {
		magic       string
		flags       uint32
		corruptJSON bool
		badOffset   bool
		overlap     bool
	}{}), 0o600); err != nil {
		t.Fatal(err)
	}
	art, err := ValidateEVRBin(validPath)
	if err != nil {
		t.Fatalf("expected valid .evrbin, got error: %v", err)
	}
	if art.ID != "evr/tiny-model" {
		t.Fatalf("unexpected ID %q", art.ID)
	}
	if !strings.HasPrefix(art.SHA256, "sha256:") || len(art.SHA256) != len("sha256:")+64 {
		t.Fatalf("unexpected sha256 %q", art.SHA256)
	}
	if art.EstimatedMemoryMB < 64 {
		t.Fatalf("expected memory estimate >= 64 MB, got %d", art.EstimatedMemoryMB)
	}

	// Reject symlink.
	linkPath := filepath.Join(dir, "link.evrbin")
	if err := os.Symlink(validPath, linkPath); err != nil {
		t.Fatal(err)
	}
	if _, err := ValidateEVRBin(linkPath); err == nil {
		t.Fatal("expected symlink rejection")
	}

	// Reject bad magic, unknown flags, corrupt JSON, out-of-bounds offset, overlap.
	cases := []struct {
		name string
		data []byte
	}{
		{"bad-magic", buildSyntheticEVRBin(t, struct {
			magic       string
			flags       uint32
			corruptJSON bool
			badOffset   bool
			overlap     bool
		}{magic: "GGUF"})},
		{"unknown-flags", buildSyntheticEVRBin(t, struct {
			magic       string
			flags       uint32
			corruptJSON bool
			badOffset   bool
			overlap     bool
		}{flags: 1})},
		{"corrupt-json", buildSyntheticEVRBin(t, struct {
			magic       string
			flags       uint32
			corruptJSON bool
			badOffset   bool
			overlap     bool
		}{corruptJSON: true})},
		{"bad-offset", buildSyntheticEVRBin(t, struct {
			magic       string
			flags       uint32
			corruptJSON bool
			badOffset   bool
			overlap     bool
		}{badOffset: true})},
		{"overlap", buildSyntheticEVRBin(t, struct {
			magic       string
			flags       uint32
			corruptJSON bool
			badOffset   bool
			overlap     bool
		}{overlap: true})},
	}
	for _, tc := range cases {
		p := filepath.Join(dir, tc.name+".evrbin")
		if err := os.WriteFile(p, tc.data, 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := ValidateEVRBin(p); err == nil {
			t.Fatalf("case %s: expected validation error, got nil", tc.name)
		}
	}
}

func TestScanEVRModelRootSkipsInvalidAndSymlinks(t *testing.T) {
	root := t.TempDir()
	sub := filepath.Join(root, "evr-v3", "demo")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	good := filepath.Join(sub, "demo.evrbin")
	if err := os.WriteFile(good, buildSyntheticEVRBin(t, struct {
		magic       string
		flags       uint32
		corruptJSON bool
		badOffset   bool
		overlap     bool
	}{}), 0o600); err != nil {
		t.Fatal(err)
	}
	bad := filepath.Join(sub, "broken.evrbin")
	if err := os.WriteFile(bad, []byte("not-an-evr-file"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(good, filepath.Join(sub, "alias.evrbin")); err != nil {
		t.Fatal(err)
	}
	// Unrelated non-evr file should be silently ignored.
	if err := os.WriteFile(filepath.Join(sub, "README.txt"), []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}

	arts, warns, err := ScanEVRModelRoot(root)
	if err != nil {
		t.Fatalf("ScanEVRModelRoot error: %v", err)
	}
	if len(arts) != 1 || arts[0].ID != "evr/demo" {
		t.Fatalf("expected 1 valid artifact evr/demo, got %+v", arts)
	}
	if len(warns) != 2 {
		t.Fatalf("expected 2 structured warnings (broken + symlink), got %d: %+v", len(warns), warns)
	}
}

func TestValidateRealEVR200MIfPresent(t *testing.T) {
	const realPath = "/Users/tk/projects/models/evr-v3/evr-v3-200m-code/evr-v3-200m-code.evrbin"
	if _, err := os.Stat(realPath); err != nil {
		t.Skip("real evr-v3-200m-code.evrbin not present")
	}
	art, err := ValidateEVRBin(realPath)
	if err != nil {
		t.Fatalf("real evr-v3-200m-code.evrbin failed validation: %v", err)
	}
	if art.ID != "evr/evr-v3-200m-code" {
		t.Fatalf("unexpected ID %q", art.ID)
	}
	t.Logf("validated %s (%d bytes, est %d MB, %s)", art.ID, art.FileBytes, art.EstimatedMemoryMB, art.SHA256[:19])
}

func TestPhase1NativeEVRStreamUnloadReload(t *testing.T) {
	const modelRoot = "/Users/tk/projects/models"
	const targetID = "evr/evr-v3-200m-code"
	if _, err := os.Stat(filepath.Join(modelRoot, "evr-v3", "evr-v3-200m-code", "evr-v3-200m-code.evrbin")); err != nil {
		t.Skip("evr-v3-200m-code.evrbin not present")
	}

	reg := NewProviderRegistry("", nil)
	registered, _, err := RegisterNativeEVRModels(modelRoot, reg)
	if err != nil {
		t.Fatalf("RegisterNativeEVRModels: %v", err)
	}
	if len(registered) == 0 {
		t.Skip("native EVR backend not enabled in this build (run with -tags evr)")
	}
	backend, ok := reg.Get(targetID)
	if !ok {
		t.Fatalf("expected %s to be registered, got %+v", targetID, reg.Models())
	}
	streamer, ok := backend.(StreamingBackend)
	if !ok {
		t.Fatalf("expected %s to implement StreamingBackend", targetID)
	}
	lifecycle, ok := backend.(interface {
		IsLoaded() bool
		Unload() error
	})
	if !ok {
		t.Fatalf("expected %s to expose IsLoaded/Unload lifecycle", targetID)
	}

	runStream := func(label string) {
		var chunks int
		res, err := streamer.GenerateChatStream(
			context.Background(),
			[]Message{{Role: "user", Content: "Say ok."}},
			GenerateOptions{MaxTokens: 8, Temperature: 0},
			nil,
			func(ch StreamChunk) error {
				if ch.DeltaContent != "" {
					chunks++
				}
				return nil
			},
		)
		if err != nil {
			t.Fatalf("%s stream failed: %v", label, err)
		}
		if res.PromptTokens == 0 || res.CompletionTokens == 0 {
			t.Fatalf("%s expected non-zero token counts, got prompt=%d completion=%d", label, res.PromptTokens, res.CompletionTokens)
		}
		if res.TTFTMS <= 0 {
			t.Fatalf("%s expected positive TTFTMS, got %.2f", label, res.TTFTMS)
		}
		t.Logf("%s: chunks=%d prompt=%d completion=%d ttft=%.2fms itl=%.2fms",
			label, chunks, res.PromptTokens, res.CompletionTokens, res.TTFTMS, res.ITLMS)
	}

	runStream("initial-load")
	if !lifecycle.IsLoaded() {
		t.Fatal("expected model to be loaded after initial stream")
	}
	if err := lifecycle.Unload(); err != nil {
		t.Fatalf("Unload failed: %v", err)
	}
	if lifecycle.IsLoaded() {
		t.Fatal("expected model to be unloaded after Unload()")
	}
	runStream("reloaded")
	if !lifecycle.IsLoaded() {
		t.Fatal("expected model to be loaded again after reload stream")
	}
	_ = lifecycle.Unload()
}

func TestPhase1HTTPRouterStreamAndTelemetry(t *testing.T) {
	const modelRoot = "/Users/tk/projects/models"
	const targetID = "evr/evr-v3-200m-code"
	if _, err := os.Stat(filepath.Join(modelRoot, "evr-v3", "evr-v3-200m-code", "evr-v3-200m-code.evrbin")); err != nil {
		t.Skip("evr-v3-200m-code.evrbin not present")
	}
	reg := NewProviderRegistry("", nil)
	registered, _, err := RegisterNativeEVRModels(modelRoot, reg)
	if err != nil {
		t.Fatalf("RegisterNativeEVRModels: %v", err)
	}
	if len(registered) == 0 {
		t.Skip("native EVR backend not enabled in this build (run with -tags evr)")
	}
	const authToken = "evr_phase1_router_test_token_0123456789"
	telemetryFile := filepath.Join(t.TempDir(), "telemetry.jsonl")
	telemetry := NewTelemetryCollector(true, telemetryFile)
	handler := NewRouterWithTelemetry(reg, authToken, nil, nil, nil, telemetry)

	// 1. GET /v1/models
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
	found := false
	for _, m := range modelsResp.Data {
		if m.ID == targetID && m.Provider == "evr-native" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected %s (owned_by=evr-native) in /v1/models, got %+v", targetID, modelsResp.Data)
	}

	// 2. POST /v1/chat/completions (stream=true)
	payload := `{"model":"evr/evr-v3-200m-code","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"Write a Python add function."}]}`
	reqChat := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(payload))
	reqChat.Header.Set("Authorization", "Bearer "+authToken)
	reqChat.Header.Set("Content-Type", "application/json")
	recChat := httptest.NewRecorder()
	handler.ServeHTTP(recChat, reqChat)
	if recChat.Code != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status=%d body=%s", recChat.Code, recChat.Body.String())
	}
	if ct := recChat.Header().Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("expected text/event-stream Content-Type, got %q", ct)
	}
	body := recChat.Body.String()
	dataLines := 0
	for _, line := range strings.Split(body, "\n") {
		if strings.HasPrefix(line, "data: ") && line != "data: [DONE]" {
			dataLines++
		}
	}
	if dataLines < 2 {
		t.Fatalf("expected multiple SSE data chunks, got %d:\n%s", dataLines, body)
	}
	if !strings.Contains(body, "data: [DONE]") {
		t.Fatalf("missing SSE [DONE] marker:\n%s", body)
	}

	// 3. Verify telemetry recorded native TTFT/ITL and model ID.
	rawTel, err := os.ReadFile(telemetryFile)
	if err != nil {
		t.Fatalf("read telemetry file: %v", err)
	}
	telLine := strings.TrimSpace(string(rawTel))
	if !strings.Contains(telLine, targetID) || !strings.Contains(telLine, `"ttft_ms"`) {
		t.Fatalf("unexpected telemetry record: %s", telLine)
	}
	t.Logf("SSE chunks=%d telemetry=%s", dataLines, telLine)

	if backend, ok := reg.Get(targetID); ok {
		if u, ok := backend.(interface{ Unload() error }); ok {
			_ = u.Unload()
		}
	}
}
