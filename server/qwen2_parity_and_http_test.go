package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type qwen2ParityCase struct {
	ID                string `json:"id"`
	Category          string `json:"category"`
	Prompt            string `json:"prompt"`
	MaxTokens         int    `json:"max_tokens"`
	PromptTokenIDs    []int  `json:"prompt_token_ids"`
	GeneratedTokenIDs []int  `json:"generated_token_ids"`
	DecodedText       string `json:"decoded_text"`
	FinishReason      string `json:"finish_reason"`
}

type qwen2ParityFile struct {
	SchemaVersion string            `json:"schema_version"`
	ModelID       string            `json:"model_id"`
	OracleBackend string            `json:"oracle_backend"`
	Cases         []qwen2ParityCase `json:"cases"`
}

func setupLiveEvrQwenRuntimeOrSkip(t *testing.T, budgetMB int) (*NativeQwen2Runtime, *ProviderRegistry, string) {
	t.Helper()
	modelDir := strings.TrimSpace(os.Getenv("EVR_TEST_QWEN2_DIR"))
	if modelDir == "" {
		modelDir = filepath.Clean(filepath.Join("..", "..", "models", "evr-qwen"))
	}
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skip("evr-qwen model directory not present")
	}
	if _, err := os.Stat(qwen2GoldenVecRelLoc); err != nil {
		t.Skip("qwen2_tokenizer_golden_v1.json not present")
	}
	probe := ProbeMLXRuntime()
	if !probe.CGOEnabled || !probe.LibraryLoaded || !probe.MinimalOpPassed {
		t.Skipf("native mlx-c runtime unavailable in this build: %+v", probe)
	}
	// Guarantee zero Python or external subprocesses can execute.
	t.Setenv("PATH", "")

	tok, err := LoadQwen2Tokenizer(modelDir)
	if err != nil {
		t.Fatalf("LoadQwen2Tokenizer: %v", err)
	}
	compat := VerifyQwen2Tokenizer(tok, qwen2GoldenVecRelLoc)
	contract := DefaultEvrQwenTokenizerContract()

	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(budgetMB)

	rt := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen",
		ModelDir:        modelDir,
		ModelHash:       "sha256:evr-qwen-live-metal",
		ContextLength:   2048,
		EstimatedMemMB:  5200,
		DeviceMode:      Qwen2DeviceAuto,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Registry:        reg,
	})
	return rt, reg, modelDir
}

// Step 1: Multi-step greedy token-for-token parity against Python mlx_lm oracle
// across plain English, code, Unicode/emoji, and multi-step KV-cache decode.
func TestPhase3BA_MultiStepGreedyTokenParity(t *testing.T) {
	parityPath := filepath.Join("testdata", "qwen2_generation_parity_v1.json")
	raw, err := os.ReadFile(parityPath)
	if err != nil {
		t.Skipf("parity vectors not found at %s: %v", parityPath, err)
	}
	var doc qwen2ParityFile
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse parity vectors: %v", err)
	}

	rt, _, _ := setupLiveEvrQwenRuntimeOrSkip(t, 24576)
	defer rt.Unload()

	for _, tc := range doc.Cases {
		res, err := rt.GenerateNative(context.Background(), NativeGenerateRequest{
			Prompt:    tc.Prompt,
			MaxTokens: tc.MaxTokens,
			Sampling:  DefaultQwen2SamplingOptions(),
		}, nil)
		if err != nil {
			t.Fatalf("[%s] GenerateNative failed: %v", tc.ID, err)
		}
		if !intSlicesEqual(res.TokenIDs, tc.GeneratedTokenIDs) {
			t.Fatalf("[%s] token-for-token parity mismatch:\n  got:  %v\n  want: %v\n  got_text:  %q\n  want_text: %q",
				tc.ID, res.TokenIDs, tc.GeneratedTokenIDs, res.Text, tc.DecodedText)
		}
		if res.Text != tc.DecodedText {
			t.Fatalf("[%s] decoded text mismatch:\n  got:  %q\n  want: %q", tc.ID, res.Text, tc.DecodedText)
		}
		if res.FinishReason != tc.FinishReason {
			t.Fatalf("[%s] finish_reason = %q, want %q", tc.ID, res.FinishReason, tc.FinishReason)
		}
		t.Logf("[%s] EXACT PARITY (%d tokens, finish=%s, ttft=%.1fms, itl=%.1fms): %q",
			tc.ID, len(res.TokenIDs), res.FinishReason, res.Telemetry.TTFTMS, res.Telemetry.ITLMS, res.Text)
	}
}

// Step 2: Live Metal cancellation aborts mid-generation cleanly and leaves
// the runtime healthy for subsequent requests.
func TestPhase3BA_LiveMetalCancellation(t *testing.T) {
	rt, _, _ := setupLiveEvrQwenRuntimeOrSkip(t, 24576)
	defer rt.Unload()

	ctx, cancel := context.WithCancel(context.Background())
	chunksSeen := 0
	res, err := rt.GenerateNative(ctx, NativeGenerateRequest{
		Prompt:    "<|im_start|>user\nCount from 1 to 100 slowly.<|im_end|>\n<|im_start|>assistant\n",
		MaxTokens: 32,
		Sampling:  DefaultQwen2SamplingOptions(),
	}, func(ch NativeGenerateChunk) error {
		if ch.Text != "" {
			chunksSeen++
			if chunksSeen >= 3 {
				cancel()
			}
		}
		return nil
	})
	if err == nil {
		t.Fatal("expected context.Canceled error on mid-stream cancellation")
	}
	if res.FinishReason != "cancelled" || !res.Telemetry.Cancelled {
		t.Fatalf("expected finish=cancelled & telemetry.Cancelled=true, got finish=%q cancelled=%v", res.FinishReason, res.Telemetry.Cancelled)
	}
	if res.Usage.OutputTokens >= 32 {
		t.Fatalf("expected cancellation to stop before max_tokens=32, got %d tokens", res.Usage.OutputTokens)
	}
	t.Logf("live Metal cancelled cleanly after %d chunks (%d tokens)", chunksSeen, res.Usage.OutputTokens)

	// Verify subsequent generation succeeds cleanly after cancellation.
	postRes, postErr := rt.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    "<|im_start|>user\nSay ok.<|im_end|>\n<|im_start|>assistant\n",
		MaxTokens: 4,
		Sampling:  DefaultQwen2SamplingOptions(),
	}, nil)
	if postErr != nil || postRes.Usage.OutputTokens == 0 {
		t.Fatalf("post-cancellation generation failed: err=%v res=%+v", postErr, postRes)
	}
}

// Step 3: Live unload/reload and UMA residency accounting on real evr-qwen.
func TestPhase3BA_LiveMetalUnloadReloadAndUMA(t *testing.T) {
	rt, reg, _ := setupLiveEvrQwenRuntimeOrSkip(t, 24576)
	defer rt.Unload()

	prompt := "<|im_start|>user\nSay ok.<|im_end|>\n<|im_start|>assistant\n"
	res1, err := rt.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    prompt,
		MaxTokens: 5,
		Sampling:  DefaultQwen2SamplingOptions(),
	}, nil)
	if err != nil {
		t.Fatalf("initial generation failed: %v", err)
	}
	if !rt.IsLoaded() {
		t.Fatal("expected IsLoaded() == true after initial generation")
	}
	if snap := reg.ResidencyStats(); snap.UsedMB < 5200 {
		t.Fatalf("expected UMA UsedMB >= 5200 after load, got %d", snap.UsedMB)
	}

	// Unload releases Metal model and UMA slot.
	if err := rt.Unload(); err != nil {
		t.Fatalf("Unload failed: %v", err)
	}
	if rt.IsLoaded() {
		t.Fatal("expected IsLoaded() == false after Unload")
	}
	if snap := reg.ResidencyStats(); snap.UsedMB != 0 {
		t.Fatalf("expected UMA UsedMB == 0 after Unload, got %d", snap.UsedMB)
	}

	// Tightening UMA budget below model footprint must reject reload with NonFallbackError.
	reg.SetResidencyBudgetMB(1000)
	if err := rt.Reload(context.Background()); err == nil || !IsNonFallbackError(err) {
		t.Fatalf("expected UMA admission NonFallbackError on reload, got %v", err)
	}

	// Restore budget -> Reload succeeds and produces byte-identical greedy tokens.
	reg.SetResidencyBudgetMB(24576)
	if err := rt.Reload(context.Background()); err != nil {
		t.Fatalf("Reload after restoring budget failed: %v", err)
	}
	res2, err := rt.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    prompt,
		MaxTokens: 5,
		Sampling:  DefaultQwen2SamplingOptions(),
	}, nil)
	if err != nil {
		t.Fatalf("post-reload generation failed: %v", err)
	}
	if !intSlicesEqual(res1.TokenIDs, res2.TokenIDs) {
		t.Fatalf("post-reload token mismatch: %v vs %v", res1.TokenIDs, res2.TokenIDs)
	}
	t.Logf("live Metal unload/reload + UMA verified: tokens=%v", res2.TokenIDs)
}

// Step 4 & 5: Opt-in EVR_NATIVE_MLX=1 StreamingBackend + unsupported MLX
// architecture fallback + authenticated HTTP /v1/models & SSE /v1/chat/completions
// + telemetry verification with zero Python fallback.
func TestPhase3BA_OptInNativeMLXHTTPStreamAndTelemetry(t *testing.T) {
	modelDir := strings.TrimSpace(os.Getenv("EVR_TEST_QWEN2_DIR"))
	if modelDir == "" {
		modelDir = filepath.Clean(filepath.Join("..", "..", "models", "evr-qwen"))
	}
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skip("evr-qwen model directory not present")
	}
	if _, err := os.Stat(qwen2GoldenVecRelLoc); err != nil {
		t.Skip("qwen2_tokenizer_golden_v1.json not present")
	}
	probe := ProbeMLXRuntime()
	if !probe.CGOEnabled || !probe.LibraryLoaded || !probe.MinimalOpPassed {
		t.Skipf("native mlx-c runtime unavailable in this build: %+v", probe)
	}

	// Verify unsupported MLX architecture is rejected by NewNativeMLXQwen2Backend
	// and remains on mlx_provider.py fallback.
	unsupCand := MLXCandidate{
		ID:  "mlx/unsupported-arch",
		Dir: t.TempDir(),
		Config: MLXConfigInfo{
			PrimaryArch: "AlienForCausalLM",
		},
	}
	if _, err := NewNativeMLXQwen2Backend(unsupCand, qwen2GoldenVecRelLoc, DefaultEvrQwenTokenizerContract(), nil, Qwen2DeviceAuto); err == nil || !IsNonFallbackError(err) {
		t.Fatalf("expected unsupported MLX arch to fail closed with NonFallbackError, got %v", err)
	}

	// Scan real evr-qwen directory and register opt-in native MLX StreamingBackend.
	cands, _, err := ScanMLXModelRoot(modelDir, &probe)
	if err != nil || len(cands) == 0 {
		t.Fatalf("ScanMLXModelRoot(%s): cands=%d err=%v", modelDir, len(cands), err)
	}

	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(24576)

	// Register sentinel Python provider that MUST NOT run during native MLX inference.
	sentinelFile := filepath.Join(t.TempDir(), "python_mlx_started.marker")
	sentinelBackend, _ := NewCommandBackend(ProviderSpec{
		ID:       "mlx/sentinel-python",
		Kind:     "command",
		Command:  "sh",
		Args:     []string{"-c", "touch " + sentinelFile + " && exit 1"},
		MemoryMB: 4096,
	})
	_ = reg.Register("mlx/sentinel-python", "mlx/sentinel-python", sentinelBackend)

	// Guarantee zero Python subprocesses during native MLX HTTP serving.
	t.Setenv("PATH", "")

	backend, err := NewNativeMLXQwen2Backend(cands[0], qwen2GoldenVecRelLoc, DefaultEvrQwenTokenizerContract(), reg, Qwen2DeviceAuto)
	if err != nil {
		t.Fatalf("NewNativeMLXQwen2Backend: %v", err)
	}
	defer backend.Unload()

	const targetID = "mlx/evr-qwen"
	if err := reg.Register(targetID, "mlx-native", backend); err != nil {
		t.Fatalf("register native MLX backend: %v", err)
	}

	const authToken = "evr_phase3ba_mlx_http_token_0123456789"
	telemetryFile := filepath.Join(t.TempDir(), "telemetry.jsonl")
	telemetry := NewTelemetryCollector(true, telemetryFile)
	handler := NewRouterWithTelemetry(reg, authToken, nil, nil, nil, telemetry)

	// 1. Authenticated GET /v1/models lists mlx/evr-qwen with owned_by="mlx-native" and capabilities.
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
		if m.ID == targetID && m.Provider == "mlx-native" && m.Capabilities != nil && m.Capabilities.NativeBackend == "mlx-c" {
			foundNative = true
		}
	}
	if !foundNative {
		t.Fatalf("expected %s (owned_by=mlx-native, native_backend=mlx-c) in /v1/models, got %+v", targetID, modelsResp.Data)
	}

	// 2. Authenticated POST /v1/chat/completions (stream=true) -> structured SSE + [DONE].
	payload := `{"model":"mlx/evr-qwen","stream":true,"max_tokens":12,"temperature":0,"messages":[{"role":"user","content":"Reply with one word: hello"}]}`
	reqChat := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(payload))
	reqChat.Header.Set("Authorization", "Bearer "+authToken)
	reqChat.Header.Set("Content-Type", "application/json")
	recChat := httptest.NewRecorder()
	handler.ServeHTTP(recChat, reqChat)
	if recChat.Code != http.StatusOK {
		t.Fatalf("POST /v1/chat/completions status=%d body=%s", recChat.Code, recChat.Body.String())
	}
	if recChat.Header().Get("X-EVR-Fallback-To") != "" {
		t.Fatalf("unexpected fallback during native MLX inference: %q", recChat.Header().Get("X-EVR-Fallback-To"))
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

	// 3. Verify telemetry JSONL recorded model ID, TTFT, ITL, token counts, and finish_reason.
	rawTel, err := os.ReadFile(telemetryFile)
	if err != nil {
		t.Fatalf("read telemetry: %v", err)
	}
	telLine := strings.TrimSpace(string(rawTel))
	if !strings.Contains(telLine, targetID) || !strings.Contains(telLine, `"ttft_ms"`) || !strings.Contains(telLine, `"finish_reason"`) {
		t.Fatalf("unexpected telemetry record: %s", telLine)
	}
	t.Logf("Phase 3B-A HTTP SSE chunks=%d telemetry=%s", dataLines, telLine)

	// 4. Verify zero Python fallback was started.
	if _, err := os.Stat(sentinelFile); err == nil {
		t.Fatal("sentinel Python fallback process started unexpectedly during native MLX HTTP inference")
	}
}
