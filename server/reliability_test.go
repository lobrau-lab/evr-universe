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
	"sync/atomic"
	"testing"
	"time"
)

type fakeStreamingBackend struct {
	chunks []string
}

func (f *fakeStreamingBackend) Generate(_ context.Context, _ []Message) (string, error) {
	return strings.Join(f.chunks, ""), nil
}

func (f *fakeStreamingBackend) GenerateChat(_ context.Context, _ []Message, _ GenerateOptions, _ json.RawMessage) (ChatResult, error) {
	return ChatResult{
		Content:          strings.Join(f.chunks, ""),
		PromptTokens:     12,
		CompletionTokens: len(f.chunks),
	}, nil
}

func (f *fakeStreamingBackend) GenerateChatStream(_ context.Context, _ []Message, _ GenerateOptions, _ json.RawMessage, onChunk func(StreamChunk) error) (ChatResult, error) {
	for _, ch := range f.chunks {
		if onChunk != nil {
			if err := onChunk(StreamChunk{DeltaContent: ch}); err != nil {
				return ChatResult{}, err
			}
		}
	}
	return ChatResult{
		Content:          strings.Join(f.chunks, ""),
		PromptTokens:     12,
		CompletionTokens: len(f.chunks),
		TTFTMS:           4.5,
		ITLMS:            1.2,
	}, nil
}

func (f *fakeStreamingBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	out := make([][]float32, len(inputs))
	for i := range inputs {
		out[i] = []float32{0.1, 0.2}
	}
	return out, nil
}

func (f *fakeStreamingBackend) Snapshot() ([]byte, error) { return nil, nil }
func (f *fakeStreamingBackend) Restore([]byte) error      { return nil }

func TestIdleReaperEvictsIdleAndProtectsPinnedAndBusy(t *testing.T) {
	reg := NewProviderRegistry("", nil)

	var idleStopped, pinnedStopped, busyStopped atomic.Int32
	reg.reserveResident("idle-model", 4096, func() bool {
		idleStopped.Add(1)
		return true
	})
	reg.reserveResident("pinned-model", 4096, func() bool {
		pinnedStopped.Add(1)
		return true
	})
	reg.reserveResident("busy-model", 4096, func() bool {
		busyStopped.Add(1)
		return false // busy in-flight
	})

	// Age all three beyond the 30s timeout.
	past := time.Now().Add(-60 * time.Second)
	reg.residencyMu.Lock()
	for _, w := range reg.residents {
		w.lastUsed = past
	}
	reg.residencyMu.Unlock()

	pinned := map[string]bool{"pinned-model": true}

	// Verify ResidentExpiresAt before reaping.
	exp, ok := reg.ResidentExpiresAt("idle-model", 30*time.Second, true, pinned)
	if !ok || exp.IsZero() {
		t.Fatalf("expected non-zero expires_at for idle-model, got ok=%v exp=%v", ok, exp)
	}
	pinExp, ok := reg.ResidentExpiresAt("pinned-model", 30*time.Second, true, pinned)
	if !ok || !pinExp.IsZero() {
		t.Fatalf("expected zero expires_at for pinned-model, got ok=%v exp=%v", ok, pinExp)
	}

	reaped := reg.ReapIdleResidents(30*time.Second, pinned)
	if len(reaped) != 1 || reaped[0] != "idle-model" {
		t.Fatalf("expected only idle-model reaped, got %v", reaped)
	}
	if idleStopped.Load() != 1 {
		t.Fatalf("expected idleStopped=1, got %d", idleStopped.Load())
	}
	if pinnedStopped.Load() != 0 {
		t.Fatalf("expected pinnedStopped=0, got %d", pinnedStopped.Load())
	}
	if busyStopped.Load() != 1 {
		t.Fatalf("expected busy worker stop hook to be probed once, got %d", busyStopped.Load())
	}

	snap := reg.ResidencyStats()
	if len(snap.ActiveWorkers) != 2 {
		t.Fatalf("expected 2 remaining residents (pinned + busy), got %v", snap.ActiveWorkers)
	}
	if snap.Evictions != 1 {
		t.Fatalf("expected evictions=1, got %d", snap.Evictions)
	}
}

func TestRegistryShutdownAllStopsResidents(t *testing.T) {
	reg := NewProviderRegistry("", nil)
	var stops atomic.Int32
	reg.reserveResident("worker-a", 2048, func() bool {
		stops.Add(1)
		return true
	})
	reg.reserveResident("worker-b", 2048, func() bool {
		stops.Add(1)
		return true
	})

	stopped := reg.ShutdownAll()
	if stopped != 2 || stops.Load() != 2 {
		t.Fatalf("expected 2 stopped workers, got stopped=%d calls=%d", stopped, stops.Load())
	}
	if snap := reg.ResidencyStats(); len(snap.ActiveWorkers) != 0 {
		t.Fatalf("expected 0 active workers after ShutdownAll, got %v", snap.ActiveWorkers)
	}
}

func TestOllamaChatStreamsIncrementallyAndRecordsTelemetry(t *testing.T) {
	reg := NewProviderRegistry("test-stream", &fakeStreamingBackend{
		chunks: []string{"Hello", " ", "StarNet", "!"},
	})
	control := NewControlPlaneFromEnv()
	handler := NewRouterWithControlPlane(reg, "secret-token", nil, nil, NewResponseCacheFromEnv(false), NewTelemetryCollectorFromEnv(false), control)

	body := `{"model":"test-stream","stream":true,"messages":[{"role":"user","content":"ping"}]}`
	req := httptest.NewRequest(http.MethodPost, "/api/chat", bytes.NewBufferString(body))
	req.RemoteAddr = "127.0.0.1:54321"
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-StarNet-Agent", "starnet-test")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); !strings.Contains(ct, "application/x-ndjson") {
		t.Fatalf("expected application/x-ndjson, got %q", ct)
	}

	lines := strings.Split(strings.TrimSpace(rec.Body.String()), "\n")
	if len(lines) != 5 {
		t.Fatalf("expected 4 delta NDJSON lines + 1 final done line = 5 lines, got %d:\n%s", len(lines), rec.Body.String())
	}

	var assembled strings.Builder
	var sawDone bool
	for i, line := range lines {
		var frame struct {
			Model   string `json:"model"`
			Done    bool   `json:"done"`
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		}
		if err := json.Unmarshal([]byte(line), &frame); err != nil {
			t.Fatalf("line %d invalid JSON: %v", i, err)
		}
		assembled.WriteString(frame.Message.Content)
		if i < len(lines)-1 && frame.Done {
			t.Fatalf("line %d unexpectedly had done=true", i)
		}
		if i == len(lines)-1 {
			sawDone = frame.Done
		}
	}
	if !sawDone {
		t.Fatalf("expected final NDJSON line to have done=true")
	}
	if assembled.String() != "Hello StarNet!" {
		t.Fatalf("expected assembled content %q, got %q", "Hello StarNet!", assembled.String())
	}

	// Verify ControlPlane recorded the /api/chat usage in the 60s window.
	snap := control.WindowStats(60, reg.ResidencyStats())
	if snap.Requests < 1 || snap.Successes < 1 {
		t.Fatalf("expected ControlPlane to record /api/chat usage, got %+v", snap)
	}
}

func TestOllamaPSReportsRealExpiresAt(t *testing.T) {
	reg := NewProviderRegistry("local-a", &fakeStreamingBackend{chunks: []string{"ok"}})
	reg.reserveResident("local-a", 4096, func() bool { return true })
	reg.reserveResident("local-pinned", 2048, func() bool { return true })

	control := NewControlPlaneFromEnv()
	control.mu.Lock()
	control.config.UnloadOnIdle = true
	control.config.IdleTimeoutSeconds = 180
	control.config.PinnedModels = []string{"local-pinned"}
	control.mu.Unlock()

	handler := NewRouterWithControlPlane(reg, "tok", nil, nil, NewResponseCacheFromEnv(false), NewTelemetryCollectorFromEnv(false), control)
	req := httptest.NewRequest(http.MethodGet, "/api/ps", nil)
	req.RemoteAddr = "127.0.0.1:54321"
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	var resp struct {
		Models []struct {
			Name      string `json:"name"`
			ExpiresAt string `json:"expires_at"`
		} `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode /api/ps: %v", err)
	}
	byName := map[string]string{}
	for _, m := range resp.Models {
		byName[m.Name] = m.ExpiresAt
	}
	if byName["local-pinned"] != "0001-01-01T00:00:00Z" {
		t.Fatalf("expected pinned model never-expiring timestamp, got %q", byName["local-pinned"])
	}
	expTime, err := time.Parse(time.RFC3339, byName["local-a"])
	if err != nil {
		t.Fatalf("parse local-a expires_at %q: %v", byName["local-a"], err)
	}
	delta := time.Until(expTime)
	if delta < 150*time.Second || delta > 190*time.Second {
		t.Fatalf("expected local-a expires_at ~180s from now, got delta=%s", delta)
	}
}

func TestAcquireModelSlotAndGlobalLimiterAbortOnCancel(t *testing.T) {
	control := NewControlPlaneFromEnv()
	control.mu.Lock()
	control.config.MaxConcurrentRequests = 1
	control.mu.Unlock()

	r := &Router{
		registry:   NewProviderRegistry("m1", &fakeStreamingBackend{chunks: []string{"ok"}}),
		modelSlots: make(map[string]*concurrencyLimiter),
		control:    control,
	}

	// Hold model slot and verify a second caller aborts immediately on ctx cancel.
	unlock, err := r.acquireModelSlot(context.Background(), "m1")
	if err != nil {
		t.Fatalf("first acquireModelSlot failed: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 25*time.Millisecond)
	defer cancel()
	if _, err := r.acquireModelSlot(ctx, "m1"); err == nil {
		t.Fatalf("expected second acquireModelSlot to abort on timeout")
	}
	unlock()

	// Hold global concurrency slot (limit=1) and verify second caller aborts on cancel.
	releaseGlobal, err := r.acquireGlobalSlot(context.Background())
	if err != nil {
		t.Fatalf("first acquireGlobalSlot failed: %v", err)
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), 25*time.Millisecond)
	defer cancel2()
	if _, err := r.acquireGlobalSlot(ctx2); err == nil {
		t.Fatalf("expected second acquireGlobalSlot to abort on timeout")
	}
	releaseGlobal()

	// After release, acquiring again succeeds immediately.
	releaseGlobal2, err := r.acquireGlobalSlot(context.Background())
	if err != nil {
		t.Fatalf("acquireGlobalSlot after release failed: %v", err)
	}
	releaseGlobal2()
}

func TestLoadProviderConfigGracefullySkipsMissingCommandAndGGUF(t *testing.T) {
	tmp := t.TempDir()
	cfgPath := filepath.Join(tmp, "providers.json")
	cfg := `{
  "providers": [
    {
      "id": "missing-cmd",
      "kind": "command",
      "command": "/nonexistent/path/to/python999",
      "args": ["worker.py"],
      "memory_mb": 4096
    },
    {
      "id": "missing-gguf",
      "kind": "gguf-native",
      "model_path": "/nonexistent/path/model.gguf",
      "memory_mb": 4096
    },
    {
      "id": "valid-cmd",
      "kind": "command",
      "command": "/bin/echo",
      "args": ["ok"],
      "memory_mb": 128
    }
  ]
}`
	if err := os.WriteFile(cfgPath, []byte(cfg), 0o600); err != nil {
		t.Fatalf("write config: %v", err)
	}
	reg := NewProviderRegistry("", nil)
	if err := LoadProviderConfig(cfgPath, reg); err != nil {
		t.Fatalf("expected LoadProviderConfig to gracefully skip missing local assets, got error: %v", err)
	}
	if _, ok := reg.Get("missing-cmd"); ok {
		t.Fatalf("missing-cmd should have been skipped")
	}
	if _, ok := reg.Get("missing-gguf"); ok {
		t.Fatalf("missing-gguf should have been skipped")
	}
	if _, ok := reg.Get("valid-cmd"); !ok {
		t.Fatalf("valid-cmd should have been registered")
	}
}
