package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

type blockingBGBackend struct {
	EchoEngine
	started   chan struct{}
	cancelled chan struct{}
}

func (b *blockingBGBackend) Generate(ctx context.Context, messages []Message) (string, error) {
	select {
	case <-b.started:
	default:
		close(b.started)
	}
	<-ctx.Done()
	select {
	case <-b.cancelled:
	default:
		close(b.cancelled)
	}
	return "", ctx.Err()
}

func TestForegroundPreemptsInflightBackgroundRequest(t *testing.T) {
	bgBackend := &blockingBGBackend{
		started:   make(chan struct{}),
		cancelled: make(chan struct{}),
	}
	registry := NewProviderRegistry("fg-model", EchoEngine{})
	if err := registry.Register("bg-model", "test", bgBackend); err != nil {
		t.Fatal(err)
	}
	handler := NewRouterWithTelemetry(registry, "secret-token", nil, nil, nil, nil)

	bgDone := make(chan int, 1)
	go func() {
		body := `{"model":"bg-model","messages":[{"role":"user","content":"summarize"}]}`
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
		req.Header.Set("Authorization", "Bearer secret-token")
		req.Header.Set("X-EVR-Agent", "evr-bg-worker")
		req.Header.Set("X-EVR-Priority", "background")
		req.Header.Set("X-EVR-Session", "bg-extract_memory-sess1")
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		bgDone <- rec.Code
	}()

	select {
	case <-bgBackend.started:
	case <-time.After(2 * time.Second):
		t.Fatal("background request did not start in time")
	}

	fgBody := `{"model":"fg-model","messages":[{"role":"user","content":"hello foreground"}]}`
	fgReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(fgBody))
	fgReq.Header.Set("Authorization", "Bearer secret-token")
	fgReq.Header.Set("X-EVR-Session", "sess1")
	fgRec := httptest.NewRecorder()
	handler.ServeHTTP(fgRec, fgReq)
	if fgRec.Code != http.StatusOK {
		t.Fatalf("foreground status = %d, want 200 (body=%s)", fgRec.Code, fgRec.Body.String())
	}

	select {
	case <-bgBackend.cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("expected foreground request to immediately cancel in-flight background request")
	}

	select {
	case <-bgDone:
	case <-time.After(2 * time.Second):
		t.Fatal("background handler did not exit after cancellation")
	}
}

func TestBackgroundAdmissionNeverEvictsForegroundResident(t *testing.T) {
	registry := NewProviderRegistry("fg-primary", EchoEngine{})
	registry.SetResidencyBudgetMB(250)

	evicted := false
	if err := registry.AdmitResident("fg-primary", 200, func() bool {
		evicted = true
		return true
	}); err != nil {
		t.Fatalf("foreground admission failed: %v", err)
	}

	bgCtx := withBackgroundPriority(context.Background())
	err := registry.AdmitResidentForContext(bgCtx, "bg-helper", 100, func() bool { return true })
	if err == nil {
		t.Fatal("expected background admission to be rejected under UMA budget")
	}
	if !IsUMAPressureError(err) || !IsNonFallbackError(err) {
		t.Fatalf("expected non-fallback UMAPressureError, got %v", err)
	}
	if evicted {
		t.Fatal("background admission must NEVER evict an existing foreground resident model")
	}
	snap := registry.ResidencyStats()
	if snap.UsedMB != 200 || snap.Evictions != 0 {
		t.Fatalf("unexpected residency snapshot after rejected background admission: %+v", snap)
	}

	// Verify a smaller background worker that fits without evicting IS admitted.
	if err := registry.AdmitResidentForContext(bgCtx, "bg-small", 40, func() bool { return true }); err != nil {
		t.Fatalf("expected co-resident small background worker to be admitted, got %v", err)
	}
	snap = registry.ResidencyStats()
	if snap.UsedMB != 240 || snap.Evictions != 0 {
		t.Fatalf("unexpected co-resident snapshot: %+v", snap)
	}
	_ = json.Valid(nil)
}
