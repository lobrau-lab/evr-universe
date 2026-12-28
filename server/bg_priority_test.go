package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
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

func TestCooperativeSIGUSR1CancelKeepsPersistentWorkerWarm(t *testing.T) {
	python := "/usr/bin/python3"
	scriptPath := t.TempDir() + "/coop_worker.py"
	script := `import json, os, signal, sys, time
cancelled = False
def on_usr1(_s, _f):
    global cancelled
    cancelled = True
signal.signal(signal.SIGUSR1, on_usr1)
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    if not line.strip():
        continue
    cancelled = False
    req = json.loads(line)
    msg = req["messages"][-1]["content"]
    if msg == "slow":
        for _ in range(200):
            if cancelled:
                sys.stdout.write(json.dumps({"error": "cancelled", "code": "cancelled", "http_status": 499}) + "\n")
                sys.stdout.flush()
                break
            time.sleep(0.01)
        else:
            sys.stdout.write(json.dumps({"content": "finished"}) + "\n")
            sys.stdout.flush()
    else:
        sys.stdout.write(json.dumps({"content": f"pid={os.getpid()}"}) + "\n")
        sys.stdout.flush()
`
	if err := writeTestFile(scriptPath, script); err != nil {
		t.Fatal(err)
	}
	backend, err := NewCommandBackend(ProviderSpec{
		ID: "coop-bg", Kind: "command", Command: python,
		Args: []string{scriptPath}, Persistent: true, MemoryMB: 50,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer backend.killWorkerLocked()

	first, err := backend.Generate(context.Background(), []Message{{Role: "user", Content: "ping"}})
	if err != nil {
		t.Fatalf("first generate failed: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(40 * time.Millisecond)
		cancel()
	}()
	_, cancelErr := backend.Generate(ctx, []Message{{Role: "user", Content: "slow"}})
	if cancelErr == nil {
		t.Fatal("expected slow generate to return context.Canceled")
	}

	second, err := backend.Generate(context.Background(), []Message{{Role: "user", Content: "ping"}})
	if err != nil {
		t.Fatalf("second generate after cooperative cancel failed: %v", err)
	}
	if first != second {
		t.Fatalf("worker was killed and restarted after cooperative cancel: first=%q second=%q", first, second)
	}
}

func writeTestFile(path, content string) error {
	return os.WriteFile(path, []byte(content), 0o600)
}
