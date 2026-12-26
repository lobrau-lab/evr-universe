package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestInflightTrackerIdempotentAndRaceSafe(t *testing.T) {
	tr := NewInflightTracker()
	ctx, cancel := context.WithCancel(context.Background())
	cleanup := tr.Register(cancel, "req-1", "trace-1")
	defer cleanup()

	if tr.Count() != 2 {
		t.Fatalf("count = %d, want 2", tr.Count())
	}

	var wg sync.WaitGroup
	cancelledHits := 0
	var mu sync.Mutex
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			id := "req-1"
			if idx%2 == 0 {
				id = "trace-1"
			}
			if tr.Cancel(id) {
				mu.Lock()
				cancelledHits++
				mu.Unlock()
			}
		}(i)
	}
	wg.Wait()

	if ctx.Err() == nil {
		t.Fatal("expected context to be cancelled")
	}
	if cancelledHits < 1 {
		t.Fatal("expected at least one Cancel call to return true")
	}
	if tr.Cancel("req-1") {
		t.Fatal("repeated Cancel after cancellation must return false")
	}
	cleanup()
	if tr.Count() != 0 {
		t.Fatalf("count after cleanup = %d, want 0", tr.Count())
	}
}

func TestCancelEndpointAuthAndIdempotency(t *testing.T) {
	token := "test-secret-token-value-1234567890"
	handler := NewRouter(&EchoEngine{}, token, nil)

	// Unauthorized cancel must return 401.
	unauth := httptest.NewRequest(http.MethodPost, "/v1/cancel/missing-id", nil)
	unauthRec := httptest.NewRecorder()
	handler.ServeHTTP(unauthRec, unauth)
	if unauthRec.Code != http.StatusUnauthorized {
		t.Fatalf("unauth cancel status = %d, want 401", unauthRec.Code)
	}

	// Authorized cancel of unknown/finished ID returns 200 cancelled=false.
	req := httptest.NewRequest(http.MethodPost, "/v1/cancel/missing-id", nil)
	req.Header.Set("Authorization", "Bearer "+token)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("cancel status = %d, want 200", rec.Code)
	}
	if body := rec.Body.String(); !containsAll(body, `"cancelled":false`, `"request_id":"missing-id"`) {
		t.Fatalf("unexpected cancel body: %s", body)
	}
}

const slowCancelableWorker = `
import json, sys, time
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    msg = req["messages"][-1]["content"]
    if msg == "slow":
        if req.get("stream"):
            sys.stdout.write(json.dumps({"delta": "start", "done": False}) + "\n")
            sys.stdout.flush()
        time.sleep(10)
    resp = {"content": "ok:" + msg}
    if req.get("stream"):
        resp["done"] = True
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
`

func TestCommandBackendCancelStopsWorkerAndRecovers(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not available")
	}
	script := filepath.Join(t.TempDir(), "slow_worker.py")
	if err := os.WriteFile(script, []byte(slowCancelableWorker), 0o600); err != nil {
		t.Fatal(err)
	}
	reg := NewProviderRegistry("evr-local", EchoEngine{})
	reg.SetMetalLeaseConfig(MetalLeaseConfig{LockPath: filepath.Join(t.TempDir(), "metal.lock"), WaitTimeout: 2 * time.Second})
	b, err := NewCommandBackend(ProviderSpec{
		ID: "slow", Kind: "command", Command: python,
		Args: []string{script}, Persistent: true, MemoryMB: 10, TimeoutSeconds: 15,
	})
	if err != nil {
		t.Fatal(err)
	}
	b.registry = reg
	if err := reg.Register("slow", "test", b); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(150 * time.Millisecond)
		cancel()
	}()
	start := time.Now()
	_, err = b.GenerateChat(ctx, []Message{{Role: "user", Content: "slow"}}, GenerateOptions{}, nil)
	if err == nil {
		t.Fatal("expected cancelled slow generation to return error")
	}
	if time.Since(start) > 3*time.Second {
		t.Fatalf("cancellation did not stop worker promptly: %v", time.Since(start))
	}

	// Follow-up request must succeed cleanly with lease and slot released.
	res, err := b.GenerateChat(context.Background(), []Message{{Role: "user", Content: "fast"}}, GenerateOptions{}, nil)
	if err != nil || res.Content != "ok:fast" {
		t.Fatalf("follow-up request failed: res=%+v err=%v", res, err)
	}
	b.stopWorkerIfIdle()
}
