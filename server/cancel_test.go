package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"sync/atomic"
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

type cancelAwareBackend struct {
	started chan struct{}
	reply   string
	calls   atomic.Int32
}

func (b *cancelAwareBackend) Generate(ctx context.Context, _ []Message) (string, error) {
	res, err := b.GenerateChat(ctx, nil, GenerateOptions{}, nil)
	return res.Content, err
}
func (b *cancelAwareBackend) GenerateChat(ctx context.Context, _ []Message, _ GenerateOptions, _ json.RawMessage) (ChatResult, error) {
	b.calls.Add(1)
	if b.started != nil {
		select {
		case <-b.started:
		default:
			close(b.started)
		}
		select {
		case <-ctx.Done():
			return ChatResult{}, ctx.Err()
		case <-time.After(3 * time.Second):
			return ChatResult{}, errors.New("cancel did not arrive")
		}
	}
	return ChatResult{Content: b.reply}, nil
}
func (b *cancelAwareBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	return make([][]float32, len(inputs)), nil
}
func (b *cancelAwareBackend) Snapshot() ([]byte, error) { return nil, errors.New("unsupported") }
func (b *cancelAwareBackend) Restore([]byte) error      { return errors.New("unsupported") }

func TestCancelDoesNotStartFallback(t *testing.T) {
	primary := &cancelAwareBackend{started: make(chan struct{})}
	backup := &cancelAwareBackend{reply: "should-not-run"}
	reg := NewProviderRegistry("primary-cancel", primary)
	if err := reg.Register("backup-healthy", "backup-healthy", backup); err != nil {
		t.Fatal(err)
	}
	handler := NewRouterWithRegistry(reg, "test-token", nil, nil)

	done := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		done <- doChat(t, handler, map[string]any{
			"request_id": "cancel-fallback-1",
			"model":      "primary-cancel",
			"messages":   []Message{{Role: "user", Content: "hello"}},
		}, nil)
	}()

	select {
	case <-primary.started:
	case <-time.After(2 * time.Second):
		t.Fatal("primary generation did not start")
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/cancel/cancel-fallback-1", nil)
	req.Header.Set("Authorization", "Bearer test-token")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("cancel status = %d body=%s", rec.Code, rec.Body.String())
	}

	select {
	case chatRec := <-done:
		if chatRec.Header().Get("X-EVR-Fallback-To") != "" {
			t.Fatalf("cancel started fallback to %q", chatRec.Header().Get("X-EVR-Fallback-To"))
		}
		if chatRec.Code == http.StatusOK {
			t.Fatalf("cancelled chat unexpectedly succeeded: %s", chatRec.Body.String())
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancelled chat did not return")
	}
	if backup.calls.Load() != 0 {
		t.Fatalf("fallback backend ran %d time(s) after cancel", backup.calls.Load())
	}
}
