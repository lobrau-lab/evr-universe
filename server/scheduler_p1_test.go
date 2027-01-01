package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type blockingTestBackend struct {
	started chan struct{}
	release chan struct{}
	active  atomic.Int32
	maxSeen atomic.Int32
}

func (b *blockingTestBackend) Generate(ctx context.Context, _ []Message) (string, error) {
	cur := b.active.Add(1)
	defer b.active.Add(-1)
	for {
		prev := b.maxSeen.Load()
		if cur <= prev || b.maxSeen.CompareAndSwap(prev, cur) {
			break
		}
	}
	select {
	case b.started <- struct{}{}:
	default:
	}
	select {
	case <-b.release:
		return "ok", nil
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

func (b *blockingTestBackend) Embed(_ context.Context, _ []string) ([][]float32, error) {
	return nil, nil
}

func (b *blockingTestBackend) Snapshot() ([]byte, error) { return nil, nil }
func (b *blockingTestBackend) Restore(_ []byte) error    { return nil }

func TestP1SingleSlotAndBoundedModelQueueReturns429(t *testing.T) {
	be := &blockingTestBackend{
		started: make(chan struct{}, 4),
		release: make(chan struct{}),
	}
	reg := NewProviderRegistry("evr-test", be)
	control := NewControlPlaneFromEnv()
	control.mu.Lock()
	control.config.MaxConcurrentRequests = 16
	control.config.MaxQueue = 1
	control.mu.Unlock()

	h := NewRouterWithControlPlane(reg, "tok", nil, nil, NewResponseCacheFromEnv(false), NewTelemetryCollectorFromEnv(false), control)

	makeReq := func(reqID string) *http.Request {
		body, _ := json.Marshal(map[string]any{
			"request_id": reqID,
			"model":      "evr-test",
			"messages":   []map[string]string{{"role": "user", "content": "hi " + reqID}},
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Authorization", "Bearer tok")
		req.Header.Set("Content-Type", "application/json")
		return req
	}

	var wg sync.WaitGroup
	rec1 := httptest.NewRecorder()
	wg.Add(1)
	go func() {
		defer wg.Done()
		h.ServeHTTP(rec1, makeReq("req-1"))
	}()
	<-be.started

	// Second request enters bounded per-model waiter queue (depth 1).
	rec2 := httptest.NewRecorder()
	wg.Add(1)
	go func() {
		defer wg.Done()
		h.ServeHTTP(rec2, makeReq("req-2"))
	}()
	time.Sleep(40 * time.Millisecond)

	// Third concurrent request must be immediately rejected with HTTP 429 queue_full.
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, makeReq("req-3"))
	if rec3.Code != http.StatusTooManyRequests {
		t.Fatalf("expected 429 queue_full for 3rd request, got %d: %s", rec3.Code, rec3.Body.String())
	}

	close(be.release)
	wg.Wait()

	if rec1.Code != http.StatusOK || rec2.Code != http.StatusOK {
		t.Fatalf("expected req-1 and req-2 to succeed (200), got %d and %d", rec1.Code, rec2.Code)
	}
	if be.maxSeen.Load() != 1 {
		t.Fatalf("G2 violation: expected max concurrent active=1, saw %d", be.maxSeen.Load())
	}
}

func TestP1QueuedRequestCancellationFreesSlotImmediately(t *testing.T) {
	be := &blockingTestBackend{
		started: make(chan struct{}, 4),
		release: make(chan struct{}),
	}
	reg := NewProviderRegistry("evr-test", be)
	control := NewControlPlaneFromEnv()
	control.mu.Lock()
	control.config.MaxConcurrentRequests = 16
	control.config.MaxQueue = 1
	control.mu.Unlock()

	h := NewRouterWithControlPlane(reg, "tok", nil, nil, NewResponseCacheFromEnv(false), NewTelemetryCollectorFromEnv(false), control)

	makeReq := func(reqID string) *http.Request {
		body, _ := json.Marshal(map[string]any{
			"request_id": reqID,
			"model":      "evr-test",
			"messages":   []map[string]string{{"role": "user", "content": "msg " + reqID}},
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Authorization", "Bearer tok")
		req.Header.Set("Content-Type", "application/json")
		return req
	}

	var wg sync.WaitGroup
	rec1 := httptest.NewRecorder()
	wg.Add(1)
	go func() {
		defer wg.Done()
		h.ServeHTTP(rec1, makeReq("active-1"))
	}()
	<-be.started

	// Queue a waiter and cancel it via POST /v1/cancel/queued-cancel while still queued.
	rec2 := httptest.NewRecorder()
	done2 := make(chan struct{})
	go func() {
		defer close(done2)
		h.ServeHTTP(rec2, makeReq("queued-cancel"))
	}()
	time.Sleep(40 * time.Millisecond)

	cancelReq := httptest.NewRequest(http.MethodPost, "/v1/cancel/queued-cancel", nil)
	cancelReq.Header.Set("Authorization", "Bearer tok")
	cancelRec := httptest.NewRecorder()
	h.ServeHTTP(cancelRec, cancelReq)
	if cancelRec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /v1/cancel/queued-cancel, got %d: %s", cancelRec.Code, cancelRec.Body.String())
	}

	select {
	case <-done2:
	case <-time.After(2 * time.Second):
		t.Fatalf("queued request did not abort promptly on POST /v1/cancel")
	}

	close(be.release)
	wg.Wait()
}
