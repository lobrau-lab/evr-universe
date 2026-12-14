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
	"time"
)

type countingBackend struct {
	calls int
	reply string
}

func (b *countingBackend) Generate(_ context.Context, _ []Message) (string, error) {
	b.calls++
	return b.reply, nil
}

func (b *countingBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	return EchoEngine{}.Embed(context.Background(), inputs)
}

func (b *countingBackend) Snapshot() ([]byte, error) { return []byte(`{}`), nil }
func (b *countingBackend) Restore([]byte) error      { return nil }

func (b *countingBackend) GenerateWithOptions(_ context.Context, _ []Message, _ GenerateOptions) (ChatResult, error) {
	b.calls++
	return ChatResult{Content: b.reply}, nil
}

func TestResponseCacheHitMissBypassAndStats(t *testing.T) {
	backend := &countingBackend{reply: "def add(a, b):\n    return a + b"}
	registry := NewProviderRegistry("evr-local", backend)
	cache := NewResponseCache(true, 16, time.Minute, false)
	telemetryPath := filepath.Join(t.TempDir(), "interactions.jsonl")
	telemetry := NewTelemetryCollector(true, telemetryPath)
	handler := NewRouterWithTelemetry(registry, "test-secret", nil, nil, cache, telemetry)

	body := `{"model":"evr-local","temperature":0,"messages":[{"role":"user","content":"Write python add(a, b)"}]}`

	// 1. First request -> MISS + recorded in telemetry
	req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req1.Header.Set("Authorization", "Bearer test-secret")
	rec1 := httptest.NewRecorder()
	handler.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("first status = %d, want 200: %s", rec1.Code, rec1.Body.String())
	}
	if got := rec1.Header().Get("X-EVR-Cache"); got != "MISS" {
		t.Fatalf("first X-EVR-Cache = %q, want MISS", got)
	}
	if backend.calls != 1 {
		t.Fatalf("backend.calls = %d, want 1", backend.calls)
	}

	// 2. Second identical request -> HIT (backend not called again, telemetry not duplicated)
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req2.Header.Set("Authorization", "Bearer test-secret")
	rec2 := httptest.NewRecorder()
	handler.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("second status = %d, want 200", rec2.Code)
	}
	if got := rec2.Header().Get("X-EVR-Cache"); got != "HIT" {
		t.Fatalf("second X-EVR-Cache = %q, want HIT", got)
	}
	if backend.calls != 1 {
		t.Fatalf("backend.calls after cache hit = %d, want 1", backend.calls)
	}

	// 3. Bypass header -> BYPASS (backend called, telemetry records)
	req3 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req3.Header.Set("Authorization", "Bearer test-secret")
	req3.Header.Set("X-EVR-Cache", "bypass")
	rec3 := httptest.NewRecorder()
	handler.ServeHTTP(rec3, req3)
	if rec3.Code != http.StatusOK {
		t.Fatalf("bypass status = %d, want 200", rec3.Code)
	}
	if got := rec3.Header().Get("X-EVR-Cache"); got != "BYPASS" {
		t.Fatalf("bypass X-EVR-Cache = %q, want BYPASS", got)
	}
	if backend.calls != 2 {
		t.Fatalf("backend.calls after bypass = %d, want 2", backend.calls)
	}

	// 4. Stats endpoint
	statsReq := httptest.NewRequest(http.MethodGet, "/v1/stats", nil)
	statsReq.Header.Set("Authorization", "Bearer test-secret")
	statsRec := httptest.NewRecorder()
	handler.ServeHTTP(statsRec, statsReq)
	if statsRec.Code != http.StatusOK {
		t.Fatalf("stats status = %d, want 200", statsRec.Code)
	}
	var stats struct {
		Cache     CacheStats     `json:"cache"`
		Telemetry TelemetryStats `json:"telemetry"`
	}
	if err := json.Unmarshal(statsRec.Body.Bytes(), &stats); err != nil {
		t.Fatalf("unmarshal stats: %v", err)
	}
	if stats.Cache.Hits != 1 || stats.Cache.Misses != 1 || stats.Cache.Entries != 1 {
		t.Fatalf("unexpected cache stats: %+v", stats.Cache)
	}
	if stats.Telemetry.Recorded != 2 {
		t.Fatalf("unexpected telemetry recorded count: %+v", stats.Telemetry)
	}

	raw, err := os.ReadFile(telemetryPath)
	if err != nil {
		t.Fatalf("read telemetry file: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 2 {
		t.Fatalf("telemetry lines = %d, want 2", len(lines))
	}
	var rec TelemetryRecord
	if err := json.Unmarshal([]byte(lines[0]), &rec); err != nil {
		t.Fatalf("unmarshal telemetry record: %v", err)
	}
	if rec.Route != "code" || !strings.Contains(rec.Text, "<|evr|>def add(a, b):") {
		t.Fatalf("unexpected telemetry record: %+v", rec)
	}
}

func TestTelemetrySkipsSecretsAndDegradedOutputs(t *testing.T) {
	telemetryPath := filepath.Join(t.TempDir(), "interactions.jsonl")
	collector := NewTelemetryCollector(true, telemetryPath)

	collector.Record("evr-local", []Message{{Role: "user", Content: "my key is sk-1234567890"}}, ChatResult{Content: "ok"}, "stop", 10*time.Millisecond)
	collector.Record("evr-local", []Message{{Role: "user", Content: "hello"}}, ChatResult{Content: "[]"}, "stop", 10*time.Millisecond)
	collector.Record("evr-local", []Message{{Role: "user", Content: "hello"}}, ChatResult{Content: "Hi there!"}, "stop", 10*time.Millisecond)

	stats := collector.Stats()
	if stats.SkippedSecret != 1 || stats.SkippedQuality != 1 || stats.Recorded != 1 {
		t.Fatalf("unexpected telemetry filtering stats: %+v", stats)
	}
	raw, err := os.ReadFile(telemetryPath)
	if err != nil {
		t.Fatalf("read telemetry file: %v", err)
	}
	if bytes.Count(raw, []byte("\n")) != 1 {
		t.Fatalf("expected exactly 1 recorded line, got %q", string(raw))
	}
}
