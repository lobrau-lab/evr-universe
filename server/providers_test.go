package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestOpenAIHTTPBackendNormalizesChatAndEmbeddings(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Header.Get("Authorization") != "Bearer secret" {
			t.Fatalf("authorization header was not forwarded")
		}
		var request map[string]any
		if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "application/json")
		if req.URL.Path == "/v1/chat/completions" {
			_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": "from provider"}}}})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": []any{map[string]any{"index": 0, "embedding": []float32{0.25, -0.5}}}})
	}))
	defer server.Close()

	backend, err := NewOpenAIHTTPBackend(ProviderSpec{ID: "local", BaseURL: server.URL, Model: "demo", APIKey: "secret"})
	if err != nil {
		t.Fatal(err)
	}
	content, err := backend.Generate(context.Background(), []Message{{Role: "user", Content: "hello"}})
	if err != nil || content != "from provider" {
		t.Fatalf("content=%q err=%v", content, err)
	}
	vectors, err := backend.Embed(context.Background(), []string{"hello"})
	if err != nil || len(vectors) != 1 || len(vectors[0]) != 2 || vectors[0][0] != 0.25 {
		t.Fatalf("vectors=%v err=%v", vectors, err)
	}
}

func TestCommandBackendUsesJSONStdinContract(t *testing.T) {
	backend, err := NewCommandBackend(ProviderSpec{
		ID:      "command",
		Kind:    "command",
		Command: "/bin/sh",
		Args:    []string{"-c", "read request; printf '{\"content\":\"command response\"}'"},
	})
	if err != nil {
		t.Fatal(err)
	}
	content, err := backend.Generate(context.Background(), []Message{{Role: "user", Content: "hello"}})
	if err != nil || content != "command response" {
		t.Fatalf("content=%q err=%v", content, err)
	}
}

func TestProviderRegistryListsAndSelectsModels(t *testing.T) {
	registry := NewProviderRegistry("one", EchoEngine{})
	if err := registry.Register("two", "test-provider", EchoEngine{}); err != nil {
		t.Fatal(err)
	}
	if _, ok := registry.Get("two"); !ok {
		t.Fatal("registered model was not selectable")
	}
	if got := len(registry.Models()); got != 2 {
		t.Fatalf("model count=%d, want 2", got)
	}
	if err := registry.SetDefault("two"); err != nil || registry.DefaultID() != "two" {
		t.Fatalf("default model=%q err=%v", registry.DefaultID(), err)
	}
}

const fakePersistentWorker = `
import json, sys
counter = 0
if "--persistent" in sys.argv:
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        counter += 1
        print(json.dumps({"content": str(counter)}), flush=True)
else:
    print(json.dumps({"content": "1"}))
`

func writeFakeWorker(t *testing.T) (python, script string) {
	t.Helper()
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 not available")
	}
	script = filepath.Join(t.TempDir(), "fake_worker.py")
	if err := os.WriteFile(script, []byte(fakePersistentWorker), 0o600); err != nil {
		t.Fatal(err)
	}
	return python, script
}

func TestPersistentWorkerReusesProcess(t *testing.T) {
	python, script := writeFakeWorker(t)
	backend, err := NewCommandBackend(ProviderSpec{
		ID: "fake", Kind: "command", Command: python,
		Args: []string{script}, Persistent: true, MemoryMB: 10,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer backend.stopWorkerIfIdle()
	ctx := context.Background()
	msgs := []Message{{Role: "user", Content: "hi"}}
	first, err := backend.Generate(ctx, msgs)
	if err != nil {
		t.Fatal(err)
	}
	second, err := backend.Generate(ctx, msgs)
	if err != nil {
		t.Fatal(err)
	}
	if first != "1" || second != "2" {
		t.Fatalf("persistent counter = %q then %q, want 1 then 2 (same process)", first, second)
	}
}

func TestResidencyEvictsIdleWorker(t *testing.T) {
	python, script := writeFakeWorker(t)
	registry := NewProviderRegistry("evr-local", EchoEngine{})
	registry.SetResidencyBudgetMB(100)
	makeBackend := func(id string) *CommandBackend {
		backend, err := NewCommandBackend(ProviderSpec{
			ID: id, Kind: "command", Command: python,
			Args: []string{script}, Persistent: true, MemoryMB: 60,
		})
		if err != nil {
			t.Fatal(err)
		}
		backend.registry = registry
		if err := registry.Register(id, "test", backend); err != nil {
			t.Fatal(err)
		}
		return backend
	}
	a := makeBackend("a")
	b := makeBackend("b")
	ctx := context.Background()
	msgs := []Message{{Role: "user", Content: "hi"}}

	if got, err := a.Generate(ctx, msgs); err != nil || got != "1" {
		t.Fatalf("a first = %q err=%v, want 1", got, err)
	}
	// Starting b (60MB) with a budget of 100MB must evict idle a (60MB).
	if got, err := b.Generate(ctx, msgs); err != nil || got != "1" {
		t.Fatalf("b first = %q err=%v, want 1", got, err)
	}
	// a was evicted, so its counter restarts at 1 (and its restart evicts b).
	if got, err := a.Generate(ctx, msgs); err != nil || got != "1" {
		t.Fatalf("a after eviction = %q err=%v, want 1 (restarted)", got, err)
	}
	if got, err := a.Generate(ctx, msgs); err != nil || got != "2" {
		t.Fatalf("a second = %q err=%v, want 2 (resident again)", got, err)
	}
	_ = b
}

func TestOpenAIHTTPBackendReadsAPIKeyEnvAndNormalizesV1BaseURL(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != "/v1/responses" {
			t.Fatalf("path=%q, want /v1/responses", req.URL.Path)
		}
		if req.Header.Get("Authorization") != "Bearer env-secret" {
			t.Fatalf("authorization header was not loaded from api_key_env")
		}
		var request map[string]any
		if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		if request["model"] != "grok-4.7" {
			t.Fatalf("model=%v, want grok-4.7", request["model"])
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "resp_test",
			"status": "completed",
			"output": []any{map[string]any{"type": "message", "content": []any{map[string]any{"type": "output_text", "text": "from spacexsi"}}}},
		})
	}))
	defer server.Close()

	t.Setenv("XAI_API_KEY", "env-secret")
	backend, err := NewProviderBackend(ProviderSpec{
		ID:        "spacexsi/grok-4.7",
		Kind:      "openai-compatible",
		BaseURL:   server.URL + "/v1",
		Model:     "grok-4.7",
		APIKeyEnv: "XAI_API_KEY",
	})
	if err != nil {
		t.Fatal(err)
	}
	content, err := backend.Generate(context.Background(), []Message{{Role: "user", Content: "hello"}})
	if err != nil || content != "from spacexsi" {
		t.Fatalf("content=%q err=%v", content, err)
	}
}

func TestProviderBackendRequiresConfiguredAPIKeyEnv(t *testing.T) {
	t.Setenv("XAI_API_KEY", "")
	_, err := NewProviderBackend(ProviderSpec{
		ID:        "spacexsi/grok-4.7",
		Kind:      "openai-compatible",
		BaseURL:   "https://api.x.ai/v1",
		Model:     "grok-4.7",
		APIKeyEnv: "XAI_API_KEY",
	})
	if err == nil {
		t.Fatal("expected missing XAI_API_KEY to fail closed")
	}
}

type testRoundTripFunc func(*http.Request) (*http.Response, error)

func (f testRoundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestGeminiBackendReadsAPIKeyEnvAndUsesOpenAICompatPath(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "gemini-secret")
	backend, err := NewProviderBackend(ProviderSpec{
		ID:    "google/gemini-2.5-flash",
		Kind:  "gemini",
		Model: "gemini-2.5-flash",
	})
	if err != nil {
		t.Fatal(err)
	}
	httpBackend, ok := backend.(*OpenAIHTTPBackend)
	if !ok {
		t.Fatalf("expected *OpenAIHTTPBackend, got %T", backend)
	}
	httpBackend.client.Transport = testRoundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.URL.String() != "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions" {
			t.Fatalf("url=%q, want https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", req.URL.String())
		}
		if req.Header.Get("Authorization") != "Bearer gemini-secret" {
			t.Fatalf("authorization header=%q, want Bearer gemini-secret", req.Header.Get("Authorization"))
		}
		var request map[string]any
		if err := json.NewDecoder(req.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		if request["model"] != "gemini-2.5-flash" {
			t.Fatalf("model=%v, want gemini-2.5-flash", request["model"])
		}
		rec := httptest.NewRecorder()
		rec.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(rec).Encode(map[string]any{
			"choices": []any{map[string]any{"message": map[string]string{"content": "from gemini"}}},
		})
		return rec.Result(), nil
	})

	content, err := backend.Generate(context.Background(), []Message{{Role: "user", Content: "hello"}})
	if err != nil || content != "from gemini" {
		t.Fatalf("content=%q err=%v", content, err)
	}
}

func TestGeminiBackendFallsBackToGoogleAPIKeyAndFailsClosedWhenUnset(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	t.Setenv("GOOGLE_API_KEY", "")
	if _, err := NewProviderBackend(ProviderSpec{
		ID:    "google/gemini-2.5-pro",
		Kind:  "gemini",
		Model: "gemini-2.5-pro",
	}); err == nil {
		t.Fatal("expected missing GEMINI_API_KEY and GOOGLE_API_KEY to fail closed")
	}

	t.Setenv("GOOGLE_API_KEY", "google-fallback-key")
	backend, err := NewProviderBackend(ProviderSpec{
		ID:    "google/gemini-2.5-pro",
		Kind:  "gemini",
		Model: "gemini-2.5-pro",
	})
	if err != nil {
		t.Fatalf("expected GOOGLE_API_KEY fallback to succeed: %v", err)
	}
	httpBackend, ok := backend.(*OpenAIHTTPBackend)
	if !ok {
		t.Fatalf("expected *OpenAIHTTPBackend, got %T", backend)
	}
	if httpBackend.baseURL != "https://generativelanguage.googleapis.com/v1beta/openai" || httpBackend.chatPath != "/chat/completions" {
		t.Fatalf("unexpected gemini endpoint: base=%q chatPath=%q", httpBackend.baseURL, httpBackend.chatPath)
	}
}

func TestOpenAIHTTPBackendNormalizesGeminiOpenAIBaseURL(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "gemini-secret")
	backend, err := NewProviderBackend(ProviderSpec{
		ID:        "google/gemini-2.5-flash",
		Kind:      "openai-compatible",
		BaseURL:   "https://generativelanguage.googleapis.com/v1beta/openai",
		Model:     "gemini-2.5-flash",
		APIKeyEnv: "GEMINI_API_KEY",
	})
	if err != nil {
		t.Fatal(err)
	}
	httpBackend := backend.(*OpenAIHTTPBackend)
	if httpBackend.chatPath != "/chat/completions" || httpBackend.embeddingsPath != "/embeddings" {
		t.Fatalf("got chatPath=%q embeddingsPath=%q, want /chat/completions and /embeddings", httpBackend.chatPath, httpBackend.embeddingsPath)
	}
}

func TestLoadProviderConfigSkipsMissingRemoteAPIKey(t *testing.T) {
	t.Setenv("XAI_API_KEY", "")
	cfgPath := filepath.Join(t.TempDir(), "providers.json")
	raw := `{"providers":[{"id":"spacexsi/grok-4.7","kind":"openai-compatible","base_url":"https://api.x.ai/v1","model":"grok-4.7","api_key_env":"XAI_API_KEY"},{"id":"local-http","kind":"openai-compatible","base_url":"http://127.0.0.1:9","model":"demo"}]}`
	if err := os.WriteFile(cfgPath, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	registry := NewProviderRegistry("evr-local", EchoEngine{})
	if err := LoadProviderConfig(cfgPath, registry); err != nil {
		t.Fatal(err)
	}
	if _, ok := registry.Get("spacexsi/grok-4.7"); ok {
		t.Fatal("missing-key Grok provider should be skipped")
	}
	if _, ok := registry.Get("local-http"); !ok {
		t.Fatal("local provider should still load when a remote key is missing")
	}
}

func TestLoadProviderConfigRejectsNegativeMemory(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "providers.json")
	raw := `{"providers":[{"id":"bad","kind":"command","command":"/bin/echo","memory_mb":-10}]}`
	if err := os.WriteFile(cfgPath, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
	registry := NewProviderRegistry("evr-local", EchoEngine{})
	if err := LoadProviderConfig(cfgPath, registry); err == nil {
		t.Fatal("expected negative memory_mb to fail validation")
	}
}

func TestCommandBackendDeniesOversizedModelAdmission(t *testing.T) {
	python, script := writeFakeWorker(t)
	registry := NewProviderRegistry("evr-local", EchoEngine{})
	registry.SetResidencyBudgetMB(100)
	oversized, err := NewCommandBackend(ProviderSpec{
		ID: "too-big", Kind: "command", Command: python,
		Args: []string{script}, Persistent: true, MemoryMB: 200,
	})
	if err != nil {
		t.Fatal(err)
	}
	oversized.registry = registry
	if err := registry.Register("too-big", "test", oversized); err != nil {
		t.Fatal(err)
	}
	_, err = oversized.Generate(context.Background(), []Message{{Role: "user", Content: "hi"}})
	if err == nil {
		t.Fatal("expected oversized model admission to be denied")
	}
	if !IsNonFallbackError(err) {
		t.Fatalf("expected NonFallbackError for budget denial, got %v", err)
	}
	if snap := registry.ResidencyStats(); snap.UsedMB != 0 || len(snap.ActiveWorkers) != 0 {
		t.Fatalf("expected zero resident workers after denied admission, got %+v", snap)
	}
}

func TestRequestSessionScopePrefersSessionHeaderOverAgentHeader(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	req.Header.Set("X-StarNet-Agent", "spark")
	req.Header.Set("X-EVR-Session", "spark_sess_fresh_123")
	if got := requestSessionScope(req); got != "spark_sess_fresh_123" {
		t.Fatalf("requestSessionScope = %q, want spark_sess_fresh_123", got)
	}
}
