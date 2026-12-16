package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type stubToolBackend struct {
	calls        int
	lastSession  string
	replyContent string
	replyTools   json.RawMessage
}

func (s *stubToolBackend) Generate(_ context.Context, _ []Message) (string, error) {
	s.calls++
	return s.replyContent, nil
}

func (s *stubToolBackend) GenerateChat(ctx context.Context, _ []Message, _ GenerateOptions, _ json.RawMessage) (ChatResult, error) {
	s.calls++
	s.lastSession = sessionIDFromContext(ctx)
	return ChatResult{
		Content:          s.replyContent,
		ToolCalls:        s.replyTools,
		PromptTokens:     42,
		CompletionTokens: 7,
		CachedTokens:     30,
	}, nil
}

func (s *stubToolBackend) Embed(_ context.Context, _ []string) ([][]float32, error) {
	return nil, nil
}
func (s *stubToolBackend) Snapshot() ([]byte, error) { return nil, nil }
func (s *stubToolBackend) Restore([]byte) error      { return nil }

func TestOllamaLoopbackAuthRejectsSpoofedHostHeader(t *testing.T) {
	reg := NewProviderRegistry("evr-qwen:3.5", &stubToolBackend{replyContent: "ok"})
	h := NewRouterWithTelemetry(reg, "secret-token", nil, nil, NewResponseCache(true, 16, time.Minute, false), nil)

	// Spoofed Host header from non-loopback peer MUST be rejected.
	req := httptest.NewRequest(http.MethodGet, "/api/tags", nil)
	req.Host = "127.0.0.1:11434"
	req.RemoteAddr = "198.51.100.10:55555"
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 for spoofed Host from remote peer, got %d", rec.Code)
	}

	// Genuine loopback TCP peer succeeds.
	req2 := httptest.NewRequest(http.MethodGet, "/api/tags", nil)
	req2.RemoteAddr = "127.0.0.1:54321"
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("expected 200 for loopback peer, got %d: %s", rec2.Code, rec2.Body.String())
	}
	if !strings.Contains(rec2.Body.String(), "evr-qwen:3.5") {
		t.Fatalf("expected model in /api/tags, got %s", rec2.Body.String())
	}
}

func TestOllamaShowChatToolCallsAndContextGuard(t *testing.T) {
	stub := &stubToolBackend{
		replyTools: json.RawMessage(`[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"README.md\"}"}}]`),
	}
	reg := NewProviderRegistry("evr-qwen:3.5", stub)
	cache := NewResponseCache(true, 16, time.Minute, false)
	h := NewRouterWithTelemetry(reg, "tok", nil, nil, cache, nil)

	// /api/show returns 262144 context_length and tools capability.
	showReq := httptest.NewRequest(http.MethodPost, "/api/show", strings.NewReader(`{"model":"evr-qwen:3.5"}`))
	showReq.RemoteAddr = "127.0.0.1:50000"
	showRec := httptest.NewRecorder()
	h.ServeHTTP(showRec, showReq)
	if showRec.Code != http.StatusOK {
		t.Fatalf("/api/show status=%d body=%s", showRec.Code, showRec.Body.String())
	}
	var showBody map[string]any
	if err := json.Unmarshal(showRec.Body.Bytes(), &showBody); err != nil {
		t.Fatalf("decode /api/show: %v", err)
	}
	info, _ := showBody["model_info"].(map[string]any)
	if info["qwen3.context_length"] != float64(262144) {
		t.Fatalf("expected qwen3.context_length=262144, got %#v", info)
	}

	// /api/chat translates OpenAI string tool arguments into Ollama object map in NDJSON.
	chatBody := `{"model":"evr-qwen:3.5","messages":[{"role":"user","content":"read README.md"}],"tools":[{"type":"function","function":{"name":"read_file"}}],"stream":true,"options":{"temperature":0.1}}`
	chatReq := httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(chatBody))
	chatReq.RemoteAddr = "127.0.0.1:50001"
	chatReq.Header.Set("X-StarNet-Agent", "agent-alpha")
	chatRec := httptest.NewRecorder()
	h.ServeHTTP(chatRec, chatReq)
	if chatRec.Code != http.StatusOK {
		t.Fatalf("/api/chat status=%d body=%s", chatRec.Code, chatRec.Body.String())
	}
	if stub.lastSession != "agent-alpha" {
		t.Fatalf("expected session_id=agent-alpha, got %q", stub.lastSession)
	}
	lines := strings.Split(strings.TrimSpace(chatRec.Body.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 NDJSON lines, got %d: %s", len(lines), chatRec.Body.String())
	}
	if !strings.Contains(lines[0], `"arguments":{"path":"README.md"}`) {
		t.Fatalf("expected Ollama object tool arguments, got %s", lines[0])
	}

	// exceed_context_size guard when num_ctx is smaller than prompt.
	overReq := httptest.NewRequest(http.MethodPost, "/api/chat", bytes.NewBufferString(`{"model":"evr-qwen:3.5","messages":[{"role":"user","content":"`+strings.Repeat("word ", 50)+`"}],"options":{"num_ctx":10}}`))
	overReq.RemoteAddr = "127.0.0.1:50002"
	overRec := httptest.NewRecorder()
	h.ServeHTTP(overRec, overReq)
	if overRec.Code != http.StatusBadRequest || !strings.Contains(overRec.Body.String(), "exceed_context_size") {
		t.Fatalf("expected 400 exceed_context_size, got %d: %s", overRec.Code, overRec.Body.String())
	}
}

func TestStarNetCacheScopeStatelessAndPersistence(t *testing.T) {
	path := filepath.Join(t.TempDir(), "responses.json")
	c := NewResponseCache(true, 16, time.Minute, false)
	c.SetPersistPath(path)

	temp := 0.1
	req := chatRequest{
		Model:       "evr-qwen:3.5",
		Messages:    []Message{{Role: "user", Content: "hello"}},
		Temperature: &temp,
	}
	if !c.Eligible(req) {
		t.Fatal("expected deterministic stateless request to be cache-eligible")
	}

	// Stateful tool-loop turn must NOT be cached.
	toolReq := req
	toolReq.Messages = []Message{{Role: "user", Content: "hi"}, {Role: "tool", Content: `{"ok":true}`}}
	if c.Eligible(toolReq) {
		t.Fatal("expected stateful tool-loop turn to bypass cache")
	}

	kA := c.Key("agent-a", req.Model, req)
	kB := c.Key("agent-b", req.Model, req)
	if kA == kB {
		t.Fatal("expected distinct cache keys across agent scopes")
	}
	c.Set(kA, req.Model, ChatResult{Content: "cached-alpha"})

	// Reload into a fresh cache instance and verify disk persistence.
	c2 := NewResponseCache(true, 16, time.Minute, false)
	c2.SetPersistPath(path)
	got, ok := c2.Get(kA)
	if !ok || got.Content != "cached-alpha" {
		t.Fatalf("expected persisted cache hit, got ok=%v content=%q", ok, got.Content)
	}
}
