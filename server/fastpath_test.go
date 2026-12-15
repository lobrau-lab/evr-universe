package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

type atomicCountingBackend struct {
	calls atomic.Int64
	reply string
}

func (b *atomicCountingBackend) Generate(_ context.Context, _ []Message) (string, error) {
	b.calls.Add(1)
	return b.reply, nil
}
func (b *atomicCountingBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	out := make([][]float32, len(inputs))
	for i := range inputs {
		out[i] = []float32{0.1}
	}
	return out, nil
}
func (b *atomicCountingBackend) Snapshot() ([]byte, error) { return []byte("ok"), nil }
func (b *atomicCountingBackend) Restore([]byte) error      { return nil }

func doChat(t *testing.T, handler http.Handler, body map[string]any, headers map[string]string) *httptest.ResponseRecorder {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(raw))
	req.Header.Set("Authorization", "Bearer test-token")
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

func TestFastPathInterceptsZeroComputeIntents(t *testing.T) {
	primary := &atomicCountingBackend{reply: "from-llm"}
	secondary := &atomicCountingBackend{reply: "from-secondary"}
	reg := NewProviderRegistry("primary", primary)
	if err := reg.Register("secondary", "secondary", secondary); err != nil {
		t.Fatalf("register secondary: %v", err)
	}
	handler := NewRouterWithRegistry(reg, "test-token", nil, nil)

	cases := []struct {
		prompt     string
		wantRule   string
		wantSubstr string
	}{
		{"/status", "slash_stats", "Default model: primary"},
		{"/models", "slash_models", "secondary"},
		{"/model secondary", "slash_model", "Default model switched to secondary"},
		{"/help", "slash_help", "/status"},
		{"what time is it?", "time", "It is "},
		{"what is today's date?", "date", "Today is "},
		{"evr default port", "locked_fact", "127.0.0.1:8080"},
		{"what is (15 * 4) + 7?", "math", "67"},
		{"2^10", "math", "1024"},
	}

	for _, tc := range cases {
		rec := doChat(t, handler, map[string]any{
			"model":    "primary",
			"messages": []Message{{Role: "user", Content: tc.prompt}},
		}, nil)
		if rec.Code != http.StatusOK {
			t.Fatalf("prompt %q: status=%d body=%s", tc.prompt, rec.Code, rec.Body.String())
		}
		if got := rec.Header().Get("X-EVR-FastPath"); got != tc.wantRule {
			t.Fatalf("prompt %q: X-EVR-FastPath=%q want %q", tc.prompt, got, tc.wantRule)
		}
		if !strings.Contains(rec.Body.String(), tc.wantSubstr) {
			t.Fatalf("prompt %q: body %q missing %q", tc.prompt, rec.Body.String(), tc.wantSubstr)
		}
	}

	if got := primary.calls.Load(); got != 0 {
		t.Fatalf("expected 0 backend calls for fastpath intents, got %d", got)
	}
	if reg.DefaultID() != "secondary" {
		t.Fatalf("expected /model command to switch default to secondary, got %q", reg.DefaultID())
	}

	// Bypass header must forward to LLM.
	rec := doChat(t, handler, map[string]any{
		"model":    "primary",
		"messages": []Message{{Role: "user", Content: "2 + 2"}},
	}, map[string]string{"X-EVR-FastPath": "bypass"})
	if rec.Code != http.StatusOK {
		t.Fatalf("bypass status=%d body=%s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-EVR-FastPath") != "" {
		t.Fatalf("expected empty X-EVR-FastPath on bypass, got %q", rec.Header().Get("X-EVR-FastPath"))
	}
	if primary.calls.Load() != 1 {
		t.Fatalf("expected 1 backend call after bypass, got %d", primary.calls.Load())
	}

	// Division by zero and general prompts must fall through to LLM.
	rec = doChat(t, handler, map[string]any{
		"model":    "primary",
		"messages": []Message{{Role: "user", Content: "10 / 0"}},
	}, nil)
	if rec.Code != http.StatusOK || primary.calls.Load() != 2 {
		t.Fatalf("expected division by zero to fall through to LLM, status=%d calls=%d", rec.Code, primary.calls.Load())
	}

	// Mid-tool-loop turns must never be intercepted.
	rec = doChat(t, handler, map[string]any{
		"model": "primary",
		"messages": []Message{
			{Role: "user", Content: "2 + 2"},
			{Role: "tool", Name: "calc", Content: "4"},
		},
	}, nil)
	if rec.Code != http.StatusOK || primary.calls.Load() != 3 {
		t.Fatalf("expected mid-tool-loop turn to hit LLM, status=%d calls=%d", rec.Code, primary.calls.Load())
	}
}
