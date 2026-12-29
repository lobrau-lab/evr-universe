package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestGrokResponsesBackendUsesResponsesAPIAndPromptCache(t *testing.T) {
	var gotPath, gotCache, gotConv, gotAuth string
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		gotPath = req.URL.Path
		gotCache = ""
		gotConv = req.Header.Get("x-grok-conv-id")
		gotAuth = req.Header.Get("Authorization")
		if err := json.NewDecoder(req.Body).Decode(&gotBody); err != nil {
			t.Fatal(err)
		}
		if key, ok := gotBody["prompt_cache_key"].(string); ok {
			gotCache = key
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "resp_1",
			"status": "completed",
			"output": []any{map[string]any{
				"type":    "message",
				"content": []any{map[string]any{"type": "output_text", "text": "cached hello"}},
			}},
			"usage": map[string]any{
				"input_tokens":         12,
				"output_tokens":        3,
				"input_tokens_details": map[string]any{"cached_tokens": 8},
			},
		})
	}))
	defer server.Close()

	backend, err := NewGrokResponsesBackend(ProviderSpec{
		ID: "spacexsi/grok-4.7", BaseURL: server.URL + "/v1", Model: "grok-4.7", APIKey: "secret",
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx := withSessionID(context.Background(), "sess-1")
	res, err := backend.GenerateChat(ctx, []Message{{Role: "user", Content: "hello"}}, GenerateOptions{MaxTokens: 128000, Temperature: 0.2, TopP: 0.9}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if gotPath != "/v1/responses" {
		t.Fatalf("path=%q, want /v1/responses", gotPath)
	}
	if gotAuth != "Bearer secret" {
		t.Fatalf("auth=%q", gotAuth)
	}
	if gotCache != "sess-1:grok-4.7" || gotConv != "sess-1:grok-4.7" {
		t.Fatalf("cache key=%q conv=%q", gotCache, gotConv)
	}
	if gotBody["max_output_tokens"] != float64(128000) {
		t.Fatalf("max_output_tokens=%v", gotBody["max_output_tokens"])
	}
	reasoning, _ := gotBody["reasoning"].(map[string]any)
	if reasoning["effort"] != "xhigh" {
		t.Fatalf("reasoning=%v", gotBody["reasoning"])
	}
	if res.Content != "cached hello" || res.CachedTokens != 8 {
		t.Fatalf("result=%+v", res)
	}
}

func TestGrokSessionCacheSendsPreviousResponseIDOnContinuation(t *testing.T) {
	var bodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		bodies = append(bodies, body)
		id := "resp_1"
		text := "first"
		if len(bodies) == 2 {
			id = "resp_2"
			text = "second"
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     id,
			"status": "completed",
			"output": []any{map[string]any{
				"type":    "message",
				"content": []any{map[string]any{"type": "output_text", "text": text}},
			}},
		})
	}))
	defer server.Close()

	backend, err := NewGrokResponsesBackend(ProviderSpec{
		ID: "spacexsi/grok-4.7", BaseURL: server.URL, Model: "grok-4.7", APIKey: "secret",
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx := withSessionID(context.Background(), "sess-2")
	first := []Message{{Role: "user", Content: "one"}}
	if _, err := backend.GenerateChat(ctx, first, GenerateOptions{Temperature: -1}, nil); err != nil {
		t.Fatal(err)
	}
	second := []Message{
		{Role: "user", Content: "one"},
		{Role: "assistant", Content: "first"},
		{Role: "user", Content: "two"},
	}
	res, err := backend.GenerateChat(ctx, second, GenerateOptions{Temperature: -1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Content != "second" {
		t.Fatalf("content=%q", res.Content)
	}
	if len(bodies) != 2 {
		t.Fatalf("requests=%d", len(bodies))
	}
	if bodies[1]["previous_response_id"] != "resp_1" {
		t.Fatalf("previous_response_id=%v", bodies[1]["previous_response_id"])
	}
	input, _ := bodies[1]["input"].([]any)
	if len(input) != 1 {
		t.Fatalf("continuation input=%v, want only the new user turn", bodies[1]["input"])
	}
}

func TestGrokResponsesBackendConvertsToolsAndStreamsText(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
			t.Fatal(err)
		}
		tools, _ := body["tools"].([]any)
		if len(tools) != 1 {
			t.Fatalf("tools=%v", body["tools"])
		}
		tool, _ := tools[0].(map[string]any)
		if tool["name"] != "get_temperature" || tool["type"] != "function" {
			t.Fatalf("converted tool=%v", tool)
		}
		if _, nested := tool["function"]; nested {
			t.Fatalf("tool still used Chat Completions shape: %v", tool)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: response.output_text.delta\n")
		_, _ = io.WriteString(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n\n")
		_, _ = io.WriteString(w, "event: response.completed\n")
		_, _ = io.WriteString(w, "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_stream\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_temperature\",\"arguments\":\"{\\\"location\\\":\\\"SF\\\"}\"}],\"usage\":{\"input_tokens\":4,\"output_tokens\":2,\"input_tokens_details\":{\"cached_tokens\":1}}}}\n\n")
	}))
	defer server.Close()

	backend, err := NewGrokResponsesBackend(ProviderSpec{
		ID: "spacexsi/grok-4.7", BaseURL: server.URL, Model: "grok-4.7", APIKey: "secret",
	})
	if err != nil {
		t.Fatal(err)
	}
	tools := json.RawMessage(`[{"type":"function","function":{"name":"get_temperature","description":"temp","parameters":{"type":"object"}}}]`)
	var deltas []string
	res, err := backend.GenerateChatStream(withSessionID(context.Background(), "sess-3"), []Message{{Role: "user", Content: "temp?"}}, GenerateOptions{Temperature: -1}, tools, func(ch StreamChunk) error {
		if ch.DeltaContent != "" {
			deltas = append(deltas, ch.DeltaContent)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(deltas, "") != "Hi" {
		t.Fatalf("deltas=%v", deltas)
	}
	if !hasToolCalls(res.ToolCalls) || !strings.Contains(string(res.ToolCalls), "get_temperature") {
		t.Fatalf("tool calls=%s", res.ToolCalls)
	}
}

func TestGrokChatAllows128kMaxTokens(t *testing.T) {
	registry := NewProviderRegistry("evr-local", EchoEngine{})
	if err := registry.Register("spacexsi/grok-4.7", "spacexsi", EchoEngine{}); err != nil {
		t.Fatal(err)
	}
	handler := NewRouterWithRegistry(registry, "test-secret", nil, nil)
	local := testRequest(t, handler, http.MethodPost, "/v1/chat/completions",
		`{"model":"evr-local","max_tokens":20000,"messages":[{"role":"user","content":"hello"}]}`, true)
	if local.Code != http.StatusBadRequest {
		t.Fatalf("local max_tokens status=%d, want 400", local.Code)
	}
	grok := testRequest(t, handler, http.MethodPost, "/v1/chat/completions",
		`{"model":"spacexsi/grok-4.7","max_tokens":128000,"messages":[{"role":"user","content":"hello"}]}`, true)
	if grok.Code != http.StatusOK {
		t.Fatalf("grok max_tokens status=%d body=%s", grok.Code, grok.Body.String())
	}
}

func TestNewProviderBackendSelectsGrokResponses(t *testing.T) {
	t.Setenv("XAI_API_KEY", "env-secret")
	backend, err := NewProviderBackend(ProviderSpec{
		ID: "spacexsi/grok-4.7", Kind: "openai-compatible", BaseURL: "https://api.x.ai/v1", Model: "grok-4.7", APIKeyEnv: "XAI_API_KEY",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := backend.(*GrokResponsesBackend); !ok {
		t.Fatalf("got %T, want *GrokResponsesBackend", backend)
	}
}
