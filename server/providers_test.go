package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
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
