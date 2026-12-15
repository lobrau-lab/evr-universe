package main

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"
)

type captureToolsBackend struct {
	lastTools json.RawMessage
}

func (b *captureToolsBackend) Generate(_ context.Context, _ []Message) (string, error) {
	return "ok", nil
}
func (b *captureToolsBackend) GenerateChat(_ context.Context, _ []Message, _ GenerateOptions, tools json.RawMessage) (ChatResult, error) {
	b.lastTools = append(json.RawMessage(nil), tools...)
	return ChatResult{Content: "ok"}, nil
}
func (b *captureToolsBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	return make([][]float32, len(inputs)), nil
}
func (b *captureToolsBackend) Snapshot() ([]byte, error) { return []byte("ok"), nil }
func (b *captureToolsBackend) Restore([]byte) error      { return nil }

func sampleToolSchemas(t *testing.T) json.RawMessage {
	t.Helper()
	tools := []map[string]any{
		{"type": "function", "function": map[string]any{"name": "read_file", "description": "Read a file from disk"}},
		{"type": "function", "function": map[string]any{"name": "write_file", "description": "Write contents to a file"}},
		{"type": "function", "function": map[string]any{"name": "run_shell", "description": "Execute a bash command in terminal"}},
		{"type": "function", "function": map[string]any{"name": "web_search", "description": "Search the web for latest news"}},
		{"type": "function", "function": map[string]any{"name": "send_email", "description": "Send an email message via gmail"}},
		{"type": "function", "function": map[string]any{"name": "vrchat_osc", "description": "Send OSC avatar parameters to VRChat"}},
		{"type": "function", "function": map[string]any{"name": "get_system_stats", "description": "Inspect CPU, RAM, and disk usage"}},
	}
	raw, err := json.Marshal(tools)
	if err != nil {
		t.Fatalf("marshal tools: %v", err)
	}
	return raw
}

func extractToolNames(t *testing.T, raw json.RawMessage) []string {
	t.Helper()
	if len(raw) == 0 {
		return nil
	}
	var items []openAITool
	if err := json.Unmarshal(raw, &items); err != nil {
		t.Fatalf("unmarshal pruned tools: %v", err)
	}
	names := make([]string, 0, len(items))
	for _, item := range items {
		names = append(names, item.Function.Name)
	}
	return names
}

func TestToolPrunerFiltersByPromptAndPreservesOrder(t *testing.T) {
	pruner := NewToolPrunerFromEnv(true)
	tools := sampleToolSchemas(t)

	// 1. Pure chat drops all tools.
	pruned, kept, total := pruner.Prune([]Message{{Role: "user", Content: "Explain what a mutex is"}}, tools)
	if total != 7 || kept != 0 || len(pruned) != 0 {
		t.Fatalf("pure chat: got kept=%d total=%d pruned=%s, want 0/7", kept, total, string(pruned))
	}

	// 2. Shell/build prompt keeps run_shell and drops unrelated tools (email, vrchat, web).
	pruned, kept, total = pruner.Prune([]Message{{Role: "user", Content: "Run a bash command to build the project"}}, tools)
	names := extractToolNames(t, pruned)
	if kept == 0 || kept >= total {
		t.Fatalf("expected pruned subset, got %d/%d (%v)", kept, total, names)
	}
	foundShell := false
	for _, n := range names {
		if n == "run_shell" {
			foundShell = true
		}
		if n == "vrchat_osc" || n == "send_email" {
			t.Fatalf("unexpected unrelated tool %q kept in %v", n, names)
		}
	}
	if !foundShell {
		t.Fatalf("expected run_shell in pruned tools, got %v", names)
	}

	// 3. Active tool-loop tool is always kept and original index order is preserved.
	pruned, _, _ = pruner.Prune([]Message{
		{Role: "user", Content: "Check my RAM usage"},
		{Role: "tool", Name: "read_file", Content: "ok"},
	}, tools)
	names = extractToolNames(t, pruned)
	if len(names) < 2 || names[0] != "read_file" || names[len(names)-1] != "get_system_stats" {
		t.Fatalf("expected original order [read_file ... get_system_stats], got %v", names)
	}
}

func TestRouterAppliesToolPruningAndBypassHeader(t *testing.T) {
	backend := &captureToolsBackend{}
	reg := NewProviderRegistry("local", backend)
	handler := NewRouterWithRegistry(reg, "test-token", nil, nil)
	tools := sampleToolSchemas(t)

	rec := doChat(t, handler, map[string]any{
		"model":    "local",
		"messages": []Message{{Role: "user", Content: "Explain what a mutex is"}},
		"tools":    json.RawMessage(tools),
	}, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("X-EVR-Tools-Pruned"); got != "0/7" {
		t.Fatalf("X-EVR-Tools-Pruned=%q want 0/7", got)
	}
	if len(backend.lastTools) != 0 {
		t.Fatalf("expected 0 tools sent to backend, got %s", string(backend.lastTools))
	}

	// Bypass header preserves all 7 tools.
	rec = doChat(t, handler, map[string]any{
		"model":    "local",
		"messages": []Message{{Role: "user", Content: "Explain what a mutex is"}},
		"tools":    json.RawMessage(tools),
	}, map[string]string{"X-EVR-Tool-Pruning": "bypass"})
	if rec.Code != http.StatusOK {
		t.Fatalf("bypass status=%d body=%s", rec.Code, rec.Body.String())
	}
	if len(extractToolNames(t, backend.lastTools)) != 7 {
		t.Fatalf("expected all 7 tools on bypass, got %d", len(extractToolNames(t, backend.lastTools)))
	}
}
