package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type failingToolBackend struct {
	err          error
	reply        string
	cachedTokens int
}

func (b *failingToolBackend) Generate(_ context.Context, _ []Message) (string, error) {
	if b.err != nil {
		return "", b.err
	}
	return b.reply, nil
}
func (b *failingToolBackend) GenerateChat(_ context.Context, _ []Message, _ GenerateOptions, _ json.RawMessage) (ChatResult, error) {
	if b.err != nil {
		return ChatResult{}, b.err
	}
	return ChatResult{
		Content:          b.reply,
		PromptTokens:     120,
		CompletionTokens: 20,
		CachedTokens:     b.cachedTokens,
	}, nil
}
func (b *failingToolBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	return make([][]float32, len(inputs)), nil
}
func (b *failingToolBackend) Snapshot() ([]byte, error) { return nil, errors.New("unsupported") }
func (b *failingToolBackend) Restore([]byte) error      { return errors.New("unsupported") }

func TestHeavyMemoryGuardSerializesHeavyModels(t *testing.T) {
	reg := NewProviderRegistry("builtin", &atomicCountingBackend{reply: "ok"})
	reg.SetHeavyThresholdMB(10240)

	heavyA, _ := NewCommandBackend(ProviderSpec{ID: "heavy-a", Command: "true", MemoryMB: 22494})
	heavyB, _ := NewCommandBackend(ProviderSpec{ID: "heavy-b", Command: "true", MemoryMB: 15106})
	light, _ := NewCommandBackend(ProviderSpec{ID: "light", Command: "true", MemoryMB: 3969})
	_ = reg.Register("heavy-a", "heavy-a", heavyA)
	_ = reg.Register("heavy-b", "heavy-b", heavyB)
	_ = reg.Register("light", "light", light)

	var activeHeavy atomic.Int32
	var maxOverlap atomic.Int32
	var wg sync.WaitGroup
	for _, id := range []string{"heavy-a", "heavy-b"} {
		id := id
		wg.Add(1)
		go func() {
			defer wg.Done()
			release, err := reg.AcquireMemoryGuard(context.Background(), id)
			if err != nil {
				t.Errorf("acquire %s: %v", id, err)
				return
			}
			cur := activeHeavy.Add(1)
			for {
				prev := maxOverlap.Load()
				if cur <= prev || maxOverlap.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(40 * time.Millisecond)
			activeHeavy.Add(-1)
			release()
		}()
	}
	// Light model should acquire immediately without blocking on heavy models.
	lightRelease, err := reg.AcquireMemoryGuard(context.Background(), "light")
	if err != nil {
		t.Fatalf("acquire light: %v", err)
	}
	lightRelease()
	wg.Wait()

	if maxOverlap.Load() != 1 {
		t.Fatalf("expected heavy models to be serialized (maxOverlap=1), got %d", maxOverlap.Load())
	}
}

func TestRouterAutoFallbackHealthCooldownAndCachedTokens(t *testing.T) {
	down := &failingToolBackend{err: errors.New("worker crashed")}
	backup := &failingToolBackend{reply: "recovered-answer", cachedTokens: 96}

	reg := NewProviderRegistry("primary-down", down)
	if err := reg.Register("backup-healthy", "backup-healthy", backup); err != nil {
		t.Fatalf("register backup: %v", err)
	}
	handler := NewRouterWithRegistry(reg, "test-token", nil, nil)

	rec := doChat(t, handler, map[string]any{
		"model":    "primary-down",
		"messages": []Message{{Role: "user", Content: "Summarize the latest build"}},
	}, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected fallback 200, got %d body=%s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-EVR-Fallback-From") != "primary-down" || rec.Header().Get("X-EVR-Fallback-To") != "backup-healthy" {
		t.Fatalf("missing fallback headers: from=%q to=%q", rec.Header().Get("X-EVR-Fallback-From"), rec.Header().Get("X-EVR-Fallback-To"))
	}
	if rec.Header().Get("X-EVR-Cached-Tokens") != "96" {
		t.Fatalf("expected X-EVR-Cached-Tokens=96, got %q", rec.Header().Get("X-EVR-Cached-Tokens"))
	}

	var payload struct {
		Model   string `json:"model"`
		Choices []struct {
			Message Message `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens        int `json:"prompt_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if payload.Model != "backup-healthy" || payload.Choices[0].Message.Content != "recovered-answer" {
		t.Fatalf("unexpected fallback payload: %+v", payload)
	}
	if payload.Usage.PromptTokensDetails.CachedTokens != 96 {
		t.Fatalf("expected cached_tokens=96 in usage, got %+v", payload.Usage)
	}

	// Second failure marks primary-down degraded in cooldown.
	reg.RecordFailure("primary-down")
	if reg.IsHealthy("primary-down") {
		t.Fatalf("expected primary-down to be degraded after 2 consecutive failures")
	}

	// /v1/stats reports residency, fastpath, and tool_pruning sections.
	statsReq := httptest.NewRequest(http.MethodGet, "/v1/stats", nil)
	statsReq.Header.Set("Authorization", "Bearer test-token")
	statsRec := httptest.NewRecorder()
	handler.ServeHTTP(statsRec, statsReq)
	if statsRec.Code != http.StatusOK {
		t.Fatalf("stats status=%d", statsRec.Code)
	}
	var stats map[string]any
	if err := json.Unmarshal(statsRec.Body.Bytes(), &stats); err != nil {
		t.Fatalf("decode stats: %v", err)
	}
	for _, key := range []string{"cache", "telemetry", "fastpath", "tool_pruning", "residency"} {
		if _, ok := stats[key]; !ok {
			t.Fatalf("stats response missing %q: %v", key, stats)
		}
	}
}
