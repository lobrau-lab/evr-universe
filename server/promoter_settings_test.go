package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

type promoterStubBackend struct {
	reply string
}

func (s promoterStubBackend) Generate(_ context.Context, _ []Message) (string, error) {
	return s.reply, nil
}
func (s promoterStubBackend) Embed(_ context.Context, _ []string) ([][]float32, error) {
	return nil, nil
}
func (s promoterStubBackend) Snapshot() ([]byte, error) { return nil, nil }
func (s promoterStubBackend) Restore([]byte) error      { return nil }

func TestCacheToRulePromoterAndSettingsEndpoint(t *testing.T) {
	tmp := t.TempDir()
	promotedPath := filepath.Join(tmp, "promoted_rules.json")
	t.Setenv("EVR_PROMOTED_RULES_FILE", promotedPath)
	t.Setenv("EVR_CACHE_PROMOTE_HITS", "2")

	reg := NewProviderRegistry("stub", promoterStubBackend{reply: "LTX-2 renders at 50fps and masters at -14 LUFS."})
	cache := NewResponseCache(true, 32, 5*time.Minute, true)
	cache.SetPromoteHits(2)
	router := NewRouterWithTelemetry(reg, "test-tok", nil, nil, cache, nil)

	authed := func(method, target string, body string) *httptest.ResponseRecorder {
		var r *http.Request
		if body != "" {
			r = httptest.NewRequest(method, target, bytes.NewBufferString(body))
		} else {
			r = httptest.NewRequest(method, target, nil)
		}
		r.Header.Set("Authorization", "Bearer test-tok")
		w := httptest.NewRecorder()
		router.ServeHTTP(w, r)
		return w
	}

	// 1. Verify GET /v1/settings and POST /v1/settings
	rec := authed(http.MethodGet, "/v1/settings", "")
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/settings expected 200, got %d", rec.Code)
	}

	patchBody := `{"residency_budget_mb":20480,"cache_ttl_seconds":1800,"cache_promote_hits":2}`
	rec = authed(http.MethodPost, "/v1/settings", patchBody)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /v1/settings expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	var settings map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &settings); err != nil {
		t.Fatalf("decode settings: %v", err)
	}
	if int(settings["residency_budget_mb"].(float64)) != 20480 {
		t.Fatalf("expected residency_budget_mb=20480, got %v", settings["residency_budget_mb"])
	}
	if int(settings["cache_ttl_seconds"].(float64)) != 1800 {
		t.Fatalf("expected cache_ttl_seconds=1800, got %v", settings["cache_ttl_seconds"])
	}

	// 2. Reject out-of-bounds residency_budget_mb
	badRec := authed(http.MethodPost, "/v1/settings", `{"residency_budget_mb":999999}`)
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on out-of-bounds budget, got %d", badRec.Code)
	}

	// 3. Cache-to-Rule promotion: 1st call misses -> caches; 2nd hits (count=1); 3rd hits (count=2 -> promotes!); 4th hits FastPath!
	chatPayload := `{"model":"stub","temperature":0,"messages":[{"role":"user","content":"what are my locked studio audio specs"}]}`
	for i := 1; i <= 4; i++ {
		w := authed(http.MethodPost, "/v1/chat/completions", chatPayload)
		if w.Code != http.StatusOK {
			t.Fatalf("turn %d expected 200, got %d: %s", i, w.Code, w.Body.String())
		}
		if i == 3 && w.Header().Get("X-EVR-Promoted-Rule") != "1" {
			t.Fatalf("turn 3 expected X-EVR-Promoted-Rule=1, got %q", w.Header().Get("X-EVR-Promoted-Rule"))
		}
		if i == 4 && w.Header().Get("X-EVR-FastPath") != "promoted_rule" {
			t.Fatalf("turn 4 expected X-EVR-FastPath=promoted_rule, got %q", w.Header().Get("X-EVR-FastPath"))
		}
	}

	// 4. Verify promoted rule persisted atomically to disk
	data, err := os.ReadFile(promotedPath)
	if err != nil {
		t.Fatalf("expected promoted rules persisted at %s: %v", promotedPath, err)
	}
	if !bytes.Contains(data, []byte("what are my locked studio audio specs")) {
		t.Fatalf("promoted rule missing from %s: %s", promotedPath, string(data))
	}
}
