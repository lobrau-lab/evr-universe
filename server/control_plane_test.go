package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"
)

type cpStubBackend struct{ reply string }

func (s *cpStubBackend) Generate(_ context.Context, _ []Message) (string, error) {
	return s.reply, nil
}
func (s *cpStubBackend) Embed(_ context.Context, _ []string) ([][]float32, error) { return nil, nil }
func (s *cpStubBackend) Snapshot() ([]byte, error)                               { return nil, nil }
func (s *cpStubBackend) Restore([]byte) error                                    { return nil }

func TestControlPlaneEndpoints(t *testing.T) {
	t.Setenv("EVR_CONTROL_CONFIG", filepath.Join(t.TempDir(), "control_config.json"))
	reg := NewProviderRegistry("test-model", &cpStubBackend{reply: "ok"})
	router := NewRouterWithRegistry(reg, "test-secret", nil, nil)

	do := func(method, path string, body any) *httptest.ResponseRecorder {
		var rdr *bytes.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			rdr = bytes.NewReader(b)
		} else {
			rdr = bytes.NewReader(nil)
		}
		req := httptest.NewRequest(method, path, rdr)
		req.Header.Set("Authorization", "Bearer test-secret")
		req.Header.Set("X-EVR-Agent", "nova-swift")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// 1. Run one chat completion to populate 1-minute window & usage history.
	chatRec := do(http.MethodPost, "/v1/chat/completions", map[string]any{
		"model":    "test-model",
		"messages": []map[string]string{{"role": "user", "content": "hello"}},
	})
	if chatRec.Code != http.StatusOK {
		t.Fatalf("chat status=%d body=%s", chatRec.Code, chatRec.Body.String())
	}

	// 2. Verify /v1/telemetry/window returns 60s rolling stats with Swift language tracked.
	winRec := do(http.MethodGet, "/v1/telemetry/window?window=60s", nil)
	if winRec.Code != http.StatusOK {
		t.Fatalf("window status=%d body=%s", winRec.Code, winRec.Body.String())
	}
	var win WindowStatsSnapshot
	if err := json.Unmarshal(winRec.Body.Bytes(), &win); err != nil {
		t.Fatalf("decode window: %v", err)
	}
	if win.WindowSeconds != 60 || win.Requests < 1 || win.LanguagesInUse["Swift (NOVA)"] < 1 {
		t.Fatalf("unexpected window stats: %+v", win)
	}

	// 3. Verify /v1/telemetry/usage returns usage record.
	usageRec := do(http.MethodGet, "/v1/telemetry/usage?limit=10", nil)
	if usageRec.Code != http.StatusOK {
		t.Fatalf("usage status=%d", usageRec.Code)
	}

	// 4. Verify /v1/control/config GET and POST persist changes & redact secrets.
	patchRec := do(http.MethodPost, "/v1/control/config", map[string]any{
		"connect_alias_ip": "10.0.0.42",
		"cache_location":   "/Users/tk/projects/EVRcache",
		"log_level":        "debug",
		"hf_token":         "hf_secret_123456",
		"pinned_models":    []string{"test-model"},
	})
	if patchRec.Code != http.StatusOK {
		t.Fatalf("config POST status=%d body=%s", patchRec.Code, patchRec.Body.String())
	}
	var cfg map[string]any
	if err := json.Unmarshal(patchRec.Body.Bytes(), &cfg); err != nil {
		t.Fatalf("decode config: %v", err)
	}
	if cfg["connect_alias_ip"] != "10.0.0.42" || cfg["hf_token_set"] != true || cfg["hf_token"] != nil {
		t.Fatalf("unexpected redacted config: %+v", cfg)
	}

	// 5. Verify /v1/logs, /v1/benchmarks/run, and /v1/about.
	if rec := do(http.MethodGet, "/v1/logs?level=info", nil); rec.Code != http.StatusOK {
		t.Fatalf("logs status=%d", rec.Code)
	}
	benchRec := do(http.MethodPost, "/v1/benchmarks/run", map[string]any{"suite": "all"})
	if benchRec.Code != http.StatusOK {
		t.Fatalf("bench status=%d body=%s", benchRec.Code, benchRec.Body.String())
	}
	var bench BenchmarkReport
	if err := json.Unmarshal(benchRec.Body.Bytes(), &bench); err != nil || bench.Passed < 4 {
		t.Fatalf("unexpected benchmark report: %+v err=%v", bench, err)
	}
	if rec := do(http.MethodGet, "/v1/about", nil); rec.Code != http.StatusOK {
		t.Fatalf("about status=%d", rec.Code)
	}
	_ = time.Second
}
