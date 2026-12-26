package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestParseIOGPUWiredLimitMB(t *testing.T) {
	if v, ok := parseIOGPUWiredLimitMB(""); v != nil || ok {
		t.Fatalf("empty: got (%v, %v), want (nil, false)", v, ok)
	}
	if v, ok := parseIOGPUWiredLimitMB("invalid"); v != nil || ok {
		t.Fatalf("invalid: got (%v, %v), want (nil, false)", v, ok)
	}
	if v, ok := parseIOGPUWiredLimitMB("0\n"); v == nil || *v != 0 || ok {
		t.Fatalf("zero: got (%v, %v), want (&0, false)", v, ok)
	}
	if v, ok := parseIOGPUWiredLimitMB("24576\n"); v == nil || *v != 24576 || !ok {
		t.Fatalf("positive: got (%v, %v), want (&24576, true)", v, ok)
	}
}

type umaDummyBackend struct{}

func (b *umaDummyBackend) Generate(context.Context, []Message) (string, error) {
	return "ok", nil
}
func (b *umaDummyBackend) Embed(context.Context, []string) ([][]float32, error) {
	return nil, nil
}
func (b *umaDummyBackend) Snapshot() ([]byte, error) { return nil, nil }
func (b *umaDummyBackend) Restore([]byte) error      { return nil }

func TestResidencySnapshotIncludesWiredLimitField(t *testing.T) {
	reg := NewProviderRegistry("m1", &umaDummyBackend{})
	snap := reg.ResidencyStats()
	raw, err := json.Marshal(snap)
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	if !strings.Contains(s, `"iogpu_wired_limit_mb":`) {
		t.Fatalf("expected explicit iogpu_wired_limit_mb field in JSON: %s", s)
	}
	if !strings.Contains(s, `"iogpu_wired_limit_reliable":`) {
		t.Fatalf("expected iogpu_wired_limit_reliable field in JSON: %s", s)
	}
}

type umaPressureBackend struct {
	umaDummyBackend
}

func (b *umaPressureBackend) Generate(context.Context, []Message) (string, error) {
	return "", NewNonFallbackError(&UMAPressureError{Message: "UMA memory budget exceeded during pre_generation: active+cache 26000.0 MB > budget 24576 MB"})
}

func TestRouterReturns503OnUMAPressure(t *testing.T) {
	reg := NewProviderRegistry("pressure", &umaPressureBackend{})
	reg.Register("fallback", "fb", &umaDummyBackend{})
	h := NewRouterWithRegistry(reg, "tok-secret-123456789012345678901234", nil, nil)

	body := `{"model":"pressure","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
	req.Header.Set("Authorization", "Bearer tok-secret-123456789012345678901234")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503; body=%s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"uma_memory_pressure"`) {
		t.Fatalf("expected code uma_memory_pressure in body=%s", rec.Body.String())
	}
	if rec.Header().Get("X-EVR-Fallback-To") != "" {
		t.Fatalf("expected no fallback on UMA pressure, got fallback=%q", rec.Header().Get("X-EVR-Fallback-To"))
	}
}

func TestUMAGuardActiveSlotProtectionAndEvictionCycles(t *testing.T) {
	reg := NewProviderRegistry("base", nil)
	reg.SetResidencyBudgetMB(1000)

	// Busy model cannot be evicted.
	if err := reg.AdmitResident("busy", 700, func() bool { return false }); err != nil {
		t.Fatalf("admit busy: %v", err)
	}
	if err := reg.AdmitResident("too-big-next", 500, func() bool { return true }); err == nil || !IsUMAPressureError(err) {
		t.Fatalf("expected UMAPressureError when only busy model exists, got %v", err)
	}
	reg.releaseResident("busy")

	// Repeated idle load/eviction cycles must stay bounded within budget.
	for i := 0; i < 8; i++ {
		id := "idle-" + string(rune('a'+i))
		if err := reg.AdmitResident(id, 600, func() bool { return true }); err != nil {
			t.Fatalf("cycle %d admit %s failed: %v", i, id, err)
		}
		if snap := reg.ResidencyStats(); snap.UsedMB > snap.BudgetMB {
			t.Fatalf("cycle %d budget overrun: used=%d > budget=%d", i, snap.UsedMB, snap.BudgetMB)
		}
	}
	if snap := reg.ResidencyStats(); snap.Evictions < 7 {
		t.Fatalf("expected >=7 evictions across 8 cycles, got %d", snap.Evictions)
	}
}
