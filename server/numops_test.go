package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestPhase2NumOpsIdempotencyRestartAndMissingTelemetryNull(t *testing.T) {
	tmp := t.TempDir()
	eventsFile := filepath.Join(tmp, "agent_events.jsonl")
	t.Setenv("EVR_AGENT_EVENTS_FILE", eventsFile)
	t.Setenv("EVR_ELECTRICITY_USD_PER_KWH", "0.15")
	t.Setenv("EVR_NODE_WATTS_ACTIVE", "30.0")

	reg := NewProviderRegistry("stub", promoterStubBackend{reply: "ok"})
	cache := NewResponseCache(false, 16, time.Minute, false)
	router := NewRouterWithTelemetry(reg, "tok", nil, nil, cache, nil)

	postEv := func(body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/telemetry/events", bytes.NewBufferString(body))
		req.Header.Set("Authorization", "Bearer tok")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// 1. Ingest inference + tool + task + retry events, and send a DUPLICATE event_id
	infEv := `{"event_id":"evt-inf-1","agent":"evrd","event_type":"inference.response","operation":"chat_completion","status":"success","model":"EVR-LUNI","input_tokens":500,"output_tokens":200,"latency_ms":2000}`
	if rec := postEv(infEv); rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202, got %d", rec.Code)
	}
	if rec := postEv(infEv); rec.Code != http.StatusOK {
		t.Fatalf("duplicate event_id expected 200 deduplicated, got %d", rec.Code)
	}
	postEv(`{"event_id":"evt-tool-1","agent":"nova","event_type":"tool.invoked","operation":"read_file","tool_name":"read_file","status":"started","agent_state":"working"}`)
	postEv(`{"event_id":"evt-tool-2","agent":"nova","event_type":"tool.completed","operation":"read_file","tool_name":"read_file","status":"success","latency_ms":50}`)
	postEv(`{"event_id":"evt-retry-1","agent":"nova","event_type":"retry.initiated","operation":"read_file","status":"degraded"}`)
	postEv(`{"event_id":"evt-task-1","agent":"nova","event_type":"task.completed","operation":"process_command","status":"success","latency_ms":2100}`)

	// 2. Fetch GET /v1/numops/snapshot and assert exact calculations (no duplicate inflation!)
	req := httptest.NewRequest(http.MethodGet, "/v1/numops/snapshot", nil)
	req.Header.Set("Authorization", "Bearer tok")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/numops/snapshot expected 200, got %d", rec.Code)
	}
	var snap NumOpsSnapshot
	if err := json.Unmarshal(rec.Body.Bytes(), &snap); err != nil {
		t.Fatalf("decode snapshot: %v", err)
	}
	if snap.Inference.Requests != 1 {
		t.Fatalf("duplicate inflated inference count: expected 1, got %d", snap.Inference.Requests)
	}
	if snap.Inference.TokensPerSec == nil || *snap.Inference.TokensPerSec != 100.0 {
		t.Fatalf("expected 100.0 tok/s (200 tok / 2.0s), got %v", snap.Inference.TokensPerSec)
	}
	if snap.Agent.ToolSuccessRate == nil || *snap.Agent.ToolSuccessRate != 1.0 {
		t.Fatalf("expected tool_success_rate=1.0, got %v", snap.Agent.ToolSuccessRate)
	}
	if snap.Agent.RetryCount != 1 {
		t.Fatalf("expected retry_count=1, got %d", snap.Agent.RetryCount)
	}
	if snap.Cost.TotalElectricityUSD <= 0 || snap.Cost.CostPerCompletedOpUSD == nil {
		t.Fatalf("expected positive EVR-CO electricity cost, got %+v", snap.Cost)
	}
	// Missing GPU telemetry on unprivileged macOS must be nil (null), NEVER fabricated as 0
	if snap.Hardware.GPUPercent != nil {
		t.Fatalf("expected nil gpu_percent when sensor unavailable, got %v", *snap.Hardware.GPUPercent)
	}

	// 3. Simulate evrd RESTART: construct a brand-new Router reading the same JSONL ledger
	router2 := NewRouterWithTelemetry(reg, "tok", nil, nil, cache, nil)
	req2 := httptest.NewRequest(http.MethodGet, "/v1/numops/snapshot", nil)
	req2.Header.Set("Authorization", "Bearer tok")
	rec2 := httptest.NewRecorder()
	router2.ServeHTTP(rec2, req2)
	var snap2 NumOpsSnapshot
	if err := json.Unmarshal(rec2.Body.Bytes(), &snap2); err != nil {
		t.Fatalf("decode restarted snapshot: %v", err)
	}
	if snap2.Inference.Requests != 1 || snap2.Agent.TasksCompleted != 1 {
		t.Fatalf("restart lost historical events: got %+v", snap2)
	}

	// 4. Concurrent ingestion safety test
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			r := httptest.NewRequest(http.MethodGet, "/v1/numops/snapshot", nil)
			r.Header.Set("Authorization", "Bearer tok")
			w := httptest.NewRecorder()
			router2.ServeHTTP(w, r)
			if w.Code != http.StatusOK {
				t.Errorf("concurrent snapshot %d got %d", idx, w.Code)
			}
		}(i)
	}
	wg.Wait()
}

func TestEVRCOHardwareTCOSeparateFromElectricity(t *testing.T) {
	events := []UnifiedEvent{
		{
			EventID:      "evt-tco-1",
			Timestamp:    time.Now().UTC().Format(time.RFC3339),
			EventType:    "inference.response",
			Status:       "success",
			Model:        "EVR-LUNI",
			OutputTokens: 300,
			LatencyMS:    3600000, // 1.0 active hour for clean math
		},
	}
	res := ResidencySnapshot{BudgetMB: 24576}
	t.Setenv("EVR_ELECTRICITY_USD_PER_KWH", "0.15")
	t.Setenv("EVR_NODE_WATTS_ACTIVE", "30.0")
	t.Setenv("EVR_HARDWARE_PURCHASE_USD", "")

	// 1. Unconfigured: HardwareTCO must be nil (never fabricated)
	base := computeNumOpsSnapshot(events, res, "all", "", "")
	if base.Cost.HardwareTCO != nil {
		t.Fatalf("expected nil HardwareTCO when unconfigured, got %+v", base.Cost.HardwareTCO)
	}

	// 2. Configured: separate TCO block populated, electricity cost unchanged
	t.Setenv("EVR_HARDWARE_PURCHASE_USD", "2400")
	t.Setenv("EVR_HARDWARE_SALVAGE_USD", "400")
	t.Setenv("EVR_HARDWARE_LIFESPAN_YEARS", "4")
	t.Setenv("EVR_HARDWARE_DAILY_ACTIVE_HOURS", "8")
	withTCO := computeNumOpsSnapshot(events, res, "all", "", "")
	if withTCO.Cost.TotalElectricityUSD != base.Cost.TotalElectricityUSD {
		t.Fatalf("TCO mutated electricity cost: base=%f withTCO=%f", base.Cost.TotalElectricityUSD, withTCO.Cost.TotalElectricityUSD)
	}
	if withTCO.Cost.HardwareTCO == nil {
		t.Fatalf("expected populated HardwareTCO block")
	}
	if withTCO.Cost.HardwareTCO.DepreciationHourlyUSD <= 0 {
		t.Fatalf("expected positive depreciation_hourly_usd, got %+v", withTCO.Cost.HardwareTCO)
	}
	if withTCO.Cost.HardwareTCO.CombinedWindowUSD <= withTCO.Cost.TotalElectricityUSD {
		t.Fatalf("expected combined_window_usd > total_electricity_usd, got %+v", withTCO.Cost.HardwareTCO)
	}
	if withTCO.Cost.HardwareTCO.CombinedCostPerCompletedOpUSD == nil {
		t.Fatalf("expected non-nil combined_cost_per_completed_op_usd")
	}
}
