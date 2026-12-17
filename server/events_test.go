package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"
)

func TestGate2EventCollectorAndInferenceCorrelation(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "agent_events.jsonl"))

	reg := NewProviderRegistry("stub", promoterStubBackend{reply: "verified answer"})
	cache := NewResponseCache(false, 16, time.Minute, false)
	router := NewRouterWithTelemetry(reg, "tok", nil, nil, cache, nil)

	// 1. POST external tool event from Nova-Claw
	toolEvent := `{"agent":"nova","session_id":"sess_9","task_id":"task_9","trace_id":"trace_9","event_type":"tool.invoked","operation":"save_note","tool_name":"save_note","status":"success","metadata":{"prompt_content":"should_be_stripped"}}`
	req := httptest.NewRequest(http.MethodPost, "/v1/telemetry/events", bytes.NewBufferString(toolEvent))
	req.Header.Set("Authorization", "Bearer tok")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	if rec.Code != http.StatusAccepted {
		t.Fatalf("POST /v1/telemetry/events expected 202, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2. Run a correlated /v1/chat/completions request with X-EVR-Task/Trace headers
	chatReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"model":"stub","messages":[{"role":"user","content":"summarize architecture"}]}`))
	chatReq.Header.Set("Authorization", "Bearer tok")
	chatReq.Header.Set("X-EVR-Agent", "local-spark")
	chatReq.Header.Set("X-EVR-Session", "sess_9")
	chatReq.Header.Set("X-EVR-Task", "task_9")
	chatReq.Header.Set("X-EVR-Trace", "trace_9")
	chatRec := httptest.NewRecorder()
	router.ServeHTTP(chatRec, chatReq)
	if chatRec.Code != http.StatusOK {
		t.Fatalf("chat expected 200, got %d", chatRec.Code)
	}

	// 3. Query GET /v1/telemetry/events?task_id=task_9 -> verify both Nova tool event & evrd inference event are correlated!
	getReq := httptest.NewRequest(http.MethodGet, "/v1/telemetry/events?task_id=task_9", nil)
	getReq.Header.Set("Authorization", "Bearer tok")
	getRec := httptest.NewRecorder()
	router.ServeHTTP(getRec, getReq)
	if getRec.Code != http.StatusOK {
		t.Fatalf("GET /v1/telemetry/events expected 200, got %d", getRec.Code)
	}
	var body struct {
		Summary map[string]any `json:"summary"`
		Events  []UnifiedEvent `json:"events"`
	}
	if err := json.Unmarshal(getRec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode events: %v", err)
	}
	if len(body.Events) != 2 {
		t.Fatalf("expected 2 correlated events (tool + inference), got %d", len(body.Events))
	}
	if _, leaked := body.Events[0].Metadata["prompt_content"]; leaked {
		t.Fatalf("expected prompt_content to be stripped by metadata-only rule")
	}
	if body.Events[1].EventType != "inference.response" || body.Events[1].TraceID != "trace_9" || body.Events[1].Agent != "local-spark" {
		t.Fatalf("expected correlated inference.response for trace_9/local-spark, got %+v", body.Events[1])
	}
}
