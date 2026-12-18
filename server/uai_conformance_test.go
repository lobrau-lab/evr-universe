package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func intPtr(v int) *int       { return &v }
func int64Ptr(v int64) *int64 { return &v }
func boolPtr(v bool) *bool    { return &v }

func TestUAI1_Test1_OutcomeIdempotencyConflictAnd422(t *testing.T) {
	tmp := t.TempDir()
	outPath := filepath.Join(tmp, "outcomes.jsonl")
	t.Setenv("EVR_OUTCOMES_FILE", outPath)
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))

	router := NewRouter(EchoEngine{}, "secret-tok", nil)
	traceID := "0123456789abcdef0123456789abcdef"

	post := func(body any) *httptest.ResponseRecorder {
		raw, _ := json.Marshal(body)
		req := httptest.NewRequest(http.MethodPost, "/v1/telemetry/outcomes", bytes.NewReader(raw))
		req.Header.Set("Authorization", "Bearer secret-tok")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	payload := map[string]any{
		"trace_id":   traceID,
		"task_id":    "repair-1",
		"attempt_id": 0,
		"agent":      "local-spark",
		"model":      "EVR-LUNI",
		"success":    true,
		"verified":   true,
	}

	// 1) First POST -> 201 Created
	r1 := post(payload)
	if r1.Code != http.StatusCreated {
		t.Fatalf("expected 201, got %d: %s", r1.Code, r1.Body.String())
	}
	var rec1 OutcomeRecord
	_ = json.Unmarshal(r1.Body.Bytes(), &rec1)
	expectedID := DeriveOutcomeID(traceID, "repair-1", 0)
	if rec1.OutcomeID != expectedID {
		t.Fatalf("expected derived outcome_id %s, got %s", expectedID, rec1.OutcomeID)
	}

	// 2) Duplicate POST -> 200 OK, identical outcome_id, line count stays 1
	r2 := post(payload)
	if r2.Code != http.StatusOK {
		t.Fatalf("expected 200 on idempotent retry, got %d: %s", r2.Code, r2.Body.String())
	}
	linesBefore, _ := os.ReadFile(outPath)
	if n := len(strings.Split(strings.TrimSpace(string(linesBefore)), "\n")); n != 1 {
		t.Fatalf("expected 1 line in outcomes.jsonl, got %d", n)
	}

	// 3) Conflicting payload for same key -> 409 Conflict, nothing written
	conflict := map[string]any{
		"trace_id":   traceID,
		"task_id":    "repair-1",
		"attempt_id": 0,
		"agent":      "local-spark",
		"model":      "EVR-LUNI",
		"success":    false,
		"verified":   false,
	}
	r3 := post(conflict)
	if r3.Code != http.StatusConflict {
		t.Fatalf("expected 409 Conflict, got %d: %s", r3.Code, r3.Body.String())
	}

	// 4) Forged client outcome_id -> 422 Unprocessable Entity
	forged := map[string]any{
		"outcome_id": "deadbeefdeadbeefdeadbeefdeadbeef",
		"trace_id":   traceID,
		"task_id":    "repair-2",
		"attempt_id": 0,
		"success":    true,
		"verified":   true,
	}
	r4 := post(forged)
	if r4.Code != http.StatusUnprocessableEntity {
		t.Fatalf("expected 422 on forged outcome_id, got %d: %s", r4.Code, r4.Body.String())
	}
}

func TestUAI1_Test2_And_Test5_VerifiedOutcomeAndMissingEvidence(t *testing.T) {
	traceID := "abcdef0123456789abcdef0123456789"

	// Test 2: edit_file succeeds, py_compile exits 1 -> verified == false
	evsFail := []UnifiedEvent{
		{
			TraceID: traceID, TaskID: "t1", AttemptID: intPtr(0), SequenceID: int64Ptr(1),
			EventType: "tool.completed", Operation: "edit_file", Status: "success",
			Metadata: map[string]any{
				"tool_class": "mutating", "verifier_role": false,
				"artifact_refs": []any{"./ledger_math.py"}, "success": true,
			},
		},
		{
			TraceID: traceID, TaskID: "t1", AttemptID: intPtr(0), SequenceID: int64Ptr(2),
			EventType: "tool.completed", Operation: "run_command", Status: "error",
			Metadata: map[string]any{
				"tool_class": "verifier", "verifier_role": true,
				"artifact_refs": []any{"ledger_math.py"}, "exit_code": float64(1),
				"termination_reason": "exit", "success": false,
			},
		},
	}
	vFail := ComputeVerifiedOutcome(evsFail, traceID, "t1", 0)
	if vFail == nil || *vFail != false {
		t.Fatalf("expected verified=false when verifier fails, got %v", vFail)
	}

	// Test 5: mutation without verifier -> verified == nil (null)
	vMissing := ComputeVerifiedOutcome(evsFail[:1], traceID, "t1", 0)
	if vMissing != nil {
		t.Fatalf("expected verified=nil when no verifier ran, got %v", *vMissing)
	}

	// Verifier passes, followed by read-only diagnostic -> stays true
	evsPass := []UnifiedEvent{
		evsFail[0],
		{
			TraceID: traceID, TaskID: "t1", AttemptID: intPtr(0), SequenceID: int64Ptr(2),
			EventType: "tool.completed", Operation: "run_command", Status: "success",
			Metadata: map[string]any{
				"tool_class": "verifier", "verifier_role": true,
				"artifact_refs": []any{"*"}, "exit_code": float64(0),
				"termination_reason": "exit", "success": true,
			},
		},
		{
			TraceID: traceID, TaskID: "t1", AttemptID: intPtr(0), SequenceID: int64Ptr(3),
			EventType: "tool.completed", Operation: "list_dir", Status: "success",
			Metadata: map[string]any{
				"tool_class": "diagnostic_readonly", "verifier_role": false,
				"artifact_refs": []any{"*"}, "success": true,
			},
		},
	}
	vPass := ComputeVerifiedOutcome(evsPass, traceID, "t1", 0)
	if vPass == nil || *vPass != true {
		t.Fatalf("expected verified=true after passing verifier + readonly diagnostic, got %v", vPass)
	}
}

func TestUAI1_Test3_And_Test4_ToolCompletedRejectsTextAndTraceJoinsAllFour(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))
	t.Setenv("EVR_OUTCOMES_FILE", filepath.Join(tmp, "outcomes.jsonl"))
	telem := NewTelemetryCollector(true, filepath.Join(tmp, "interactions.jsonl"))
	router := NewRouterWithTelemetry(NewProviderRegistry("evr-local", EchoEngine{}), "tok", nil, nil, nil, telem)
	traceID := "fedcba9876543210fedcba9876543210"

	// Contract 4: tool.completed containing disallowed text field `stdout` -> 422
	badEv, _ := json.Marshal(map[string]any{
		"trace_id": traceID, "event_type": "tool.completed", "operation": "run_command",
		"metadata": map[string]any{"stdout": "SECRET_LEAK"},
	})
	reqBad := httptest.NewRequest(http.MethodPost, "/v1/telemetry/events", bytes.NewReader(badEv))
	reqBad.Header.Set("Authorization", "Bearer tok")
	recBad := httptest.NewRecorder()
	router.ServeHTTP(recBad, reqBad)
	if recBad.Code != http.StatusUnprocessableEntity {
		t.Fatalf("expected 422 rejecting stdout in tool.completed, got %d: %s", recBad.Code, recBad.Body.String())
	}

	// 1) Inference call with X-EVR-Trace
	chatBody, _ := json.Marshal(map[string]any{
		"model":    "evr-local",
		"messages": []map[string]string{{"role": "user", "content": "fix ledger_math.py"}},
	})
	reqChat := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(chatBody))
	reqChat.Header.Set("Authorization", "Bearer tok")
	reqChat.Header.Set("X-EVR-Agent", "local-spark")
	reqChat.Header.Set("X-EVR-Trace", traceID)
	reqChat.Header.Set("X-EVR-Task", "task-4")
	recChat := httptest.NewRecorder()
	router.ServeHTTP(recChat, reqChat)
	if recChat.Code != http.StatusOK {
		t.Fatalf("chat failed: %d %s", recChat.Code, recChat.Body.String())
	}

	// 2) Metadata-only default GET /v1/telemetry/traces/<trace_id>
	reqTrace := httptest.NewRequest(http.MethodGet, "/v1/telemetry/traces/"+traceID, nil)
	reqTrace.Header.Set("Authorization", "Bearer tok")
	recTrace := httptest.NewRecorder()
	router.ServeHTTP(recTrace, reqTrace)
	if recTrace.Code != http.StatusOK {
		t.Fatalf("trace GET failed: %d %s", recTrace.Code, recTrace.Body.String())
	}
	var tr map[string]any
	_ = json.Unmarshal(recTrace.Body.Bytes(), &tr)
	if _, hasInteractions := tr["interactions"]; hasInteractions {
		t.Fatalf("metadata-only trace MUST NOT include interactions by default")
	}

	// 3) ?include_content=1 joins interactions.jsonl
	reqFull := httptest.NewRequest(http.MethodGet, "/v1/telemetry/traces/"+traceID+"?include_content=1", nil)
	reqFull.Header.Set("Authorization", "Bearer tok")
	recFull := httptest.NewRecorder()
	router.ServeHTTP(recFull, reqFull)
	var trFull map[string]any
	_ = json.Unmarshal(recFull.Body.Bytes(), &trFull)
	ints, _ := trFull["interactions"].([]any)
	if len(ints) != 1 {
		t.Fatalf("expected 1 joined interaction with ?include_content=1, got %d", len(ints))
	}
}

func TestUAI1_Test6_And_Test7_WilsonMathDualAggregationAndCrashRecovery(t *testing.T) {
	// Wilson n=0 -> (nil, nil, nil)
	pr0, lo0, hi0 := WilsonInterval(0, 0)
	if pr0 != nil || lo0 != nil || hi0 != nil {
		t.Fatalf("expected nil Wilson for n=0")
	}
	// Reference check: 4/4 -> (1.000, 0.510, 1.000)
	pr4, lo4, hi4 := WilsonInterval(4, 4)
	if *pr4 != 1.0 || *lo4 != 0.51 || *hi4 != 1.0 {
		t.Fatalf("expected (1.000, 0.510, 1.000) for 4/4, got (%.3f, %.3f, %.3f)", *pr4, *lo4, *hi4)
	}

	// Test 7: Restart recovery + truncated trailing line tolerance + per_attempt vs per_task
	tmp := t.TempDir()
	outPath := filepath.Join(tmp, "outcomes.jsonl")
	store := NewOutcomeStore(outPath)

	traceID := "11111111111111111111111111111111"
	_, st0, err := store.Submit(OutcomeSubmission{
		TraceID: traceID, TaskID: "t-retry", AttemptID: intPtr(0), Verified: boolPtr(false), Success: boolPtr(false),
	})
	if err != nil || st0 != OutcomeCreated {
		t.Fatalf("attempt 0 failed: %v %d", err, st0)
	}
	_, st1, err := store.Submit(OutcomeSubmission{
		TraceID: traceID, TaskID: "t-retry", AttemptID: intPtr(1), Verified: boolPtr(true), Success: boolPtr(true),
	})
	if err != nil || st1 != OutcomeCreated {
		t.Fatalf("attempt 1 failed: %v %d", err, st1)
	}

	// Simulate crash leaving a truncated trailing JSON line on disk.
	f, _ := os.OpenFile(outPath, os.O_APPEND|os.O_WRONLY, 0o600)
	_, _ = f.WriteString(`{"outcome_id":"truncated_crash_line"`)
	_ = f.Close()

	// Reload fresh store after simulated restart.
	reloaded := NewOutcomeStore(outPath)
	agg := reloaded.Aggregate()
	perAttempt := agg["per_attempt"].(AggregateBucket)
	perTask := agg["per_task"].(AggregateBucket)
	if perAttempt.NVerified != 2 || perAttempt.Successes != 1 {
		t.Fatalf("expected per_attempt 1/2, got %+v", perAttempt)
	}
	if perTask.NVerified != 1 || perTask.Successes != 1 {
		t.Fatalf("expected per_task 1/1 (max attempt_id=1), got %+v", perTask)
	}
}
