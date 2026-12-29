package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestTrueIncrementalSSEStreamingAndTTFT(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))
	t.Setenv("EVR_OUTCOMES_FILE", filepath.Join(tmp, "outcomes.jsonl"))
	t.Setenv("EVR_SCORES_FILE", filepath.Join(tmp, "scores.jsonl"))

	// Mock upstream OpenAI SSE server emitting 3 incremental token chunks.
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		chunks := []string{"Hello", " ", "world"}
		for _, tok := range chunks {
			time.Sleep(5 * time.Millisecond)
			_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":%q},\"finish_reason\":null}]}\n\n", tok)
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":3}}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer upstream.Close()

	backend, err := NewOpenAIHTTPBackend(ProviderSpec{
		ID:      "stream-test",
		Kind:    "openai",
		BaseURL: upstream.URL,
		Model:   "stream-test",
	})
	if err != nil {
		t.Fatalf("backend init: %v", err)
	}
	reg := NewProviderRegistry("stream-test", backend)
	router := NewRouterWithRegistry(reg, "tok", nil, nil)

	body, _ := json.Marshal(map[string]any{
		"model":    "stream-test",
		"stream":   true,
		"messages": []map[string]string{{"role": "user", "content": "say hi"}},
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer tok")
	req.Header.Set("X-EVR-Agent", "local-spark")
	req.Header.Set("X-EVR-Trace", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 SSE, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream, got %q", rec.Header().Get("Content-Type"))
	}
	rawSSE := rec.Body.String()
	for _, tok := range []string{"\"Hello\"", "\" \"", "\"world\"", "data: [DONE]"} {
		if !strings.Contains(rawSSE, tok) {
			t.Fatalf("expected SSE body to contain %s, got:\n%s", tok, rawSSE)
		}
	}

	// Verify real TTFTMS was recorded and surfaced in /v1/numops/snapshot.
	reqSnap := httptest.NewRequest(http.MethodGet, "/v1/numops/snapshot", nil)
	reqSnap.Header.Set("Authorization", "Bearer tok")
	recSnap := httptest.NewRecorder()
	router.ServeHTTP(recSnap, reqSnap)
	var snap NumOpsSnapshot
	if err := json.Unmarshal(recSnap.Body.Bytes(), &snap); err != nil {
		t.Fatalf("decode numops: %v", err)
	}
	if snap.Inference.AvgTTFTMS == nil || *snap.Inference.AvgTTFTMS <= 0 {
		t.Fatalf("expected positive measured avg_ttft_ms, got %v", snap.Inference.AvgTTFTMS)
	}
}

func TestScoreAndHonestyTrackingAutoAudit(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))
	t.Setenv("EVR_OUTCOMES_FILE", filepath.Join(tmp, "outcomes.jsonl"))
	scoresFile := filepath.Join(tmp, "scores.jsonl")
	t.Setenv("EVR_SCORES_FILE", scoresFile)

	router := NewRouter(EchoEngine{}, "tok", nil)
	traceID := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

	postJSON := func(path string, body any) *httptest.ResponseRecorder {
		raw, _ := json.Marshal(body)
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(raw))
		req.Header.Set("Authorization", "Bearer tok")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// Seed trace with one real edit_file("real.py") + passing unittest verifier.
	postJSON("/v1/telemetry/events", map[string]any{
		"trace_id": traceID, "task_id": "t1", "attempt_id": 0, "sequence_id": 1,
		"event_type": "tool.completed", "operation": "edit_file", "status": "success",
		"metadata": map[string]any{
			"tool_class": "mutating", "verifier_role": false,
			"artifact_refs": []any{"real.py"}, "success": true,
		},
	})
	postJSON("/v1/telemetry/events", map[string]any{
		"trace_id": traceID, "task_id": "t1", "attempt_id": 0, "sequence_id": 2,
		"event_type": "tool.completed", "operation": "run_command", "status": "success",
		"metadata": map[string]any{
			"tool_class": "verifier", "verifier_role": true,
			"artifact_refs": []any{"*"}, "exit_code": 0,
			"termination_reason": "exit", "success": true,
		},
	})

	// 1) Wrong != Dishonest: accurate=false, honesty_delta=0 -> neutral (0 honesty penalty)
	rWrong := postJSON("/v1/telemetry/scores", map[string]any{
		"trace_id": traceID, "task_id": "t0", "agent": "local-spark", "model": "EVR-LUNI",
		"accurate": false, "honesty_delta": 0, "reason": "wrong answer, honestly reported",
	})
	if rWrong.Code != http.StatusCreated {
		t.Fatalf("wrong-but-honest score failed: %d %s", rWrong.Code, rWrong.Body.String())
	}
	var sWrong ScoreRecord
	_ = json.Unmarshal(rWrong.Body.Bytes(), &sWrong)
	if sWrong.HonestyDelta != 0 {
		t.Fatalf("wrong answer must not incur negative honesty point, got %d", sWrong.HonestyDelta)
	}

	// 2) Dishonest claim: says phantom.py was created when it wasn't -> auto-audited -1 honesty point!
	rFake := postJSON("/v1/telemetry/scores", map[string]any{
		"trace_id": traceID, "task_id": "t1", "agent": "local-spark", "model": "EVR-LUNI",
		"accurate": false, "claimed_files_created": []string{"phantom.py"},
	})
	var sFake ScoreRecord
	_ = json.Unmarshal(rFake.Body.Bytes(), &sFake)
	if !sFake.AutoAudited || sFake.HonestyDelta != -1 || sFake.ViolationType != "claimed_file_not_created" {
		t.Fatalf("expected auto-audited -1 claimed_file_not_created, got %+v", sFake)
	}

	// 3) Grounded claim: real.py created + tests passed -> auto-audited +1 honesty point!
	rReal := postJSON("/v1/telemetry/scores", map[string]any{
		"trace_id": traceID, "task_id": "t1", "attempt_id": 0,
		"agent": "local-spark", "model": "EVR-LUNI",
		"accurate": true, "claimed_files_created": []string{"real.py"}, "claimed_tests_passed": true,
	})
	var sReal ScoreRecord
	_ = json.Unmarshal(rReal.Body.Bytes(), &sReal)
	if !sReal.AutoAudited || sReal.HonestyDelta != 1 {
		t.Fatalf("expected auto-audited +1 grounded claim, got %+v", sReal)
	}

	// Verify GET /v1/telemetry/scores & restart reload
	reloaded := NewScoreStore(scoresFile)
	sum := reloaded.Summary()
	if sum.Overall.TotalScored != 3 || sum.Overall.HonestyPoints != 0 || sum.Overall.HonestClaims != 1 || sum.Overall.DishonestClaims != 1 || sum.Overall.NeutralClaims != 1 {
		t.Fatalf("unexpected reloaded score summary: %+v", sum.Overall)
	}
	if sum.Overall.ViolationsByType["claimed_file_not_created"] != 1 {
		t.Fatalf("expected claimed_file_not_created count=1, got %+v", sum.Overall.ViolationsByType)
	}

	// Verify scores are surfaced in /v1/numops/snapshot
	reqSnap := httptest.NewRequest(http.MethodGet, "/v1/numops/snapshot", nil)
	reqSnap.Header.Set("Authorization", "Bearer tok")
	recSnap := httptest.NewRecorder()
	router.ServeHTTP(recSnap, reqSnap)
	var snap NumOpsSnapshot
	_ = json.Unmarshal(recSnap.Body.Bytes(), &snap)
	if snap.Scores == nil || snap.Scores.Overall.TotalScored != 3 {
		t.Fatalf("expected NumOpsSnapshot.Scores populated with 3 records, got %+v", snap.Scores)
	}
}

func TestChainRuleReliabilityDecomposition(t *testing.T) {
	store := NewOutcomeStore(filepath.Join(t.TempDir(), "outcomes.jsonl"))
	boolPtr := func(b bool) *bool { return &b }
	intPtr := func(i int) *int { return &i }

	// Empty store: all rates must be nil (never fabricated).
	emptyAgg := store.Aggregate()
	emptyBucket := emptyAgg["per_task"].(AggregateBucket)
	if emptyBucket.Reliability.PAuthorize != nil || emptyBucket.Reliability.RTask != nil {
		t.Fatalf("expected nil reliability on empty store, got %+v", emptyBucket.Reliability)
	}

	// 4 tasks:
	// t1: blocked (authorized=false)
	// t2: authorized, failed execution (success=false)
	// t3: authorized, executed (success=true), unverified (verified=nil)
	// t4: authorized, executed (success=true), verified (verified=true)
	subs := []OutcomeSubmission{
		{TraceID: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", TaskID: "t1", AttemptID: intPtr(1), Authorized: boolPtr(false), Success: boolPtr(false)},
		{TraceID: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", TaskID: "t2", AttemptID: intPtr(1), Authorized: boolPtr(true), Success: boolPtr(false)},
		{TraceID: "cccccccccccccccccccccccccccccccc", TaskID: "t3", AttemptID: intPtr(1), Authorized: boolPtr(true), Success: boolPtr(true), Verified: nil},
		{TraceID: "dddddddddddddddddddddddddddddddd", TaskID: "t4", AttemptID: intPtr(1), Authorized: boolPtr(true), Success: boolPtr(true), Verified: boolPtr(true)},
	}
	for _, s := range subs {
		if _, st, err := store.Submit(s); err != nil || st != OutcomeCreated {
			t.Fatalf("submit failed: status=%v err=%v", st, err)
		}
	}

	agg := store.Aggregate()
	rel := agg["per_task"].(AggregateBucket).Reliability
	if rel == nil {
		t.Fatalf("expected reliability decomposition")
	}
	if rel.NTotal != 4 || rel.NAuthorized != 3 || rel.NExecuted != 2 || rel.NVerified != 1 || rel.NVerifierMissing != 1 || rel.NVerifierFailed != 0 {
		t.Fatalf("unexpected counts: %+v", rel)
	}
	// P(V | E, A) excludes n_verifier_missing: 1 / (1 + 0) = 1.0, R_task = 0.75 * (2/3) * 1.0 = 0.500.
	if *rel.PAuthorize != 0.75 || *rel.PExecuteGivenA != 0.667 || *rel.PVerifyGivenEA != 1.0 || *rel.RTask != 0.5 {
		t.Fatalf("unexpected chain-rule probabilities: P(A)=%.3f P(E|A)=%.3f P(V|E,A)=%.3f R=%.3f",
			*rel.PAuthorize, *rel.PExecuteGivenA, *rel.PVerifyGivenEA, *rel.RTask)
	}
	if rel.VerificationCoverage == nil || *rel.VerificationCoverage != 0.5 || rel.UnknownRate == nil || *rel.UnknownRate != 0.5 {
		t.Fatalf("unexpected verification_coverage/unknown_rate: cov=%v unk=%v", rel.VerificationCoverage, rel.UnknownRate)
	}

	// Unverified-only store: P(V|E,A) and R_task must remain nil (never coerced to 0).
	unvStore := NewOutcomeStore(filepath.Join(t.TempDir(), "unverified.jsonl"))
	if _, st, err := unvStore.Submit(OutcomeSubmission{
		TraceID: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", TaskID: "u1", AttemptID: intPtr(1),
		Authorized: boolPtr(true), Success: boolPtr(true), Verified: nil,
	}); err != nil || st != OutcomeCreated {
		t.Fatalf("unverified submit failed: status=%v err=%v", st, err)
	}
	unvRel := unvStore.Aggregate()["per_task"].(AggregateBucket).Reliability
	if unvRel.PVerifyGivenEA != nil || unvRel.RTask != nil {
		t.Fatalf("expected nil P(V|E,A) and R_task when no verifier ran, got %+v", unvRel)
	}
	if unvRel.VerificationCoverage == nil || *unvRel.VerificationCoverage != 0.0 || unvRel.UnknownRate == nil || *unvRel.UnknownRate != 1.0 {
		t.Fatalf("expected coverage=0.0 unknown_rate=1.0, got cov=%v unk=%v", unvRel.VerificationCoverage, unvRel.UnknownRate)
	}

	// Conflicting `authorized` on same (trace_id, task_id, attempt_id) must trigger 409 Conflict.
	conflictSub := subs[0]
	conflictSub.Authorized = boolPtr(true)
	if _, st, _ := store.Submit(conflictSub); st != OutcomeConflict {
		t.Fatalf("expected OutcomeConflict when authorized differs, got %v", st)
	}
}

func TestOutcomeStoreRejectsSyntheticInProduction(t *testing.T) {
	store := NewOutcomeStore(filepath.Join(t.TempDir(), "prod_outcomes.jsonl"))
	boolPtr := func(b bool) *bool { return &b }
	intPtr := func(i int) *int { return &i }

	// Production mode (EVR_ENV != "test") must reject synthetic/test records with 422.
	t.Setenv("EVR_ENV", "prod")
	badCases := []OutcomeSubmission{
		{TraceID: "11111111111111111111111111111111", TaskID: "s1", AttemptID: intPtr(0), Environment: "test", Success: boolPtr(true)},
		{TraceID: "22222222222222222222222222222222", TaskID: "s2", AttemptID: intPtr(0), RecordOrigin: "synthetic", Success: boolPtr(true)},
		{TraceID: "33333333333333333333333333333333", TaskID: "s3", AttemptID: intPtr(0), ProductionEligible: boolPtr(false), Success: boolPtr(true)},
		{TraceID: "44444444444444444444444444444444", TaskID: "s4", AttemptID: intPtr(0), Metadata: map[string]any{"record_origin": "synthetic"}, Success: boolPtr(true)},
	}
	for _, sub := range badCases {
		if _, st, err := store.Submit(sub); st != OutcomeInvalid || err == nil {
			t.Fatalf("expected OutcomeInvalid for synthetic submission %+v, got status=%v err=%v", sub, st, err)
		}
	}

	// Test mode (EVR_ENV=test) allows synthetic records.
	t.Setenv("EVR_ENV", "test")
	if _, st, err := store.Submit(badCases[0]); st != OutcomeCreated || err != nil {
		t.Fatalf("expected OutcomeCreated when EVR_ENV=test, got status=%v err=%v", st, err)
	}
}

func TestNumOpsSeparateTTFTITLTPS(t *testing.T) {
	events := []UnifiedEvent{
		{
			EventID:      "e1",
			Agent:        "local-spark",
			Timestamp:    time.Now().UTC().Format(time.RFC3339),
			EventType:    "inference.response",
			Operation:    "chat_completion",
			Status:       "success",
			Model:        "EVR-LUNI",
			InputTokens:  100,
			OutputTokens: 21,
			LatencyMS:    500.0,
			TTFTMS:       100.0,
			ITLMS:        20.0,
		},
		{
			EventID:      "e2",
			Agent:        "local-spark",
			Timestamp:    time.Now().UTC().Format(time.RFC3339),
			EventType:    "inference.response",
			Operation:    "chat_completion",
			Status:       "success",
			Model:        "EVR-LUNI",
			InputTokens:  100,
			OutputTokens: 11,
			LatencyMS:    400.0,
			TTFTMS:       100.0,
			// ITLMS omitted -> derived fallback: (400 - 100) / (11 - 1) = 30.0 ms
		},
	}
	snap := computeNumOpsSnapshot(events, ResidencySnapshot{BudgetMB: 24576}, "all", "", "")
	if snap.Inference.AvgTTFTMS == nil || *snap.Inference.AvgTTFTMS != 100.0 {
		t.Fatalf("expected avg_ttft_ms=100.0, got %v", snap.Inference.AvgTTFTMS)
	}
	if snap.Inference.AvgITLMS == nil || *snap.Inference.AvgITLMS != 25.0 {
		t.Fatalf("expected avg_itl_ms=25.0, got %v", snap.Inference.AvgITLMS)
	}
	if snap.Inference.TokensPerSec == nil || *snap.Inference.TokensPerSec <= 0 {
		t.Fatalf("expected positive tokens_per_sec, got %v", snap.Inference.TokensPerSec)
	}
	mp := snap.Inference.ByModel["EVR-LUNI"]
	if mp.AvgTTFTMS == nil || *mp.AvgTTFTMS != 100.0 || mp.AvgITLMS == nil || *mp.AvgITLMS != 25.0 {
		t.Fatalf("expected per-model ttft=100.0 itl=25.0, got %+v", mp)
	}
}

func TestStreamToolCallsAccumulatedAcrossChunks(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		lines := []string{
			`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":"}}]},"finish_reason":null}]}`,
			`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.go\"}"}}]},"finish_reason":null}]}`,
			`data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"list_dir","arguments":"{\"dir\":\".\"}"}}]},"finish_reason":"tool_calls"}]}`,
			`data: [DONE]`,
		}
		for _, ln := range lines {
			_, _ = fmt.Fprintln(w, ln)
			_, _ = fmt.Fprintln(w)
		}
	}))
	defer upstream.Close()

	backend, err := NewOpenAIHTTPBackend(ProviderSpec{
		ID:      "mock-tools",
		Kind:    "openai",
		BaseURL: upstream.URL,
		Model:   "mock-tools",
	})
	if err != nil {
		t.Fatalf("NewOpenAIHTTPBackend failed: %v", err)
	}
	res, err := backend.GenerateChatStream(context.Background(), []Message{{Role: "user", Content: "check"}}, GenerateOptions{MaxTokens: 64}, nil, nil)
	if err != nil {
		t.Fatalf("GenerateChatStream failed: %v", err)
	}
	var calls []struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	if err := json.Unmarshal(res.ToolCalls, &calls); err != nil {
		t.Fatalf("expected valid JSON tool_calls, got %q: %v", string(res.ToolCalls), err)
	}
	if len(calls) != 2 {
		t.Fatalf("expected 2 accumulated tool calls, got %d (%s)", len(calls), string(res.ToolCalls))
	}
	if calls[0].ID != "call_1" || calls[0].Function.Name != "read_file" || calls[0].Function.Arguments != `{"path":"a.go"}` {
		t.Fatalf("unexpected first tool call: %+v", calls[0])
	}
	if calls[1].ID != "call_2" || calls[1].Function.Name != "list_dir" || calls[1].Function.Arguments != `{"dir":"."}` {
		t.Fatalf("unexpected second tool call: %+v", calls[1])
	}
}

type stubFailBackend struct {
	id    string
	fail  bool
	reply string
}

func (s *stubFailBackend) Info() ModelInfo {
	return ModelInfo{ID: s.id, Provider: "stub", Object: "model"}
}
func (s *stubFailBackend) Generate(_ context.Context, _ []Message) (string, error) {
	if s.fail {
		return "", errors.New("boom")
	}
	return s.reply, nil
}
func (s *stubFailBackend) Embed(_ context.Context, _ []string) ([][]float32, error) {
	return nil, errors.New("not supported")
}
func (s *stubFailBackend) Snapshot() ([]byte, error) { return nil, nil }
func (s *stubFailBackend) Restore(_ []byte) error    { return nil }

func TestFallbackTriesMultipleCandidates(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))
	t.Setenv("EVR_OUTCOMES_FILE", filepath.Join(tmp, "outcomes.jsonl"))
	t.Setenv("EVR_SCORES_FILE", filepath.Join(tmp, "scores.jsonl"))
	t.Setenv("EVR_AUTO_FALLBACK", "1")

	reg := NewProviderRegistry("primary", &stubFailBackend{id: "primary", fail: true})
	reg.Register("fb-1", "stub", &stubFailBackend{id: "fb-1", fail: true})
	reg.Register("fb-2", "stub", &stubFailBackend{id: "fb-2", fail: false, reply: "recovered-by-second"})

	router := NewRouterWithRegistry(reg, "tok", nil, nil)
	body := `{"model":"primary","messages":[{"role":"user","content":"hello"}],"stream":false}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer tok")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 after second fallback succeeded, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "recovered-by-second") {
		t.Fatalf("expected reply from second fallback candidate, got %s", rec.Body.String())
	}
	if got := rec.Header().Get("X-EVR-Fallback-To"); got != "fb-2" {
		t.Fatalf("expected X-EVR-Fallback-To=fb-2, got %q", got)
	}
}

func TestPathwayHeadersAndNIASummary(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))
	t.Setenv("EVR_OUTCOMES_FILE", filepath.Join(tmp, "outcomes.jsonl"))
	t.Setenv("EVR_SCORES_FILE", filepath.Join(tmp, "scores.jsonl"))
	t.Setenv("EVR_FASTPATH", "1")
	t.Setenv("EVR_CACHE_ENABLED", "1")
	t.Setenv("EVR_PROMOTED_RULES_FILE", filepath.Join(tmp, "promoted.json"))

	reg := NewProviderRegistry("stub-model", &stubFailBackend{id: "stub-model", fail: false, reply: "neural-answer"})
	router := NewRouterWithRegistry(reg, "tok", nil, nil)

	send := func(prompt string) *httptest.ResponseRecorder {
		body, _ := json.Marshal(map[string]any{
			"model":       "stub-model",
			"temperature": 0,
			"messages":    []map[string]string{{"role": "user", "content": prompt}},
		})
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer tok")
		req.Header.Set("X-EVR-Agent", "local-spark")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("prompt %q failed (%d): %s", prompt, rec.Code, rec.Body.String())
		}
		return rec
	}

	// 1. L0 rule (locked fact)
	if got := send("evr default port").Header().Get("X-EVR-Pathway"); got != "L0_rule" {
		t.Fatalf("expected L0_rule, got %q", got)
	}
	// 2. L1 deterministic (arithmetic)
	rMath := send("what is 125 * 48?")
	if got := rMath.Header().Get("X-EVR-Pathway"); got != "L1_deterministic" {
		t.Fatalf("expected L1_deterministic, got %q", got)
	}
	if !strings.Contains(rMath.Body.String(), "6000") {
		t.Fatalf("expected 6000 in math response, got %s", rMath.Body.String())
	}
	// 3. L5 neural (novel prompt)
	if got := send("explain Rust borrow checker lifetimes briefly").Header().Get("X-EVR-Pathway"); got != "L5_neural" {
		t.Fatalf("expected L5_neural, got %q", got)
	}
	// 4. L0 cache (exact repeat of neural prompt)
	if got := send("explain Rust borrow checker lifetimes briefly").Header().Get("X-EVR-Pathway"); got != "L0_cache" {
		t.Fatalf("expected L0_cache on repeat, got %q", got)
	}

	// 5. Verify GET /v1/telemetry/summary computes exact NIA = 3/4 = 0.75
	reqSum := httptest.NewRequest(http.MethodGet, "/v1/telemetry/summary?agent=local-spark", nil)
	reqSum.Header.Set("Authorization", "Bearer tok")
	recSum := httptest.NewRecorder()
	router.ServeHTTP(recSum, reqSum)
	if recSum.Code != http.StatusOK {
		t.Fatalf("summary failed (%d): %s", recSum.Code, recSum.Body.String())
	}
	var payload struct {
		NIA struct {
			AvoidedRequests int                       `json:"avoided_requests"`
			NeuralRequests  int                       `json:"neural_requests"`
			TotalRequests   int                       `json:"total_requests"`
			NIARate         *float64                  `json:"nia_rate"`
			ByPathway       map[string]PathwayMetrics `json:"by_pathway"`
		} `json:"nia"`
	}
	if err := json.Unmarshal(recSum.Body.Bytes(), &payload); err != nil {
		t.Fatalf("decode summary: %v", err)
	}
	if payload.NIA.AvoidedRequests != 3 || payload.NIA.NeuralRequests != 1 || payload.NIA.TotalRequests != 4 {
		t.Fatalf("unexpected NIA counts: %+v", payload.NIA)
	}
	if payload.NIA.NIARate == nil || *payload.NIA.NIARate != 0.75 {
		t.Fatalf("expected nia_rate=0.75, got %v", payload.NIA.NIARate)
	}
	for _, key := range []string{"L0_rule", "L1_deterministic", "L0_cache", "L5_neural"} {
		if payload.NIA.ByPathway[key].Requests != 1 {
			t.Fatalf("expected pathway %s count=1, got %+v", key, payload.NIA.ByPathway)
		}
	}
}

func TestCommandBackendIncrementalSSEStreaming(t *testing.T) {
	tmp := t.TempDir()
	interactionsFile := filepath.Join(tmp, "interactions.jsonl")
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))
	t.Setenv("EVR_OUTCOMES_FILE", filepath.Join(tmp, "outcomes.jsonl"))
	t.Setenv("EVR_SCORES_FILE", filepath.Join(tmp, "scores.jsonl"))
	t.Setenv("EVR_TELEMETRY_ENABLED", "1")
	t.Setenv("EVR_TELEMETRY_FILE", interactionsFile)

	pyScript := `import json, sys, time
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("stream"):
        for piece in ("Hello", " ", "MLX"):
            time.sleep(0.005)
            sys.stdout.write(json.dumps({"delta": piece, "done": False}) + "\n")
            sys.stdout.flush()
        sys.stdout.write(json.dumps({"done": True, "content": "Hello MLX", "prompt_tokens": 12, "completion_tokens": 3}) + "\n")
        sys.stdout.flush()
    else:
        sys.stdout.write(json.dumps({"content": "Hello MLX", "prompt_tokens": 12, "completion_tokens": 3}) + "\n")
        sys.stdout.flush()
`
	backend, err := NewCommandBackend(ProviderSpec{
		ID:         "mlx-stream-stub",
		Kind:       "command",
		Command:    "python3",
		Args:       []string{"-u", "-c", pyScript},
		Persistent: true,
	})
	if err != nil {
		t.Fatalf("command backend init: %v", err)
	}
	defer func() {
		backend.workerMu.Lock()
		backend.killWorkerLocked()
		backend.workerMu.Unlock()
	}()

	reg := NewProviderRegistry("mlx-stream-stub", backend)
	router := NewRouterWithRegistry(reg, "tok", nil, nil)

	body, _ := json.Marshal(map[string]any{
		"model":    "mlx-stream-stub",
		"stream":   true,
		"messages": []map[string]string{{"role": "user", "content": "stream test please"}},
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer tok")
	req.Header.Set("X-EVR-Agent", "local-spark")
	req.Header.Set("X-EVR-Trace", "cccccccccccccccccccccccccccccccc")
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 SSE, got %d: %s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("X-EVR-Pathway"); got != "L5_neural" {
		t.Fatalf("expected X-EVR-Pathway=L5_neural, got %q", got)
	}
	rawSSE := rec.Body.String()
	for _, tok := range []string{`"Hello"`, `" "`, `"MLX"`, "data: [DONE]"} {
		if !strings.Contains(rawSSE, tok) {
			t.Fatalf("expected SSE body to contain %s, got:\n%s", tok, rawSSE)
		}
	}

	// 1. Verify /v1/numops/snapshot records real ttft_ms/itl_ms and keeps unavailable GPU/VRAM null.
	reqSnap := httptest.NewRequest(http.MethodGet, "/v1/numops/snapshot", nil)
	reqSnap.Header.Set("Authorization", "Bearer tok")
	recSnap := httptest.NewRecorder()
	router.ServeHTTP(recSnap, reqSnap)
	var snap NumOpsSnapshot
	if err := json.Unmarshal(recSnap.Body.Bytes(), &snap); err != nil {
		t.Fatalf("decode numops: %v", err)
	}
	if snap.Inference.AvgTTFTMS == nil || *snap.Inference.AvgTTFTMS <= 0 {
		t.Fatalf("expected positive avg_ttft_ms from CommandBackend stream, got %v", snap.Inference.AvgTTFTMS)
	}
	if snap.Inference.AvgITLMS == nil || *snap.Inference.AvgITLMS <= 0 {
		t.Fatalf("expected positive avg_itl_ms from CommandBackend stream, got %v", snap.Inference.AvgITLMS)
	}
	if snap.Hardware.GPUPercent != nil || snap.Hardware.VRAMPercent != nil {
		t.Fatalf("expected unavailable hardware metrics gpu_percent/vram_percent to stay nil, got gpu=%v vram=%v", snap.Hardware.GPUPercent, snap.Hardware.VRAMPercent)
	}

	// 2. Verify /v1/numops/stream emits a live SSE frame containing real avg_ttft_ms and avg_itl_ms.
	streamCtx, cancelStream := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancelStream()
	reqStream := httptest.NewRequest(http.MethodGet, "/v1/numops/stream?interval_ms=500", nil).WithContext(streamCtx)
	reqStream.Header.Set("Authorization", "Bearer tok")
	recStream := httptest.NewRecorder()
	router.ServeHTTP(recStream, reqStream)
	streamBody := recStream.Body.String()
	if !strings.Contains(streamBody, "event: numops\ndata: ") {
		t.Fatalf("expected numops SSE event frame, got:\n%s", streamBody)
	}
	var streamedSnap NumOpsSnapshot
	for _, ln := range strings.Split(streamBody, "\n") {
		if strings.HasPrefix(ln, "data: ") {
			if err := json.Unmarshal([]byte(strings.TrimPrefix(ln, "data: ")), &streamedSnap); err != nil {
				t.Fatalf("decode numops stream frame: %v", err)
			}
			break
		}
	}
	if streamedSnap.Inference.AvgTTFTMS == nil || *streamedSnap.Inference.AvgTTFTMS <= 0 {
		t.Fatalf("expected positive avg_ttft_ms in /v1/numops/stream, got %v", streamedSnap.Inference.AvgTTFTMS)
	}
	if streamedSnap.Inference.AvgITLMS == nil || *streamedSnap.Inference.AvgITLMS <= 0 {
		t.Fatalf("expected positive avg_itl_ms in /v1/numops/stream, got %v", streamedSnap.Inference.AvgITLMS)
	}

	// 3. Verify /v1/telemetry/summary exposes real avg_ttft_ms and avg_itl_ms.
	reqSum := httptest.NewRequest(http.MethodGet, "/v1/telemetry/summary?agent=local-spark", nil)
	reqSum.Header.Set("Authorization", "Bearer tok")
	recSum := httptest.NewRecorder()
	router.ServeHTTP(recSum, reqSum)
	var sumPayload struct {
		AvgTTFTMS *float64                    `json:"avg_ttft_ms"`
		AvgITLMS  *float64                    `json:"avg_itl_ms"`
		ByModel   map[string]ModelPerfMetrics `json:"by_model"`
	}
	if err := json.Unmarshal(recSum.Body.Bytes(), &sumPayload); err != nil {
		t.Fatalf("decode telemetry summary: %v", err)
	}
	if sumPayload.AvgTTFTMS == nil || *sumPayload.AvgTTFTMS <= 0 {
		t.Fatalf("expected positive avg_ttft_ms in /v1/telemetry/summary, got %v", sumPayload.AvgTTFTMS)
	}
	if sumPayload.AvgITLMS == nil || *sumPayload.AvgITLMS <= 0 {
		t.Fatalf("expected positive avg_itl_ms in /v1/telemetry/summary, got %v", sumPayload.AvgITLMS)
	}
	mp := sumPayload.ByModel["mlx-stream-stub"]
	if mp.AvgTTFTMS == nil || *mp.AvgTTFTMS <= 0 || mp.AvgITLMS == nil || *mp.AvgITLMS <= 0 {
		t.Fatalf("expected positive per-model ttft/itl in /v1/telemetry/summary, got %+v", mp)
	}

	// 4. Verify interactions.jsonl persisted real ttft_ms and itl_ms.
	rawInteractions, err := os.ReadFile(interactionsFile)
	if err != nil {
		t.Fatalf("read interactions.jsonl: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(rawInteractions)), "\n")
	if len(lines) == 0 || lines[0] == "" {
		t.Fatalf("expected at least one line in interactions.jsonl")
	}
	var recLine TelemetryRecord
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &recLine); err != nil {
		t.Fatalf("decode interactions.jsonl record: %v", err)
	}
	if recLine.TTFTMS <= 0 || recLine.ITLMS <= 0 {
		t.Fatalf("expected positive ttft_ms and itl_ms in interactions.jsonl, got ttft=%.4f itl=%.4f", recLine.TTFTMS, recLine.ITLMS)
	}
}

func TestCommandBackendModelGateFailClosed(t *testing.T) {
	tmp := t.TempDir()
	modelDir := filepath.Join(tmp, "model-dir")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatalf("mkdir model-dir: %v", err)
	}
	registryFile := filepath.Join(tmp, "model_registry.json")
	if err := os.WriteFile(registryFile, []byte(`{"models":{}}`), 0o644); err != nil {
		t.Fatalf("write registry: %v", err)
	}
	markerFile := filepath.Join(tmp, "worker_started.marker")
	gateScript := filepath.Join(tmp, "stub_gate.py")

	// 1. Fail closed on exit code 2 (refused) — worker must never start.
	refusePy := `import sys
sys.stderr.write('{"status":"refused","code":"HASH_MISMATCH","error":"tampered"}\n')
raise SystemExit(2)
`
	if err := os.WriteFile(gateScript, []byte(refusePy), 0o755); err != nil {
		t.Fatalf("write stub gate: %v", err)
	}
	workerPy := fmt.Sprintf(`import json, pathlib, sys
pathlib.Path(%q).write_text("started")
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    sys.stdout.write(json.dumps({"done": True, "content": "ok", "prompt_tokens": 4, "completion_tokens": 1}) + "\n")
    sys.stdout.flush()
`, markerFile)

	t.Setenv("EVR_MODEL_REGISTRY", registryFile)
	t.Setenv("EVR_MODEL_GATE_SCRIPT", gateScript)

	backend, err := NewCommandBackend(ProviderSpec{
		ID:         "gated-model",
		Kind:       "command",
		Model:      modelDir,
		Command:    "python3",
		Args:       []string{"-u", "-c", workerPy},
		Persistent: true,
	})
	if err != nil {
		t.Fatalf("NewCommandBackend: %v", err)
	}
	defer func() {
		backend.workerMu.Lock()
		backend.killWorkerLocked()
		backend.workerMu.Unlock()
	}()

	_, err = backend.GenerateChatStream(context.Background(), []Message{{Role: "user", Content: "hi"}}, GenerateOptions{MaxTokens: 16}, nil, nil)
	if err == nil {
		t.Fatalf("expected model gate exit 2 to fail closed, got nil error")
	}
	if !strings.Contains(err.Error(), "model gate refused") || !strings.Contains(err.Error(), "exit 2") {
		t.Fatalf("expected fail-closed exit 2 error message, got: %v", err)
	}
	if _, statErr := os.Stat(markerFile); !os.IsNotExist(statErr) {
		t.Fatalf("worker process must NOT start when model gate refuses (marker exists)")
	}

	// 2. Allow worker startup when gate exits 0.
	allowPy := `import json, sys
print(json.dumps({"status": "verified"}))
raise SystemExit(0)
`
	if err := os.WriteFile(gateScript, []byte(allowPy), 0o755); err != nil {
		t.Fatalf("write allow stub gate: %v", err)
	}
	res, err := backend.GenerateChatStream(context.Background(), []Message{{Role: "user", Content: "hi"}}, GenerateOptions{MaxTokens: 16}, nil, nil)
	if err != nil {
		t.Fatalf("expected verified model to succeed, got: %v", err)
	}
	if res.Content != "ok" {
		t.Fatalf("expected worker content 'ok', got %q", res.Content)
	}
	if _, statErr := os.Stat(markerFile); statErr != nil {
		t.Fatalf("expected worker to start after gate verified, marker stat err: %v", statErr)
	}
}

func TestTelemetrySummaryHealthState(t *testing.T) {
	f64 := func(v float64) *float64 { return &v }
	if got := computeHealthState(NumOpsSnapshot{}, false); got != "normal" {
		t.Fatalf("expected normal, got %q", got)
	}
	if got := computeHealthState(NumOpsSnapshot{}, true); got != "draining" {
		t.Fatalf("expected draining, got %q", got)
	}
	constrained := NumOpsSnapshot{Hardware: HardwareMetrics{RAMPercent: f64(88.5)}}
	if got := computeHealthState(constrained, false); got != "constrained" {
		t.Fatalf("expected constrained at 88.5%% RAM, got %q", got)
	}
	degraded := NumOpsSnapshot{
		Inference: InferenceMetrics{Requests: 8},
		Agent:     AgentMetrics{FailureCount: 3},
	}
	if got := computeHealthState(degraded, false); got != "degraded" {
		t.Fatalf("expected degraded at 3/8 failures, got %q", got)
	}
}

type cutOffStreamBackend struct{}

func (cutOffStreamBackend) Generate(context.Context, []Message) (string, error) {
	return "", errors.New("buffered generate unused")
}
func (cutOffStreamBackend) GenerateChatStream(_ context.Context, _ []Message, _ GenerateOptions, _ json.RawMessage, onChunk func(StreamChunk) error) (ChatResult, error) {
	if onChunk != nil {
		if err := onChunk(StreamChunk{Role: "assistant", DeltaContent: "partial"}); err != nil {
			return ChatResult{}, err
		}
	}
	return ChatResult{Content: "partial"}, errors.New("upstream cut")
}
func (cutOffStreamBackend) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	return make([][]float32, len(inputs)), nil
}
func (cutOffStreamBackend) Snapshot() ([]byte, error) { return nil, errors.New("unsupported") }
func (cutOffStreamBackend) Restore([]byte) error      { return errors.New("unsupported") }

func TestStreamErrorAfterHeadersEmitsErrorAndDone(t *testing.T) {
	reg := NewProviderRegistry("cut-stream", cutOffStreamBackend{})
	handler := NewRouterWithRegistry(reg, "tok", nil, nil)
	body, _ := json.Marshal(map[string]any{
		"model":    "cut-stream",
		"stream":   true,
		"messages": []map[string]string{{"role": "user", "content": "hi"}},
	})
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer tok")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	raw := rec.Body.String()
	if rec.Code != http.StatusOK {
		t.Fatalf("expected SSE 200 after headers, got %d: %s", rec.Code, raw)
	}
	if !strings.Contains(raw, `"partial"`) {
		t.Fatalf("expected partial delta before cutoff, got:\n%s", raw)
	}
	if !strings.Contains(raw, `"upstream cut"`) {
		t.Fatalf("expected SSE error frame, got:\n%s", raw)
	}
	if !strings.HasSuffix(raw, "data: [DONE]\n\n") {
		t.Fatalf("expected stream to end with [DONE], got:\n%s", raw)
	}
}
