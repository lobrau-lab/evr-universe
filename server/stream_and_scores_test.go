package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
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
