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

func TestUMECPControlPlaneLifecycleDriftSchedulingRollbackAndRestart(t *testing.T) {
	tmp := t.TempDir()
	stateFile := filepath.Join(tmp, "control_plane.json")
	t.Setenv("EVR_UMECP_STATE_FILE", stateFile)
	t.Setenv("EVR_AGENT_EVENTS_FILE", filepath.Join(tmp, "events.jsonl"))

	reg := NewProviderRegistry("EVR-LUNI", promoterStubBackend{reply: "ok"})
	cache := NewResponseCache(false, 16, time.Minute, false)
	router := NewRouterWithTelemetry(reg, "tok", nil, nil, cache, nil)

	call := func(method, target, body string) *httptest.ResponseRecorder {
		var req *http.Request
		if body != "" {
			req = httptest.NewRequest(method, target, bytes.NewBufferString(body))
		} else {
			req = httptest.NewRequest(method, target, nil)
		}
		req.Header.Set("Authorization", "Bearer tok")
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}

	// 1. Register new candidate model
	if rec := call(http.MethodPost, "/v1/umecp/models", `{"model_id":"evr-v4-test","version":"1.0.0","format":"mlx","sha256":"aaa111","size_mb":4096}`); rec.Code != http.StatusOK {
		t.Fatalf("register expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2. Promotion MUST be blocked before VALIDATED + EVALUATED + APPROVED gates
	if rec := call(http.MethodPost, "/v1/umecp/promote", `{"model_id":"evr-v4-test","actor":"tanner"}`); rec.Code != http.StatusConflict {
		t.Fatalf("unverified promotion expected 409, got %d", rec.Code)
	}

	// 3. Walk transactional gates: VALIDATED -> EVALUATED -> APPROVED -> PROMOTED (RELEASED)
	if rec := call(http.MethodPost, "/v1/umecp/transition", `{"model_id":"evr-v4-test","state":"VALIDATED","actor":"ci"}`); rec.Code != http.StatusOK {
		t.Fatalf("validate failed: %d", rec.Code)
	}
	if rec := call(http.MethodPost, "/v1/umecp/transition", `{"model_id":"evr-v4-test","state":"EVALUATED","actor":"bench","eval_summary":{"pass_at_1":0.82}}`); rec.Code != http.StatusOK {
		t.Fatalf("evaluate failed: %d", rec.Code)
	}
	if rec := call(http.MethodPost, "/v1/umecp/transition", `{"model_id":"evr-v4-test","state":"APPROVED","actor":"tanner"}`); rec.Code != http.StatusOK {
		t.Fatalf("approve failed: %d", rec.Code)
	}
	if rec := call(http.MethodPost, "/v1/umecp/promote", `{"model_id":"evr-v4-test","actor":"tanner"}`); rec.Code != http.StatusOK {
		t.Fatalf("promote failed: %d: %s", rec.Code, rec.Body.String())
	}

	// 4. Silent overwrite of RELEASED same-version artifact with different SHA-256 MUST fail (409)
	if rec := call(http.MethodPost, "/v1/umecp/models", `{"model_id":"evr-v4-test","version":"1.0.0","format":"mlx","sha256":"tampered999"}`); rec.Code != http.StatusConflict {
		t.Fatalf("silent overwrite expected 409, got %d", rec.Code)
	}

	// 5. Register v2.0.0 and roll back to v1.0.0
	if rec := call(http.MethodPost, "/v1/umecp/models", `{"model_id":"evr-v4-test","version":"2.0.0","format":"mlx","sha256":"bbb222"}`); rec.Code != http.StatusOK {
		t.Fatalf("register v2 failed: %d", rec.Code)
	}
	rbRec := call(http.MethodPost, "/v1/umecp/rollback", `{"model_id":"evr-v4-test","actor":"tanner","reason":"regression"}`)
	if rbRec.Code != http.StatusOK {
		t.Fatalf("rollback failed: %d: %s", rbRec.Code, rbRec.Body.String())
	}
	var rbModel ModelRecord
	_ = json.Unmarshal(rbRec.Body.Bytes(), &rbModel)
	if rbModel.Version != "1.0.0" || rbModel.SHA256 != "aaa111" {
		t.Fatalf("rollback did not restore v1.0.0/aaa111: got %+v", rbModel)
	}

	// 6. Desired-vs-Observed Reconciliation MUST detect evr-v4-test missing from live ProviderRegistry
	driftRec := call(http.MethodPost, "/v1/umecp/reconcile", "")
	if driftRec.Code != http.StatusOK {
		t.Fatalf("reconcile failed: %d", driftRec.Code)
	}
	var driftResp struct {
		DriftCount int         `json:"drift_count"`
		Drift      []DriftItem `json:"drift"`
	}
	_ = json.Unmarshal(driftRec.Body.Bytes(), &driftResp)
	if driftResp.DriftCount < 1 {
		t.Fatalf("expected missing_from_runtime drift for evr-v4-test, got 0")
	}

	// 7. Hardware scheduling: reject incompatible format & over-ceiling memory reservation
	if rec := call(http.MethodPost, "/v1/umecp/schedule", `{"node_id":"arch_rtx5070","model_id":"evr-v4-test","format":"mlx","requested_mb":4096}`); rec.Code != http.StatusConflict {
		t.Fatalf("expected 409 for mlx on arch_rtx5070, got %d", rec.Code)
	}
	if rec := call(http.MethodPost, "/v1/umecp/schedule", `{"node_id":"macos_m5_air","model_id":"huge","format":"mlx","requested_mb":30000}`); rec.Code != http.StatusConflict {
		t.Fatalf("expected 409 for over-ceiling reservation, got %d", rec.Code)
	}
	if rec := call(http.MethodPost, "/v1/umecp/schedule", `{"node_id":"macos_m5_air","model_id":"evr-v4-test","format":"mlx","requested_mb":4096}`); rec.Code != http.StatusOK {
		t.Fatalf("valid schedule expected 200, got %d", rec.Code)
	}

	// 8. Restart recovery: reload control_plane.json in a fresh Router
	router2 := NewRouterWithTelemetry(reg, "tok", nil, nil, cache, nil)
	stReq := httptest.NewRequest(http.MethodGet, "/v1/umecp/status", nil)
	stReq.Header.Set("Authorization", "Bearer tok")
	stRec := httptest.NewRecorder()
	router2.ServeHTTP(stRec, stReq)
	if stRec.Code != http.StatusOK || !bytes.Contains(stRec.Body.Bytes(), []byte("evr-v4-test")) {
		t.Fatalf("restart did not recover evr-v4-test state: %s", stRec.Body.String())
	}
}
