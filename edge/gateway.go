package edge

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

// WorkerResult is returned by a local WorkerBackend. Any unmeasured pointer field
// MUST be left nil so it serializes as JSON null rather than a fabricated 0.
type WorkerResult struct {
	Output            string
	Model             string
	InputTokens       *int
	OutputTokens      *int
	PeakMemoryMB      *int
	MeasurementSource string
}

// WorkerBackend executes an isolated, bounded, single-task local inference job.
// Implementations must isolate memory/context per invocation (Invariant 8).
type WorkerBackend interface {
	Execute(ctx context.Context, req ComputeTaskRequest, model string) (WorkerResult, error)
}

// GatewayConfig configures an EVR-EDGE ComputeGateway.
type GatewayConfig struct {
	NodeID             string
	AvailableMemoryMB  int
	MaxConcurrentTasks int
	MaxQueueDepth      int
	Security           SecurityConfig
	Backend            WorkerBackend
}

type taskEntry struct {
	resp   ComputeTaskResponse
	cancel context.CancelFunc
}

// ComputeGateway implements the EVR-EDGE orchestration, security, cancellation,
// admission control, and auditable usage accounting layer.
type ComputeGateway struct {
	cfg GatewayConfig

	mu               sync.Mutex
	admissionEnabled bool
	activeTasks      int
	tasks            map[string]*taskEntry
	auditLog         []UsageAuditRecord
}

// NewComputeGateway constructs a ComputeGateway with owner-controlled admission enabled by default.
func NewComputeGateway(cfg GatewayConfig) *ComputeGateway {
	if cfg.NodeID == "" {
		cfg.NodeID = "evr-edge-local"
	}
	if cfg.MaxConcurrentTasks <= 0 {
		cfg.MaxConcurrentTasks = 2
	}
	if cfg.MaxQueueDepth < 0 {
		cfg.MaxQueueDepth = 0
	}
	if cfg.Security.MaxTokensLimit <= 0 {
		cfg.Security.MaxTokensLimit = 2048
	}
	if cfg.Security.MaxTimeoutMS <= 0 {
		cfg.Security.MaxTimeoutMS = 30000
	}
	if cfg.Security.MaxInputBytes <= 0 {
		cfg.Security.MaxInputBytes = 128 * 1024
	}
	if cfg.Security.MaxMemoryMB <= 0 {
		cfg.Security.MaxMemoryMB = 12288
	}
	return &ComputeGateway{
		cfg:              cfg,
		admissionEnabled: true,
		tasks:            make(map[string]*taskEntry),
	}
}

// SetAdmissionEnabled lets the local owner pause or resume external offload admission (Invariant 12).
func (g *ComputeGateway) SetAdmissionEnabled(enabled bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.admissionEnabled = enabled
}

// EmergencyShutdown disables admission and immediately cancels all running tasks (Invariants 10 & 12).
func (g *ComputeGateway) EmergencyShutdown() int {
	g.mu.Lock()
	g.admissionEnabled = false
	cancels := make([]context.CancelFunc, 0, len(g.tasks))
	for _, entry := range g.tasks {
		if entry.cancel != nil && (entry.resp.Status == TaskStatusRunning || entry.resp.Status == TaskStatusQueued) {
			cancels = append(cancels, entry.cancel)
		}
	}
	g.mu.Unlock()

	for _, cancel := range cancels {
		cancel()
	}
	return len(cancels)
}

// Capabilities returns a live snapshot of local worker capabilities.
func (g *ComputeGateway) Capabilities() WorkerCapabilities {
	g.mu.Lock()
	defer g.mu.Unlock()

	models := make([]string, 0, len(g.cfg.Security.InstalledModels))
	for m, ok := range g.cfg.Security.InstalledModels {
		if ok {
			models = append(models, m)
		}
	}
	sort.Strings(models)

	return WorkerCapabilities{
		NodeID:                 g.cfg.NodeID,
		AdmissionEnabled:       g.admissionEnabled,
		AvailableMemoryMB:      g.cfg.AvailableMemoryMB,
		ActiveTasks:            g.activeTasks,
		MaxConcurrentTasks:     g.cfg.MaxConcurrentTasks,
		QueueDepth:             0,
		MaxQueueDepth:          g.cfg.MaxQueueDepth,
		InstalledModels:        models,
		SupportedOperations:    DefaultSupportedOperations(),
		MaxTokensLimit:         g.cfg.Security.MaxTokensLimit,
		MaxTimeoutMSLimit:      g.cfg.Security.MaxTimeoutMS,
		MaxInputBytesLimit:     g.cfg.Security.MaxInputBytes,
		AllowsShellExecution:   false,
		AllowsFilesystemAccess: false,
		AllowsAutoModelPull:    false,
		AllowsPrivateMemory:    false,
	}
}

// AuditRecords returns a copy of all auditable usage records (Invariant 11).
func (g *ComputeGateway) AuditRecords() []UsageAuditRecord {
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make([]UsageAuditRecord, len(g.auditLog))
	copy(out, g.auditLog)
	return out
}

// CancelTask immediately cancels an active task owned by providerID (Invariant 10).
func (g *ComputeGateway) CancelTask(providerID, taskID string) (ComputeTaskResponse, error) {
	g.mu.Lock()
	entry, ok := g.tasks[taskID]
	if !ok {
		g.mu.Unlock()
		return ComputeTaskResponse{}, ErrTaskNotFound
	}
	if providerID != "" && entry.resp.ProviderID != providerID {
		g.mu.Unlock()
		return ComputeTaskResponse{}, ErrUnauthorized
	}
	cancel := entry.cancel
	if entry.resp.Status == TaskStatusRunning || entry.resp.Status == TaskStatusQueued {
		entry.resp.Status = TaskStatusCancelled
		entry.resp.CompletedAtUTC = nowUTCString(time.Now())
	}
	snapshot := entry.resp
	g.mu.Unlock()

	if cancel != nil {
		cancel()
	}
	return snapshot, nil
}

// GetTask returns the current state of a task owned by providerID.
func (g *ComputeGateway) GetTask(providerID, taskID string) (ComputeTaskResponse, error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	entry, ok := g.tasks[taskID]
	if !ok {
		return ComputeTaskResponse{}, ErrTaskNotFound
	}
	if providerID != "" && entry.resp.ProviderID != providerID {
		return ComputeTaskResponse{}, ErrUnauthorized
	}
	return entry.resp, nil
}

// SubmitTask validates, routes, executes (when LOCAL), verifies, and audits a compute task.
func (g *ComputeGateway) SubmitTask(ctx context.Context, policy ProviderPolicy, req ComputeTaskRequest) (ComputeTaskResponse, error) {
	if err := g.cfg.Security.ValidateRequest(policy, &req); err != nil {
		return ComputeTaskResponse{}, err
	}

	taskID := req.TaskID
	if taskID == "" {
		taskID = newTaskID()
	}
	createdAt := time.Now()

	caps := g.Capabilities()
	decision := EvaluatePlacement(PlacementInput{
		Operation:            req.Operation,
		RequestedModel:       req.Model,
		EstimatedInputTokens: req.EstimatedInputTokens,
		LatencyBudgetMS:      req.LatencyBudgetMS,
		PrivacySensitive:     req.PrivacySensitive,
		RequiredMemoryMB:     req.MaxMemoryMB,
		Capabilities:         caps,
	})

	// If placement routes to CLOUD, fail closed cleanly without local execution.
	if decision.Target == PlacementCloud {
		resp := ComputeTaskResponse{
			TaskID:          taskID,
			ProviderID:      policy.ProviderID,
			Operation:       req.Operation,
			Status:          TaskStatusRejected,
			Placement:       PlacementCloud,
			PlacementReason: decision.ReasonCode + ": " + decision.Reason,
			Telemetry: ComputeTelemetry{
				MeasurementSource: "unmeasured_cloud_escalation",
			},
			CreatedAtUTC:   nowUTCString(createdAt),
			CompletedAtUTC: nowUTCString(time.Now()),
		}
		g.recordAudit(resp)
		if decision.ReasonCode == "admission_disabled" {
			return resp, ErrAdmissionPaused
		}
		return resp, nil
	}

	// Reserve concurrency slot atomically.
	g.mu.Lock()
	if !g.admissionEnabled {
		g.mu.Unlock()
		return ComputeTaskResponse{}, ErrAdmissionPaused
	}
	if g.activeTasks >= g.cfg.MaxConcurrentTasks {
		g.mu.Unlock()
		return ComputeTaskResponse{}, ErrCapacityExceeded
	}
	g.activeTasks++

	timeoutMS := req.TimeoutMS
	if timeoutMS <= 0 {
		timeoutMS = g.cfg.Security.MaxTimeoutMS
	}
	taskCtx, cancel := context.WithTimeout(ctx, time.Duration(timeoutMS)*time.Millisecond)

	entry := &taskEntry{
		resp: ComputeTaskResponse{
			TaskID:          taskID,
			ProviderID:      policy.ProviderID,
			Operation:       req.Operation,
			Status:          TaskStatusRunning,
			Placement:       PlacementLocal,
			PlacementReason: decision.ReasonCode + ": " + decision.Reason,
			Model:           decision.Recommended,
			Telemetry: ComputeTelemetry{
				MeasurementSource: "in_progress",
			},
			CreatedAtUTC: nowUTCString(createdAt),
		},
		cancel: cancel,
	}
	g.tasks[taskID] = entry
	g.mu.Unlock()

	defer func() {
		cancel()
		g.mu.Lock()
		g.activeTasks--
		g.mu.Unlock()
	}()

	if g.cfg.Backend == nil {
		return g.finalizeTask(taskID, TaskStatusFailed, "", false, "no local worker backend configured", ComputeTelemetry{
			MeasurementSource: "unmeasured_backend_missing",
		}), nil
	}

	start := time.Now()
	result, execErr := g.cfg.Backend.Execute(taskCtx, req, decision.Recommended)
	elapsedMS := time.Since(start).Milliseconds()
	latencyPtr := &elapsedMS

	if execErr != nil {
		status := TaskStatusFailed
		if errors.Is(execErr, context.Canceled) || errors.Is(taskCtx.Err(), context.Canceled) {
			status = TaskStatusCancelled
		}
		return g.finalizeTask(taskID, status, "", false, execErr.Error(), ComputeTelemetry{
			LatencyMS:         latencyPtr,
			MeasurementSource: "gateway_wall_clock_only",
		}), nil
	}

	// Output verification: when JSON generation or an output_schema is requested, verify valid JSON.
	verified := true
	verifyErr := ""
	if req.Operation == OpJSONGeneration || len(req.OutputSchema) > 0 {
		if !json.Valid([]byte(result.Output)) {
			verified = false
			verifyErr = "output failed JSON validity verification"
		}
	}

	avoided := computeAvoidedUSD(result.InputTokens, result.OutputTokens, req.CloudCostPer1KInUSD, req.CloudCostPer1KOutUSD)
	source := result.MeasurementSource
	if source == "" {
		source = "worker_reported_plus_gateway_clock"
	}
	telemetry := ComputeTelemetry{
		InputTokens:         result.InputTokens,
		OutputTokens:        result.OutputTokens,
		LatencyMS:           latencyPtr,
		PeakMemoryMB:        result.PeakMemoryMB,
		EstimatedAvoidedUSD: avoided,
		MeasurementSource:   source,
	}

	if !verified {
		return g.finalizeTask(taskID, TaskStatusFailed, result.Output, false, verifyErr, telemetry), nil
	}
	return g.finalizeTask(taskID, TaskStatusCompleted, result.Output, true, "", telemetry), nil
}

func (g *ComputeGateway) finalizeTask(
	taskID string,
	status TaskStatus,
	output string,
	verified bool,
	errMsg string,
	telemetry ComputeTelemetry,
) ComputeTaskResponse {
	g.mu.Lock()
	entry := g.tasks[taskID]
	// Preserve cancelled status if CancelTask won the race.
	if entry.resp.Status == TaskStatusCancelled {
		status = TaskStatusCancelled
	}
	entry.resp.Status = status
	entry.resp.Output = output
	entry.resp.Verified = verified
	entry.resp.Error = errMsg
	entry.resp.Telemetry = telemetry
	entry.resp.CompletedAtUTC = nowUTCString(time.Now())
	entry.cancel = nil
	final := entry.resp
	g.auditLog = append(g.auditLog, UsageAuditRecord{
		TaskID:       final.TaskID,
		ProviderID:   final.ProviderID,
		Operation:    final.Operation,
		Status:       final.Status,
		Placement:    final.Placement,
		Model:        final.Model,
		Telemetry:    final.Telemetry,
		RecordedAtNS: time.Now().UnixNano(),
	})
	g.mu.Unlock()
	return final
}

func (g *ComputeGateway) recordAudit(resp ComputeTaskResponse) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.auditLog = append(g.auditLog, UsageAuditRecord{
		TaskID:       resp.TaskID,
		ProviderID:   resp.ProviderID,
		Operation:    resp.Operation,
		Status:       resp.Status,
		Placement:    resp.Placement,
		Model:        resp.Model,
		Telemetry:    resp.Telemetry,
		RecordedAtNS: time.Now().UnixNano(),
	})
}

// computeAvoidedUSD returns nil unless both token counts and cloud unit prices are measured/provided.
func computeAvoidedUSD(inTok, outTok *int, inPrice, outPrice *float64) *float64 {
	if inTok == nil || outTok == nil || inPrice == nil || outPrice == nil {
		return nil
	}
	val := (float64(*inTok)/1000.0)*(*inPrice) + (float64(*outTok)/1000.0)*(*outPrice)
	return &val
}

func newTaskID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return "evr_task_" + hex.EncodeToString(b[:])
}

// Handler exposes the constrained EVR-EDGE HTTP API:
//   - GET  /v1/compute/capabilities
//   - GET  /v1/compute/accounting
//   - POST /v1/compute/tasks
//   - GET  /v1/compute/tasks/{task_id}
//   - POST /v1/compute/tasks/{task_id}/cancel
func (g *ComputeGateway) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/compute/capabilities", g.handleCapabilities)
	mux.HandleFunc("/v1/compute/accounting", g.handleAccounting)
	mux.HandleFunc("/v1/compute/tasks", g.handleSubmitTask)
	mux.HandleFunc("/v1/compute/tasks/", g.handleTaskByID)
	return mux
}

func (g *ComputeGateway) handleCapabilities(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if _, err := g.cfg.Security.AuthenticateBearer(r.Header.Get("Authorization")); err != nil {
		writeJSONError(w, http.StatusUnauthorized, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, g.Capabilities())
}

func (g *ComputeGateway) handleAccounting(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	policy, err := g.cfg.Security.AuthenticateBearer(r.Header.Get("Authorization"))
	if err != nil {
		writeJSONError(w, http.StatusUnauthorized, err.Error())
		return
	}
	all := g.AuditRecords()
	scoped := make([]UsageAuditRecord, 0, len(all))
	for _, rec := range all {
		if rec.ProviderID == policy.ProviderID {
			scoped = append(scoped, rec)
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"provider_id": policy.ProviderID,
		"records":     scoped,
	})
}

func (g *ComputeGateway) handleSubmitTask(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	policy, err := g.cfg.Security.AuthenticateBearer(r.Header.Get("Authorization"))
	if err != nil {
		writeJSONError(w, http.StatusUnauthorized, err.Error())
		return
	}

	maxBody := int64(g.cfg.Security.MaxInputBytes) + 16384
	dec := json.NewDecoder(io.LimitReader(r.Body, maxBody))
	dec.DisallowUnknownFields()

	var req ComputeTaskRequest
	if err := dec.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("%s: %v", ErrInvalidSchema.Error(), err))
		return
	}

	resp, err := g.SubmitTask(r.Context(), policy, req)
	if err != nil {
		switch {
		case errors.Is(err, ErrUnauthorized):
			writeJSONError(w, http.StatusUnauthorized, err.Error())
		case errors.Is(err, ErrForbiddenOperation), errors.Is(err, ErrSecurityViolation):
			writeJSONError(w, http.StatusForbidden, err.Error())
		case errors.Is(err, ErrAdmissionPaused), errors.Is(err, ErrCapacityExceeded):
			writeJSONError(w, http.StatusServiceUnavailable, err.Error())
		default:
			writeJSONError(w, http.StatusBadRequest, err.Error())
		}
		return
	}

	status := http.StatusOK
	if resp.Placement == PlacementCloud {
		status = http.StatusConflict
	}
	writeJSON(w, status, resp)
}

func (g *ComputeGateway) handleTaskByID(w http.ResponseWriter, r *http.Request) {
	policy, err := g.cfg.Security.AuthenticateBearer(r.Header.Get("Authorization"))
	if err != nil {
		writeJSONError(w, http.StatusUnauthorized, err.Error())
		return
	}
	rest := strings.TrimPrefix(r.URL.Path, "/v1/compute/tasks/")
	if strings.HasSuffix(rest, "/cancel") {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		taskID := strings.TrimSuffix(rest, "/cancel")
		resp, err := g.CancelTask(policy.ProviderID, taskID)
		if err != nil {
			status := http.StatusNotFound
			if errors.Is(err, ErrUnauthorized) {
				status = http.StatusForbidden
			}
			writeJSONError(w, status, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	resp, err := g.GetTask(policy.ProviderID, rest)
	if err != nil {
		status := http.StatusNotFound
		if errors.Is(err, ErrUnauthorized) {
			status = http.StatusForbidden
		}
		writeJSONError(w, status, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
