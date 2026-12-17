package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// ModelLifecycleState enforces the UMECP transactional model lifecycle.
type ModelLifecycleState string

const (
	StateDiscovered       ModelLifecycleState = "DISCOVERED"
	StateRegistered       ModelLifecycleState = "REGISTERED"
	StateValidated        ModelLifecycleState = "VALIDATED"
	StateStaged           ModelLifecycleState = "STAGED"
	StateLoading          ModelLifecycleState = "LOADING"
	StateLoaded           ModelLifecycleState = "LOADED"
	StateEvaluated        ModelLifecycleState = "EVALUATED"
	StateApproved         ModelLifecycleState = "APPROVED"
	StateReleased         ModelLifecycleState = "RELEASED"
	StateBlocked          ModelLifecycleState = "BLOCKED"
	StateFailed           ModelLifecycleState = "FAILED"
	StateQuarantined      ModelLifecycleState = "QUARANTINED"
	StateRollbackRequired ModelLifecycleState = "ROLLBACK_REQUIRED"
)

var validLifecycleStates = map[ModelLifecycleState]bool{
	StateDiscovered: true, StateRegistered: true, StateValidated: true,
	StateStaged: true, StateLoading: true, StateLoaded: true,
	StateEvaluated: true, StateApproved: true, StateReleased: true,
	StateBlocked: true, StateFailed: true, StateQuarantined: true,
	StateRollbackRequired: true,
}

type ModelRecord struct {
	ModelID          string              `json:"model_id"`
	Version          string              `json:"version"`
	Format           string              `json:"format"`
	SHA256           string              `json:"sha256,omitempty"`
	SizeMB           int                 `json:"size_mb"`
	TargetNode       string              `json:"target_node"`
	State            ModelLifecycleState `json:"state"`
	Validated        bool                `json:"validated"`
	Evaluated        bool                `json:"evaluated"`
	Approved         bool                `json:"approved"`
	ApprovedBy       string              `json:"approved_by,omitempty"`
	PreviousVersion  string              `json:"previous_version,omitempty"`
	PreviousSHA256   string              `json:"previous_sha256,omitempty"`
	DesiredLoaded    bool                `json:"desired_loaded"`
	EvalSummary      map[string]float64  `json:"eval_summary,omitempty"`
	UpdatedAt        string              `json:"updated_at"`
}

type NodeRecord struct {
	NodeID           string   `json:"node_id"`
	Role             string   `json:"role"`
	TotalMemoryMB    int      `json:"total_memory_mb"`
	SafeCeilingMB    int      `json:"safe_ceiling_mb"`
	ReservedMB       int      `json:"reserved_mb"`
	SupportedFormats []string `json:"supported_formats"`
	Health           string   `json:"health"`
}

type DriftItem struct {
	Kind    string `json:"kind"`
	ModelID string `json:"model_id,omitempty"`
	Detail  string `json:"detail"`
}

type AuditEntry struct {
	Timestamp string `json:"timestamp"`
	Actor     string `json:"actor"`
	Action    string `json:"action"`
	Target    string `json:"target"`
	Outcome   string `json:"outcome"`
	Detail    string `json:"detail,omitempty"`
}

type umecpPersistedState struct {
	SchemaVersion string                  `json:"schema_version"`
	Models        map[string]*ModelRecord `json:"models"`
	Nodes         map[string]*NodeRecord  `json:"nodes"`
	AuditLog      []AuditEntry            `json:"audit_log"`
}

// UMECPControlPlane is the single authoritative control plane for model lifecycle,
// hardware scheduling, desired-vs-observed reconciliation, and governance auditing.
type UMECPControlPlane struct {
	mu       sync.Mutex
	filePath string
	models   map[string]*ModelRecord
	nodes    map[string]*NodeRecord
	auditLog []AuditEntry
}

func NewUMECPControlPlaneFromEnv(registry *ProviderRegistry) *UMECPControlPlane {
	path := strings.TrimSpace(os.Getenv("EVR_UMECP_STATE_FILE"))
	if path == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			path = filepath.Join(home, ".evr", "umecp", "control_plane.json")
		}
	}
	cp := &UMECPControlPlane{
		filePath: path,
		models:   make(map[string]*ModelRecord),
		nodes: map[string]*NodeRecord{
			"macos_m5_air": {
				NodeID:           "macos_m5_air",
				Role:             "mlx_metal_ane_primary",
				TotalMemoryMB:    32768,
				SafeCeilingMB:    26752,
				SupportedFormats: []string{"mlx", "gguf", "evrbin", "mlmodelc", "mlpackage", "command"},
				Health:           "online",
			},
			"arch_rtx5070": {
				NodeID:           "arch_rtx5070",
				Role:             "cuda_inference_video",
				TotalMemoryMB:    12288,
				SafeCeilingMB:    10752,
				SupportedFormats: []string{"safetensors", "gguf", "cuda"},
				Health:           "standby",
			},
			"hp_slim_cpu": {
				NodeID:           "hp_slim_cpu",
				Role:             "cpu_auxiliary_data",
				TotalMemoryMB:    32768,
				SafeCeilingMB:    24576,
				SupportedFormats: []string{"gguf", "cpu"},
				Health:           "standby",
			},
		},
		auditLog: make([]AuditEntry, 0, 64),
	}
	cp.loadLocked()
	// Seed discovered models from live ProviderRegistry without overwriting existing records.
	if registry != nil {
		now := time.Now().UTC().Format(time.RFC3339)
		for _, m := range registry.Models() {
			if _, exists := cp.models[m.ID]; !exists {
				cp.models[m.ID] = &ModelRecord{
					ModelID:    m.ID,
					Version:    "1.0.0",
					Format:     inferFormatFromID(m.ID),
					TargetNode: "macos_m5_air",
					State:      StateRegistered,
					UpdatedAt:  now,
				}
			}
		}
	}
	return cp
}

func inferFormatFromID(id string) string {
	low := strings.ToLower(id)
	switch {
	case strings.HasPrefix(low, "llamacpp/"):
		return "gguf"
	case strings.Contains(low, "ane-"):
		return "mlmodelc"
	case strings.HasPrefix(low, "evr/evr-v"):
		return "evrbin"
	default:
		return "mlx"
	}
}

func (cp *UMECPControlPlane) loadLocked() {
	if cp.filePath == "" {
		return
	}
	data, err := os.ReadFile(filepath.Clean(cp.filePath))
	if err != nil {
		return
	}
	var st umecpPersistedState
	if err := json.Unmarshal(data, &st); err != nil {
		return
	}
	if st.Models != nil {
		cp.models = st.Models
	}
	if st.Nodes != nil {
		for k, v := range st.Nodes {
			cp.nodes[k] = v
		}
	}
	if st.AuditLog != nil {
		cp.auditLog = st.AuditLog
	}
}

func (cp *UMECPControlPlane) persistLocked() {
	if cp.filePath == "" {
		return
	}
	_ = os.MkdirAll(filepath.Dir(cp.filePath), 0o700)
	st := umecpPersistedState{
		SchemaVersion: "1.0.0",
		Models:        cp.models,
		Nodes:         cp.nodes,
		AuditLog:      cp.auditLog,
	}
	if data, err := json.MarshalIndent(st, "", "  "); err == nil {
		tmp := cp.filePath + ".tmp"
		if os.WriteFile(tmp, data, 0o600) == nil {
			_ = os.Rename(tmp, cp.filePath)
		}
	}
}

func (cp *UMECPControlPlane) recordAuditLocked(actor, action, target, outcome, detail string) {
	if actor == "" {
		actor = "operator"
	}
	cp.auditLog = append(cp.auditLog, AuditEntry{
		Timestamp: time.Now().UTC().Format(time.RFC3339),
		Actor:     actor,
		Action:    action,
		Target:    target,
		Outcome:   outcome,
		Detail:    detail,
	})
	if len(cp.auditLog) > 500 {
		cp.auditLog = cp.auditLog[len(cp.auditLog)-500:]
	}
}

// RegisterModel registers a model or a new version, refusing silent overwrite of APPROVED/RELEASED artifacts.
func (cp *UMECPControlPlane) RegisterModel(rec ModelRecord, actor string) (*ModelRecord, error) {
	rec.ModelID = strings.TrimSpace(rec.ModelID)
	if rec.ModelID == "" {
		return nil, fmt.Errorf("model_id is required")
	}
	if rec.Version == "" {
		rec.Version = "1.0.0"
	}
	if rec.Format == "" {
		rec.Format = inferFormatFromID(rec.ModelID)
	}
	if rec.TargetNode == "" {
		rec.TargetNode = "macos_m5_air"
	}
	if rec.State == "" {
		rec.State = StateRegistered
	}
	if !validLifecycleStates[rec.State] {
		return nil, fmt.Errorf("invalid lifecycle state %q", rec.State)
	}

	cp.mu.Lock()
	defer cp.mu.Unlock()
	if existing, ok := cp.models[rec.ModelID]; ok {
		if (existing.State == StateApproved || existing.State == StateReleased) &&
			existing.Version == rec.Version &&
			existing.SHA256 != "" && rec.SHA256 != "" && existing.SHA256 != rec.SHA256 {
			cp.recordAuditLocked(actor, "register_model", rec.ModelID, "denied", "refused silent overwrite of approved/released artifact")
			cp.persistLocked()
			return nil, fmt.Errorf("cannot silently overwrite approved/released model %q version %s with different SHA-256", rec.ModelID, rec.Version)
		}
		if existing.State == StateReleased && existing.Version != rec.Version {
			rec.PreviousVersion = existing.Version
			rec.PreviousSHA256 = existing.SHA256
		}
	}
	rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	cp.models[rec.ModelID] = &rec
	cp.recordAuditLocked(actor, "register_model", rec.ModelID, "ok", fmt.Sprintf("version=%s state=%s", rec.Version, rec.State))
	cp.persistLocked()
	copyRec := rec
	return &copyRec, nil
}

func (cp *UMECPControlPlane) Transition(modelID string, next StateTransitionRequest) (*ModelRecord, error) {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	rec, ok := cp.models[modelID]
	if !ok {
		return nil, fmt.Errorf("model %q not found in UMECP registry", modelID)
	}
	if !validLifecycleStates[next.State] {
		return nil, fmt.Errorf("invalid lifecycle state %q", next.State)
	}
	if next.State == StateReleased && (!rec.Validated || !rec.Evaluated || !rec.Approved) {
		cp.recordAuditLocked(next.Actor, "transition", modelID, "denied", "cannot enter RELEASED without validated+evaluated+approved gates")
		cp.persistLocked()
		return nil, fmt.Errorf("model %q cannot enter RELEASED without validated, evaluated, and approved gates", modelID)
	}
	switch next.State {
	case StateValidated:
		rec.Validated = true
	case StateEvaluated:
		rec.Evaluated = true
		if len(next.EvalSummary) > 0 {
			rec.EvalSummary = next.EvalSummary
		}
	case StateApproved:
		if !rec.Validated || !rec.Evaluated {
			cp.recordAuditLocked(next.Actor, "approve", modelID, "denied", "unverified artifact cannot be approved")
			cp.persistLocked()
			return nil, fmt.Errorf("model %q must be VALIDATED and EVALUATED before APPROVED", modelID)
		}
		rec.Approved = true
		rec.ApprovedBy = next.Actor
	}
	rec.State = next.State
	rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	cp.recordAuditLocked(next.Actor, "transition", modelID, "ok", string(next.State))
	cp.persistLocked()
	copyRec := *rec
	return &copyRec, nil
}

type StateTransitionRequest struct {
	ModelID     string              `json:"model_id"`
	State       ModelLifecycleState `json:"state"`
	Actor       string              `json:"actor,omitempty"`
	EvalSummary map[string]float64  `json:"eval_summary,omitempty"`
}

func (cp *UMECPControlPlane) Promote(modelID, actor string) (*ModelRecord, error) {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	rec, ok := cp.models[modelID]
	if !ok {
		return nil, fmt.Errorf("model %q not found", modelID)
	}
	if !rec.Validated || !rec.Evaluated || !rec.Approved {
		cp.recordAuditLocked(actor, "promote", modelID, "denied", "missing validated/evaluated/approved gates")
		cp.persistLocked()
		return nil, fmt.Errorf("promotion blocked: model %q requires validated=%v evaluated=%v approved=%v", modelID, rec.Validated, rec.Evaluated, rec.Approved)
	}
	if rec.PreviousVersion == "" {
		rec.PreviousVersion = rec.Version
		rec.PreviousSHA256 = rec.SHA256
	}
	rec.State = StateReleased
	rec.DesiredLoaded = true
	rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	cp.recordAuditLocked(actor, "promote", modelID, "ok", fmt.Sprintf("released version=%s", rec.Version))
	cp.persistLocked()
	copyRec := *rec
	return &copyRec, nil
}

func (cp *UMECPControlPlane) Rollback(modelID, actor, reason string) (*ModelRecord, error) {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	rec, ok := cp.models[modelID]
	if !ok {
		return nil, fmt.Errorf("model %q not found", modelID)
	}
	if rec.PreviousVersion == "" {
		return nil, fmt.Errorf("model %q has no previous version to roll back to", modelID)
	}
	prevVer := rec.PreviousVersion
	prevSHA := rec.PreviousSHA256
	rec.Version = prevVer
	rec.SHA256 = prevSHA
	rec.State = StateReleased
	rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	cp.recordAuditLocked(actor, "rollback", modelID, "ok", fmt.Sprintf("rolled back to %s (%s)", prevVer, reason))
	cp.persistLocked()
	copyRec := *rec
	return &copyRec, nil
}

func (cp *UMECPControlPlane) Schedule(nodeID, modelID, format string, requestedMB int) (map[string]any, error) {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	node, ok := cp.nodes[nodeID]
	if !ok {
		return nil, fmt.Errorf("unknown hardware node %q", nodeID)
	}
	formatOK := false
	for _, f := range node.SupportedFormats {
		if strings.EqualFold(f, format) {
			formatOK = true
			break
		}
	}
	if !formatOK {
		cp.recordAuditLocked("scheduler", "schedule", modelID, "blocked", fmt.Sprintf("format %s unsupported on %s", format, nodeID))
		cp.persistLocked()
		return nil, fmt.Errorf("format %q is incompatible with node %q", format, nodeID)
	}
	if node.ReservedMB+requestedMB > node.SafeCeilingMB {
		cp.recordAuditLocked("scheduler", "schedule", modelID, "blocked", fmt.Sprintf("requested %dMB exceeds safe headroom (%d/%dMB)", requestedMB, node.ReservedMB, node.SafeCeilingMB))
		cp.persistLocked()
		return nil, fmt.Errorf("resource safety limit exceeded on %q: reserved %dMB + requested %dMB > safe ceiling %dMB", nodeID, node.ReservedMB, requestedMB, node.SafeCeilingMB)
	}
	node.ReservedMB += requestedMB
	cp.recordAuditLocked("scheduler", "schedule", modelID, "ok", fmt.Sprintf("reserved %dMB on %s", requestedMB, nodeID))
	cp.persistLocked()
	return map[string]any{
		"scheduled":          true,
		"node_id":            nodeID,
		"model_id":           modelID,
		"reserved_mb":        node.ReservedMB,
		"safe_ceiling_mb":    node.SafeCeilingMB,
		"remaining_headroom": node.SafeCeilingMB - node.ReservedMB,
	}, nil
}

// Reconcile compares desired UMECP state against live ProviderRegistry observed state.
func (cp *UMECPControlPlane) Reconcile(registry *ProviderRegistry) []DriftItem {
	cp.mu.Lock()
	defer cp.mu.Unlock()
	drift := make([]DriftItem, 0)
	observed := make(map[string]bool)
	if registry != nil {
		for _, m := range registry.Models() {
			observed[m.ID] = true
		}
		res := registry.ResidencyStats()
		if res.UsedMB > res.BudgetMB {
			drift = append(drift, DriftItem{
				Kind:   "residency_over_budget",
				Detail: fmt.Sprintf("observed residency %dMB exceeds budget %dMB", res.UsedMB, res.BudgetMB),
			})
		}
	}
	for id, rec := range cp.models {
		if (rec.DesiredLoaded || rec.State == StateReleased) && !observed[id] {
			drift = append(drift, DriftItem{
				Kind:    "missing_from_runtime",
				ModelID: id,
				Detail:  fmt.Sprintf("model %q is %s in UMECP but not registered in live evrd ProviderRegistry", id, rec.State),
			})
		}
	}
	sort.Slice(drift, func(i, j int) bool {
		if drift[i].Kind != drift[j].Kind {
			return drift[i].Kind < drift[j].Kind
		}
		return drift[i].ModelID < drift[j].ModelID
	})
	return drift
}

func (cp *UMECPControlPlane) Status(registry *ProviderRegistry) map[string]any {
	drift := cp.Reconcile(registry)
	cp.mu.Lock()
	defer cp.mu.Unlock()
	models := make([]*ModelRecord, 0, len(cp.models))
	for _, m := range cp.models {
		c := *m
		models = append(models, &c)
	}
	sort.Slice(models, func(i, j int) bool { return models[i].ModelID < models[j].ModelID })
	nodes := make([]*NodeRecord, 0, len(cp.nodes))
	for _, n := range cp.nodes {
		c := *n
		nodes = append(nodes, &c)
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i].NodeID < nodes[j].NodeID })
	recentAudit := cp.auditLog
	if len(recentAudit) > 25 {
		recentAudit = recentAudit[len(recentAudit)-25:]
	}
	return map[string]any{
		"schema_version": "1.0.0",
		"generated_at":   time.Now().UTC().Format(time.RFC3339),
		"model_count":    len(models),
		"node_count":     len(nodes),
		"drift_count":    len(drift),
		"models":         models,
		"nodes":          nodes,
		"drift":          drift,
		"audit_log":      recentAudit,
	}
}

func (r *Router) umecpStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, r.umecp.Status(r.registry))
}

func (r *Router) umecpRegisterModel(w http.ResponseWriter, req *http.Request) {
	var body struct {
		ModelRecord
		Actor string `json:"actor,omitempty"`
	}
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid model record JSON", "invalid_request_error")
		return
	}
	saved, err := r.umecp.RegisterModel(body.ModelRecord, body.Actor)
	if err != nil {
		writeError(w, http.StatusConflict, err.Error(), "conflict_error")
		return
	}
	writeJSON(w, http.StatusOK, saved)
}

func (r *Router) umecpTransition(w http.ResponseWriter, req *http.Request) {
	var body StateTransitionRequest
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid transition JSON", "invalid_request_error")
		return
	}
	saved, err := r.umecp.Transition(body.ModelID, body)
	if err != nil {
		writeError(w, http.StatusConflict, err.Error(), "conflict_error")
		return
	}
	writeJSON(w, http.StatusOK, saved)
}

func (r *Router) umecpPromote(w http.ResponseWriter, req *http.Request) {
	var body struct {
		ModelID string `json:"model_id"`
		Actor   string `json:"actor,omitempty"`
	}
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid promote JSON", "invalid_request_error")
		return
	}
	saved, err := r.umecp.Promote(body.ModelID, body.Actor)
	if err != nil {
		writeError(w, http.StatusConflict, err.Error(), "conflict_error")
		return
	}
	writeJSON(w, http.StatusOK, saved)
}

func (r *Router) umecpRollback(w http.ResponseWriter, req *http.Request) {
	var body struct {
		ModelID string `json:"model_id"`
		Actor   string `json:"actor,omitempty"`
		Reason  string `json:"reason,omitempty"`
	}
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid rollback JSON", "invalid_request_error")
		return
	}
	saved, err := r.umecp.Rollback(body.ModelID, body.Actor, body.Reason)
	if err != nil {
		writeError(w, http.StatusConflict, err.Error(), "conflict_error")
		return
	}
	writeJSON(w, http.StatusOK, saved)
}

func (r *Router) umecpReconcile(w http.ResponseWriter, _ *http.Request) {
	drift := r.umecp.Reconcile(r.registry)
	writeJSON(w, http.StatusOK, map[string]any{
		"drift_count": len(drift),
		"drift":       drift,
	})
}

func (r *Router) umecpSchedule(w http.ResponseWriter, req *http.Request) {
	var body struct {
		NodeID      string `json:"node_id"`
		ModelID     string `json:"model_id"`
		Format      string `json:"format"`
		RequestedMB int    `json:"requested_mb"`
	}
	if err := decodeBody(w, req, &body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid schedule JSON", "invalid_request_error")
		return
	}
	res, err := r.umecp.Schedule(body.NodeID, body.ModelID, body.Format, body.RequestedMB)
	if err != nil {
		writeError(w, http.StatusConflict, err.Error(), "conflict_error")
		return
	}
	writeJSON(w, http.StatusOK, res)
}
