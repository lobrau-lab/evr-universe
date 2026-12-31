package genesis

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"
)

var (
	ErrUnsupportedEventVersion = errors.New("unsupported PEP event_version during projection rebuild")
	ErrUninterpretableEvent    = errors.New("uninterpretable GEX/PEP event during projection rebuild")
	ErrProjectionMismatch      = errors.New("projection state does not match authoritative PEP events")
)

// ProjectionRebuildReport summarizes an atomic projection rebuild from PEP/1.0 events.
type ProjectionRebuildReport struct {
	EventsProcessed    int
	LastSequence       int64
	GraphsRebuilt      int
	TasksRebuilt       int
	AttemptsRebuilt    int
	LeasesRebuilt      int
	ManifestsRebuilt   int
	AttemptMetaRebuilt int
	MaxFencingToken    int64
}

// ResultManifest is an immutable, CAS-stored manifest binding a task attempt, fencing token,
// result hash, and optional artifact digest.
type ResultManifest struct {
	ManifestVersion string `json:"manifest_version"`
	TaskPK          string `json:"task_pk"`
	AttemptID       string `json:"attempt_id"`
	FencingToken    int64  `json:"fencing_token"`
	ArtifactRef     string `json:"artifact_ref,omitempty"`
	ResultHash      string `json:"result_hash"`
	CreatedAt       string `json:"created_at"`
}

// CASGCReport summarizes a retention-safe CAS orphan garbage-collection pass.
type CASGCReport struct {
	Scanned            int
	Referenced         int
	OrphansFound       int
	Collected          int
	SkippedByRetention int
}

type reducedGraph struct {
	GraphID       string
	Revision      int
	SeedID        string
	GraphHash     string
	Status        string
	CanonicalJSON string
	TopoOrderJSON string
	CreatedAt     string
	UpdatedAt     string
}

type reducedTask struct {
	TaskPK             string
	GraphID            string
	Revision           int
	NodeID             string
	NodeType           string
	Agent              string
	DependsOnJSON      string
	MaxAttempts        int
	TimeoutMS          int64
	Status             string
	AttemptCount       int
	ActiveAttemptID    string
	ActiveFencingToken int64
	WinningAttemptID   string
	ResultArtifactRef  string
	ResultJSON         string
	LastError          string
	UpdatedAt          string
}

type reducedAttempt struct {
	AttemptID      string
	TaskPK         string
	GraphID        string
	Revision       int
	NodeID         string
	AttemptNo      int
	WorkerID       string
	FencingToken   int64
	IdempotencyKey string
	Status         string
	ArtifactRef    string
	ResultJSON     string
	ErrorMsg       string
	StartedAt      string
	FinishedAt     string
}

type reducedLease struct {
	LeaseID      string
	AttemptID    string
	TaskPK       string
	WorkerID     string
	FencingToken int64
	Status       string
	AcquiredAtNS int64
	ExpiresAtNS  int64
	UpdatedAtNS  int64
}

type reducedManifest struct {
	ManifestDigest string
	TaskPK         string
	AttemptID      string
	FencingToken   int64
	ArtifactRef    string
	ResultHash     string
	CreatedAt      string
}

type reducedAttemptMeta struct {
	AttemptID    string
	FailureClass string
	BootEpoch    string
}

type reducedState struct {
	graphs          map[string]*reducedGraph
	tasks           map[string]*reducedTask
	attempts        map[string]*reducedAttempt
	leases          map[string]*reducedLease
	manifests       map[string]*reducedManifest
	attemptMeta     map[string]*reducedAttemptMeta
	maxFencingToken int64
	lastSequence    int64
	eventsProcessed int
}

func reducePEPEventsLocked(db *sqliteDB) (*reducedState, error) {
	rows, err := db.queryLocked("SELECT sequence, previous_hash, event_hash, canonical_json FROM pep_events ORDER BY sequence ASC;")
	if err != nil {
		return nil, err
	}

	st := &reducedState{
		graphs:      make(map[string]*reducedGraph),
		tasks:       make(map[string]*reducedTask),
		attempts:    make(map[string]*reducedAttempt),
		leases:      make(map[string]*reducedLease),
		manifests:   make(map[string]*reducedManifest),
		attemptMeta: make(map[string]*reducedAttemptMeta),
	}

	var expectedSeq int64 = 1
	var expectedPrev *string
	for _, row := range rows {
		seq := row[0].(int64)
		if seq != expectedSeq {
			return nil, fmt.Errorf("sequence gap during rebuild: got %d, want %d", seq, expectedSeq)
		}
		var ev EventEnvelope
		if err := json.Unmarshal([]byte(row[3].(string)), &ev); err != nil {
			return nil, fmt.Errorf("corrupt canonical_json at sequence %d: %w", seq, err)
		}
		if ev.Sequence != seq {
			return nil, fmt.Errorf("sequence column/body mismatch at %d: body=%d", seq, ev.Sequence)
		}
		if err := ValidateEventEnvelope(ev, expectedPrev); err != nil {
			return nil, fmt.Errorf("hash-chain verification failed at sequence %d: %w", seq, err)
		}
		storedHash := row[2].(string)
		if ev.Integrity.EventHash != storedHash {
			return nil, fmt.Errorf("event_hash column mismatch at sequence %d: col=%q body=%q", seq, storedHash, ev.Integrity.EventHash)
		}
		if ev.EventVersion != "1.0.0" {
			return nil, fmt.Errorf("%w: sequence %d has event_version %q", ErrUnsupportedEventVersion, seq, ev.EventVersion)
		}

		if err := applyEventToState(st, ev); err != nil {
			return nil, fmt.Errorf("sequence %d (%s): %w", seq, ev.EventType, err)
		}

		h := storedHash
		expectedPrev = &h
		st.lastSequence = seq
		st.eventsProcessed++
		expectedSeq++
	}
	return st, nil
}

func payloadStr(m map[string]any, key string) string {
	v, ok := m[key]
	if !ok || v == nil {
		return ""
	}
	s, _ := v.(string)
	return s
}

func payloadInt64(m map[string]any, key string) int64 {
	v, ok := m[key]
	if !ok || v == nil {
		return 0
	}
	switch n := v.(type) {
	case float64:
		return int64(n)
	case int64:
		return n
	case int:
		return int64(n)
	default:
		return 0
	}
}

func parseRFC3339NS(s string) int64 {
	if s == "" {
		return 0
	}
	t, err := time.Parse(time.RFC3339Nano, s)
	if err != nil {
		return 0
	}
	return t.UTC().UnixNano()
}

func applyEventToState(st *reducedState, ev EventEnvelope) error {
	ts := ev.Timestamp.RecordedAt
	tsNS := parseRFC3339NS(ts)
	p := ev.Payload

	switch ev.EventType {
	case "task.graph.committed":
		canonicalGraph := payloadStr(p, "canonical_graph")
		if canonicalGraph == "" {
			return fmt.Errorf("%w: task.graph.committed missing canonical_graph", ErrUninterpretableEvent)
		}
		var g Graph
		if err := json.Unmarshal([]byte(canonicalGraph), &g); err != nil {
			return fmt.Errorf("%w: invalid canonical_graph: %v", ErrUninterpretableEvent, err)
		}
		topoOrder, err := ValidateGraph(g)
		if err != nil {
			return fmt.Errorf("%w: invalid graph: %v", ErrUninterpretableEvent, err)
		}
		topoJSON, err := marshalCanonical(topoOrder)
		if err != nil {
			return err
		}
		gk := graphKey(g.GraphID, g.Revision)
		st.graphs[gk] = &reducedGraph{
			GraphID:       g.GraphID,
			Revision:      g.Revision,
			SeedID:        g.SeedID,
			GraphHash:     payloadStr(p, "graph_hash"),
			Status:        "active",
			CanonicalJSON: canonicalGraph,
			TopoOrderJSON: topoJSON,
			CreatedAt:     ts,
			UpdatedAt:     ts,
		}
		nodesByID := make(map[string]GraphNode, len(g.Nodes))
		for _, n := range g.Nodes {
			nodesByID[n.ID] = n
		}
		for _, nodeID := range topoOrder {
			n := nodesByID[nodeID]
			deps := n.DependsOn
			if deps == nil {
				deps = []string{}
			}
			depsJSON, _ := marshalCanonical(deps)
			initStatus := "pending"
			if len(deps) == 0 {
				initStatus = "ready"
			}
			pk := makeTaskPK(g.GraphID, g.Revision, n.ID)
			st.tasks[pk] = &reducedTask{
				TaskPK:        pk,
				GraphID:       g.GraphID,
				Revision:      g.Revision,
				NodeID:        n.ID,
				NodeType:      n.Type,
				Agent:         n.Agent,
				DependsOnJSON: depsJSON,
				MaxAttempts:   n.Retry.MaxAttempts,
				TimeoutMS:     n.TimeoutMS,
				Status:        initStatus,
				UpdatedAt:     ts,
			}
		}

	case "execution.started":
		taskPK := payloadStr(p, "task_pk")
		attemptID := payloadStr(p, "attempt_id")
		leaseID := payloadStr(p, "lease_id")
		workerID := payloadStr(p, "worker_id")
		idemKey := payloadStr(p, "idempotency_key")
		token := payloadInt64(p, "fencing_token")
		attemptNo := int(payloadInt64(p, "attempt_no"))
		expNS := parseRFC3339NS(payloadStr(p, "expires_at"))

		t, ok := st.tasks[taskPK]
		if !ok {
			return fmt.Errorf("%w: execution.started references unknown task %q", ErrUninterpretableEvent, taskPK)
		}
		if token > st.maxFencingToken {
			st.maxFencingToken = token
		}
		t.Status = "running"
		t.AttemptCount = attemptNo
		t.ActiveAttemptID = attemptID
		t.ActiveFencingToken = token
		t.UpdatedAt = ts

		st.attempts[attemptID] = &reducedAttempt{
			AttemptID:      attemptID,
			TaskPK:         taskPK,
			GraphID:        t.GraphID,
			Revision:       t.Revision,
			NodeID:         t.NodeID,
			AttemptNo:      attemptNo,
			WorkerID:       workerID,
			FencingToken:   token,
			IdempotencyKey: idemKey,
			Status:         "running",
			StartedAt:      ts,
		}
		st.leases[leaseID] = &reducedLease{
			LeaseID:      leaseID,
			AttemptID:    attemptID,
			TaskPK:       taskPK,
			WorkerID:     workerID,
			FencingToken: token,
			Status:       "active",
			AcquiredAtNS: tsNS,
			ExpiresAtNS:  expNS,
			UpdatedAtNS:  tsNS,
		}

	case "task.lease.renewed":
		leaseID := payloadStr(p, "lease_id")
		if l, ok := st.leases[leaseID]; ok {
			l.Status = "renewed"
			l.ExpiresAtNS = parseRFC3339NS(payloadStr(p, "expires_at"))
			l.UpdatedAtNS = tsNS
		}

	case "execution.completed":
		taskPK := payloadStr(p, "task_pk")
		attemptID := payloadStr(p, "attempt_id")
		artRef := payloadStr(p, "artifact_ref")
		resJSON := payloadStr(p, "result_json")
		t, ok := st.tasks[taskPK]
		if !ok {
			return fmt.Errorf("%w: execution.completed references unknown task %q", ErrUninterpretableEvent, taskPK)
		}
		t.Status = "succeeded"
		t.ActiveAttemptID = ""
		t.WinningAttemptID = attemptID
		t.ResultArtifactRef = artRef
		t.ResultJSON = resJSON
		t.UpdatedAt = ts
		if a, ok := st.attempts[attemptID]; ok {
			a.Status = "succeeded"
			a.ArtifactRef = artRef
			a.ResultJSON = resJSON
			a.FinishedAt = ts
		}
		for _, l := range st.leases {
			if l.AttemptID == attemptID {
				l.Status = "released"
				l.UpdatedAtNS = tsNS
			}
		}
		promoteReducedTasks(st, t.GraphID, t.Revision, ts)

	case "execution.failed":
		taskPK := payloadStr(p, "task_pk")
		attemptID := payloadStr(p, "attempt_id")
		errMsg := payloadStr(p, "error")
		failClass := payloadStr(p, "failure_class")
		bootEpoch := payloadStr(p, "boot_epoch")
		if bootEpoch == "" {
			bootEpoch = "local"
		}
		t, ok := st.tasks[taskPK]
		if !ok {
			return fmt.Errorf("%w: execution.failed references unknown task %q", ErrUninterpretableEvent, taskPK)
		}
		if a, ok := st.attempts[attemptID]; ok {
			a.Status = "failed"
			a.ErrorMsg = errMsg
			a.FinishedAt = ts
		}
		if failClass != "" {
			st.attemptMeta[attemptID] = &reducedAttemptMeta{
				AttemptID:    attemptID,
				FailureClass: failClass,
				BootEpoch:    bootEpoch,
			}
		}
		for _, l := range st.leases {
			if l.AttemptID == attemptID {
				l.Status = "released"
				l.UpdatedAtNS = tsNS
			}
		}
		nonRetryable := failClass == string(FailurePermanent) || failClass == string(FailurePolicy)
		if nonRetryable || t.AttemptCount >= t.MaxAttempts {
			t.Status = "failed"
			t.ActiveAttemptID = ""
			t.LastError = errMsg
			t.UpdatedAt = ts
			blockReducedDependents(st, t.GraphID, t.Revision, t.NodeID, ts)
		} else {
			t.LastError = errMsg
			t.UpdatedAt = ts
		}

	case "task.lease.expired":
		leaseID := payloadStr(p, "lease_id")
		attemptID := payloadStr(p, "attempt_id")
		taskPK := payloadStr(p, "task_pk")
		if l, ok := st.leases[leaseID]; ok {
			l.Status = "expired"
			l.UpdatedAtNS = tsNS
		}
		if a, ok := st.attempts[attemptID]; ok && (a.Status == "leased" || a.Status == "running") {
			a.Status = "expired"
			a.ErrorMsg = "lease_expired"
			a.FinishedAt = ts
		}
		if t, ok := st.tasks[taskPK]; ok && t.AttemptCount >= t.MaxAttempts && t.Status == "running" {
			t.Status = "failed"
			t.ActiveAttemptID = ""
			t.LastError = "max_attempts_exceeded_after_lease_expiry"
			t.UpdatedAt = ts
			blockReducedDependents(st, t.GraphID, t.Revision, t.NodeID, ts)
		}

	case "task.requeued":
		taskPK := payloadStr(p, "task_pk")
		if t, ok := st.tasks[taskPK]; ok {
			t.Status = "ready"
			t.ActiveAttemptID = ""
			if r := payloadStr(p, "reason"); r != "" {
				t.LastError = r
			}
			t.UpdatedAt = ts
		}

	case "task.graph.canceled":
		gid := payloadStr(p, "graph_id")
		rev := int(payloadInt64(p, "revision"))
		reason := payloadStr(p, "reason")
		if g, ok := st.graphs[graphKey(gid, rev)]; ok && g.Status == "active" {
			g.Status = "canceled"
			g.UpdatedAt = ts
		}
		for _, l := range st.leases {
			if t, ok := st.tasks[l.TaskPK]; ok && t.GraphID == gid && t.Revision == rev && (l.Status == "active" || l.Status == "renewed") {
				l.Status = "revoked"
				l.UpdatedAtNS = tsNS
			}
		}
		for _, a := range st.attempts {
			if a.GraphID == gid && a.Revision == rev && (a.Status == "leased" || a.Status == "running") {
				a.Status = "canceled"
				a.ErrorMsg = reason
				a.FinishedAt = ts
			}
		}
		for _, t := range st.tasks {
			if t.GraphID == gid && t.Revision == rev && (t.Status == "pending" || t.Status == "ready" || t.Status == "running") {
				t.Status = "canceled"
				t.ActiveAttemptID = ""
				t.LastError = reason
				t.UpdatedAt = ts
			}
		}

	case "task.graph.completed", "task.graph.failed":
		gid := payloadStr(p, "graph_id")
		rev := int(payloadInt64(p, "revision"))
		status := payloadStr(p, "status")
		if g, ok := st.graphs[graphKey(gid, rev)]; ok {
			g.Status = status
			g.UpdatedAt = ts
		}

	case "task.blocked":
		taskPK := payloadStr(p, "task_pk")
		if t, ok := st.tasks[taskPK]; ok {
			t.Status = "blocked"
			if dep := payloadStr(p, "failed_prerequisite"); dep != "" {
				t.LastError = "prerequisite_failed:" + dep
			}
			t.UpdatedAt = ts
		}

	case "task.result_manifest.recorded":
		digest := payloadStr(p, "manifest_digest")
		taskPK := payloadStr(p, "task_pk")
		attemptID := payloadStr(p, "attempt_id")
		resHash := payloadStr(p, "result_hash")
		if digest == "" || taskPK == "" || attemptID == "" || resHash == "" {
			return fmt.Errorf("%w: task.result_manifest.recorded missing required fields", ErrUninterpretableEvent)
		}
		createdAt := payloadStr(p, "created_at")
		if createdAt == "" {
			createdAt = ts
		}
		st.manifests[digest] = &reducedManifest{
			ManifestDigest: digest,
			TaskPK:         taskPK,
			AttemptID:      attemptID,
			FencingToken:   payloadInt64(p, "fencing_token"),
			ArtifactRef:    payloadStr(p, "artifact_ref"),
			ResultHash:     resHash,
			CreatedAt:      createdAt,
		}

	case "execution.stale_result.rejected":
		attemptID := payloadStr(p, "attempt_id")
		if a, ok := st.attempts[attemptID]; ok && (a.Status == "running" || a.Status == "leased" || a.Status == "expired") {
			if payloadStr(p, "reason") == "task_or_graph_canceled" {
				a.Status = "canceled"
			} else {
				a.Status = "rejected_stale"
				a.ErrorMsg = "stale_fencing_token"
			}
			a.FinishedAt = ts
		}

	default:
		// Non-scheduler domain events (authority.*, observation.*, knowledge.*, cognition.*) do not mutate GEX projections.
		// Unknown task.* or execution.* events MUST fail closed rather than silently skipping.
		if strings.HasPrefix(ev.EventType, "task.") || strings.HasPrefix(ev.EventType, "execution.") {
			return fmt.Errorf("%w: unsupported scheduler event_type %q", ErrUninterpretableEvent, ev.EventType)
		}
	}
	return nil
}

func promoteReducedTasks(st *reducedState, graphID string, revision int, ts string) {
	statusByNode := make(map[string]string)
	for _, t := range st.tasks {
		if t.GraphID == graphID && t.Revision == revision {
			statusByNode[t.NodeID] = t.Status
		}
	}
	for _, t := range st.tasks {
		if t.GraphID != graphID || t.Revision != revision || t.Status != "pending" {
			continue
		}
		var deps []string
		_ = json.Unmarshal([]byte(t.DependsOnJSON), &deps)
		ok := true
		for _, dep := range deps {
			if statusByNode[dep] != "succeeded" {
				ok = false
				break
			}
		}
		if ok {
			t.Status = "ready"
			t.UpdatedAt = ts
		}
	}
}

func blockReducedDependents(st *reducedState, graphID string, revision int, failedNodeID string, ts string) {
	blocked := map[string]bool{failedNodeID: true}
	changed := true
	for changed {
		changed = false
		for _, t := range st.tasks {
			if t.GraphID != graphID || t.Revision != revision || blocked[t.NodeID] {
				continue
			}
			if t.Status != "pending" && t.Status != "ready" {
				continue
			}
			var deps []string
			_ = json.Unmarshal([]byte(t.DependsOnJSON), &deps)
			for _, dep := range deps {
				if blocked[dep] {
					t.Status = "blocked"
					t.LastError = "prerequisite_failed:" + dep
					t.UpdatedAt = ts
					blocked[t.NodeID] = true
					changed = true
					break
				}
			}
		}
	}
}

// RebuildProjectionsFromPEP validates the authoritative PEP hash chain, deterministically reduces
// all committed events, atomically replaces GEX projection tables, updates pep_checkpoints,
// and verifies consistency before committing. Fails closed on any unsupported event version or corruption.
func (s *Scheduler) RebuildProjectionsFromPEP() (ProjectionRebuildReport, error) {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return ProjectionRebuildReport{}, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	st, err := reducePEPEventsLocked(s.pep.db)
	if err != nil {
		return ProjectionRebuildReport{}, err
	}

	// Atomically clear and reconstruct all GEX projection tables in FK-safe order.
	for _, stmt := range []string{
		"DELETE FROM gex_result_manifests;",
		"DELETE FROM gex_attempt_meta;",
		"DELETE FROM gex_leases;",
		"DELETE FROM gex_attempts;",
		"DELETE FROM gex_tasks;",
		"DELETE FROM gex_graphs;",
	} {
		if err := s.pep.db.execLocked(stmt); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	graphKeys := make([]string, 0, len(st.graphs))
	for k := range st.graphs {
		graphKeys = append(graphKeys, k)
	}
	sort.Strings(graphKeys)
	for _, k := range graphKeys {
		g := st.graphs[k]
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_graphs (graph_id, revision, seed_id, graph_hash, status, canonical_json, topo_order_json, created_at, updated_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);`,
			g.GraphID, g.Revision, g.SeedID, g.GraphHash, g.Status, g.CanonicalJSON, g.TopoOrderJSON, g.CreatedAt, g.UpdatedAt,
		); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	taskKeys := make([]string, 0, len(st.tasks))
	for k := range st.tasks {
		taskKeys = append(taskKeys, k)
	}
	sort.Strings(taskKeys)
	for _, k := range taskKeys {
		t := st.tasks[k]
		var activeAtt, winAtt, artRef, resJSON, lastErr any
		if t.ActiveAttemptID != "" {
			activeAtt = t.ActiveAttemptID
		}
		if t.WinningAttemptID != "" {
			winAtt = t.WinningAttemptID
		}
		if t.ResultArtifactRef != "" {
			artRef = t.ResultArtifactRef
		}
		if t.ResultJSON != "" {
			resJSON = t.ResultJSON
		}
		if t.LastError != "" {
			lastErr = t.LastError
		}
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_tasks (task_pk, graph_id, revision, node_id, node_type, agent, depends_on_json, max_attempts, timeout_ms, status, attempt_count, active_attempt_id, active_fencing_token, winning_attempt_id, result_artifact_ref, result_json, last_error, updated_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);`,
			t.TaskPK, t.GraphID, t.Revision, t.NodeID, t.NodeType, t.Agent, t.DependsOnJSON,
			t.MaxAttempts, t.TimeoutMS, t.Status, t.AttemptCount, activeAtt, t.ActiveFencingToken,
			winAtt, artRef, resJSON, lastErr, t.UpdatedAt,
		); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	attemptKeys := make([]string, 0, len(st.attempts))
	for k := range st.attempts {
		attemptKeys = append(attemptKeys, k)
	}
	sort.Strings(attemptKeys)
	for _, k := range attemptKeys {
		a := st.attempts[k]
		var artRef, resJSON, errMsg, finAt any
		if a.ArtifactRef != "" {
			artRef = a.ArtifactRef
		}
		if a.ResultJSON != "" {
			resJSON = a.ResultJSON
		}
		if a.ErrorMsg != "" {
			errMsg = a.ErrorMsg
		}
		if a.FinishedAt != "" {
			finAt = a.FinishedAt
		}
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_attempts (attempt_id, task_pk, graph_id, revision, node_id, attempt_no, worker_id, fencing_token, idempotency_key, status, artifact_ref, result_json, error_msg, started_at, finished_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);`,
			a.AttemptID, a.TaskPK, a.GraphID, a.Revision, a.NodeID, a.AttemptNo, a.WorkerID,
			a.FencingToken, a.IdempotencyKey, a.Status, artRef, resJSON, errMsg, a.StartedAt, finAt,
		); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	leaseKeys := make([]string, 0, len(st.leases))
	for k := range st.leases {
		leaseKeys = append(leaseKeys, k)
	}
	sort.Strings(leaseKeys)
	for _, k := range leaseKeys {
		l := st.leases[k]
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_leases (lease_id, attempt_id, task_pk, worker_id, fencing_token, status, acquired_at_ns, expires_at_ns, updated_at_ns)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);`,
			l.LeaseID, l.AttemptID, l.TaskPK, l.WorkerID, l.FencingToken, l.Status,
			l.AcquiredAtNS, l.ExpiresAtNS, l.UpdatedAtNS,
		); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	metaKeys := make([]string, 0, len(st.attemptMeta))
	for k := range st.attemptMeta {
		metaKeys = append(metaKeys, k)
	}
	sort.Strings(metaKeys)
	for _, k := range metaKeys {
		m := st.attemptMeta[k]
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_attempt_meta (attempt_id, failure_class, boot_epoch) VALUES (?, ?, ?);`,
			m.AttemptID, m.FailureClass, m.BootEpoch,
		); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	manKeys := make([]string, 0, len(st.manifests))
	for k := range st.manifests {
		manKeys = append(manKeys, k)
	}
	sort.Strings(manKeys)
	for _, k := range manKeys {
		m := st.manifests[k]
		var artVal any
		if m.ArtifactRef != "" {
			artVal = m.ArtifactRef
		}
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_result_manifests (manifest_digest, task_pk, attempt_id, fencing_token, artifact_ref, result_hash, created_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?);`,
			m.ManifestDigest, m.TaskPK, m.AttemptID, m.FencingToken, artVal, m.ResultHash, m.CreatedAt,
		); err != nil {
			return ProjectionRebuildReport{}, err
		}
	}

	if err := s.pep.db.execLocked(
		"UPDATE gex_fencing_seq SET next_token = ? WHERE id = 1;",
		st.maxFencingToken+1,
	); err != nil {
		return ProjectionRebuildReport{}, err
	}

	if err := s.pep.db.execLocked(
		`INSERT INTO pep_checkpoints (consumer_id, last_sequence, updated_at)
		 VALUES ('gex_projection_rebuilder', ?, ?)
		 ON CONFLICT(consumer_id) DO UPDATE SET last_sequence = excluded.last_sequence, updated_at = excluded.updated_at;`,
		st.lastSequence, s.now().Format(time.RFC3339Nano),
	); err != nil {
		return ProjectionRebuildReport{}, err
	}

	if err := verifyProjectionConsistencyLocked(s.pep.db, st); err != nil {
		return ProjectionRebuildReport{}, err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return ProjectionRebuildReport{}, err
	}
	committed = true

	return ProjectionRebuildReport{
		EventsProcessed:    st.eventsProcessed,
		LastSequence:       st.lastSequence,
		GraphsRebuilt:      len(st.graphs),
		TasksRebuilt:       len(st.tasks),
		AttemptsRebuilt:    len(st.attempts),
		LeasesRebuilt:      len(st.leases),
		ManifestsRebuilt:   len(st.manifests),
		AttemptMetaRebuilt: len(st.attemptMeta),
		MaxFencingToken:    st.maxFencingToken,
	}, nil
}

// VerifyProjectionConsistency checks that live SQLite GEX projection tables match
// a fresh deterministic reduction of the authoritative PEP/1.0 event journal.
func (s *Scheduler) VerifyProjectionConsistency() error {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	st, err := reducePEPEventsLocked(s.pep.db)
	if err != nil {
		return err
	}
	return verifyProjectionConsistencyLocked(s.pep.db, st)
}

func verifyProjectionConsistencyLocked(db *sqliteDB, expected *reducedState) error {
	gRows, err := db.queryLocked("SELECT graph_id, revision, status FROM gex_graphs;")
	if err != nil {
		return err
	}
	if len(gRows) != len(expected.graphs) {
		return fmt.Errorf("%w: graph count %d != expected %d", ErrProjectionMismatch, len(gRows), len(expected.graphs))
	}
	for _, r := range gRows {
		gk := graphKey(r[0].(string), int(r[1].(int64)))
		exp, ok := expected.graphs[gk]
		if !ok || exp.Status != r[2].(string) {
			return fmt.Errorf("%w: graph %s status %v != expected %+v", ErrProjectionMismatch, gk, r[2], exp)
		}
	}

	tRows, err := db.queryLocked("SELECT task_pk, status, attempt_count, COALESCE(winning_attempt_id, ''), COALESCE(result_artifact_ref, '') FROM gex_tasks;")
	if err != nil {
		return err
	}
	if len(tRows) != len(expected.tasks) {
		return fmt.Errorf("%w: task count %d != expected %d", ErrProjectionMismatch, len(tRows), len(expected.tasks))
	}
	for _, r := range tRows {
		pk := r[0].(string)
		exp, ok := expected.tasks[pk]
		if !ok ||
			exp.Status != r[1].(string) ||
			exp.AttemptCount != int(r[2].(int64)) ||
			exp.WinningAttemptID != r[3].(string) ||
			exp.ResultArtifactRef != r[4].(string) {
			return fmt.Errorf("%w: task %s diverged from PEP reduction", ErrProjectionMismatch, pk)
		}
	}

	aRows, err := db.queryLocked("SELECT attempt_id, status, worker_id, fencing_token, COALESCE(artifact_ref, '') FROM gex_attempts;")
	if err != nil {
		return err
	}
	if len(aRows) != len(expected.attempts) {
		return fmt.Errorf("%w: attempt count %d != expected %d", ErrProjectionMismatch, len(aRows), len(expected.attempts))
	}
	for _, r := range aRows {
		aid := r[0].(string)
		exp, ok := expected.attempts[aid]
		if !ok ||
			exp.Status != r[1].(string) ||
			exp.WorkerID != r[2].(string) ||
			exp.FencingToken != r[3].(int64) ||
			exp.ArtifactRef != r[4].(string) {
			return fmt.Errorf("%w: attempt %s diverged from PEP reduction", ErrProjectionMismatch, aid)
		}
	}

	lRows, err := db.queryLocked("SELECT lease_id, attempt_id, task_pk, worker_id, fencing_token, status FROM gex_leases;")
	if err != nil {
		return err
	}
	if len(lRows) != len(expected.leases) {
		return fmt.Errorf("%w: lease count %d != expected %d", ErrProjectionMismatch, len(lRows), len(expected.leases))
	}
	for _, r := range lRows {
		lid := r[0].(string)
		exp, ok := expected.leases[lid]
		if !ok ||
			exp.AttemptID != r[1].(string) ||
			exp.TaskPK != r[2].(string) ||
			exp.WorkerID != r[3].(string) ||
			exp.FencingToken != r[4].(int64) ||
			exp.Status != r[5].(string) {
			return fmt.Errorf("%w: lease %s diverged from PEP reduction", ErrProjectionMismatch, lid)
		}
	}

	seqRows, err := db.queryLocked("SELECT next_token FROM gex_fencing_seq WHERE id = 1;")
	if err != nil {
		return err
	}
	if len(seqRows) != 1 || seqRows[0][0].(int64) < expected.maxFencingToken+1 {
		return fmt.Errorf("%w: gex_fencing_seq %v < expected %d", ErrProjectionMismatch, seqRows, expected.maxFencingToken+1)
	}

	mRows, err := db.queryLocked("SELECT manifest_digest, task_pk, attempt_id, fencing_token, COALESCE(artifact_ref, ''), result_hash FROM gex_result_manifests;")
	if err != nil {
		return err
	}
	if len(mRows) != len(expected.manifests) {
		return fmt.Errorf("%w: manifest count %d != expected %d", ErrProjectionMismatch, len(mRows), len(expected.manifests))
	}
	for _, r := range mRows {
		md := r[0].(string)
		exp, ok := expected.manifests[md]
		if !ok ||
			exp.TaskPK != r[1].(string) ||
			exp.AttemptID != r[2].(string) ||
			exp.FencingToken != r[3].(int64) ||
			exp.ArtifactRef != r[4].(string) ||
			exp.ResultHash != r[5].(string) {
			return fmt.Errorf("%w: manifest %s diverged from PEP reduction", ErrProjectionMismatch, md)
		}
	}

	metaRows, err := db.queryLocked("SELECT attempt_id, COALESCE(failure_class, ''), boot_epoch FROM gex_attempt_meta;")
	if err != nil {
		return err
	}
	if len(metaRows) != len(expected.attemptMeta) {
		return fmt.Errorf("%w: attempt_meta count %d != expected %d", ErrProjectionMismatch, len(metaRows), len(expected.attemptMeta))
	}
	for _, r := range metaRows {
		aid := r[0].(string)
		exp, ok := expected.attemptMeta[aid]
		if !ok || exp.FailureClass != r[1].(string) || exp.BootEpoch != r[2].(string) {
			return fmt.Errorf("%w: attempt_meta %s diverged from PEP reduction", ErrProjectionMismatch, aid)
		}
	}
	return nil
}

// PutResultManifest writes an immutable JSON ResultManifest to CAS, records it in gex_result_manifests,
// and atomically appends a task.result_manifest.recorded PEP/1.0 event so projection rebuilds are lossless.
func (s *Scheduler) PutResultManifest(lease Lease, result map[string]any, artifactRef string) (ResultManifest, string, error) {
	if s.cas == nil {
		return ResultManifest{}, "", errors.New("CASStore is required to store result manifests")
	}
	if result == nil {
		result = map[string]any{}
	}
	resJSON, err := marshalCanonical(result)
	if err != nil {
		return ResultManifest{}, "", err
	}
	sum := sha256.Sum256([]byte(resJSON))
	resHash := "sha256:" + hex.EncodeToString(sum[:])

	now := s.now()
	manifest := ResultManifest{
		ManifestVersion: "1.0",
		TaskPK:          lease.TaskPK,
		AttemptID:       lease.AttemptID,
		FencingToken:    lease.FencingToken,
		ArtifactRef:     artifactRef,
		ResultHash:      resHash,
		CreatedAt:       now.Format(time.RFC3339Nano),
	}
	manifestJSON, err := marshalCanonical(manifest)
	if err != nil {
		return ResultManifest{}, "", err
	}

	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	manifestDigest, err := s.cas.Put([]byte(manifestJSON))
	if err != nil {
		return ResultManifest{}, "", err
	}

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return ResultManifest{}, "", err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	var artVal any
	if artifactRef != "" {
		artVal = artifactRef
	}
	if err := s.pep.db.execLocked(
		`INSERT OR REPLACE INTO gex_result_manifests (manifest_digest, task_pk, attempt_id, fencing_token, artifact_ref, result_hash, created_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?);`,
		manifestDigest, lease.TaskPK, lease.AttemptID, lease.FencingToken, artVal, resHash, manifest.CreatedAt,
	); err != nil {
		return ResultManifest{}, "", err
	}

	refs := []string{manifestDigest}
	if artifactRef != "" && sha256PrefixPattern.MatchString(artifactRef) {
		refs = append(refs, artifactRef)
	}
	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("manifest-%s-%d", lease.AttemptID, s.nextEventSeq()),
		"task.result_manifest.recorded",
		lease.GraphID,
		lease.NodeID,
		"OBSERVED",
		map[string]any{
			"manifest_digest": manifestDigest,
			"task_pk":         lease.TaskPK,
			"attempt_id":      lease.AttemptID,
			"fencing_token":   lease.FencingToken,
			"artifact_ref":    artifactRef,
			"result_hash":     resHash,
			"created_at":      manifest.CreatedAt,
		},
		refs,
		now,
	)
	if _, err := s.pep.appendLocked(ev); err != nil {
		return ResultManifest{}, "", err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return ResultManifest{}, "", err
	}
	committed = true
	return manifest, manifestDigest, nil
}

// PinCASArtifact records a durable retention pin in gex_cas_pins protecting digest from GC.
func (s *Scheduler) PinCASArtifact(digest, reason, pinnedBy string) error {
	if !sha256PrefixPattern.MatchString(digest) {
		return fmt.Errorf("invalid CAS digest %q", digest)
	}
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	return s.pep.db.execLocked(
		`INSERT OR REPLACE INTO gex_cas_pins (digest, reason, pinned_by, pinned_at) VALUES (?, ?, ?, ?);`,
		digest, reason, pinnedBy, s.now().Format(time.RFC3339Nano),
	)
}

// UnpinCASArtifact removes a durable retention pin from gex_cas_pins.
func (s *Scheduler) UnpinCASArtifact(digest string) error {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	return s.pep.db.execLocked(`DELETE FROM gex_cas_pins WHERE digest = ?;`, digest)
}

// PutPinnedCASArtifact atomically publishes a CAS artifact and records its durable pin under s.pep.db.mu,
// preventing any TOCTOU race with concurrent zero-retention CAS garbage collection.
func (s *Scheduler) PutPinnedCASArtifact(data []byte, reason, pinnedBy string) (string, error) {
	if s.cas == nil {
		return "", errors.New("CASStore is required")
	}
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	digest, err := s.cas.Put(data)
	if err != nil {
		return "", err
	}
	if err := s.pep.db.execLocked(
		`INSERT OR REPLACE INTO gex_cas_pins (digest, reason, pinned_by, pinned_at) VALUES (?, ?, ?, ?);`,
		digest, reason, pinnedBy, s.now().Format(time.RFC3339Nano),
	); err != nil {
		return "", err
	}
	return digest, nil
}

func collectReferencedCASDigestsLocked(db *sqliteDB) (map[string]bool, error) {
	referenced := make(map[string]bool)

	taskRows, err := db.queryLocked(`SELECT DISTINCT result_artifact_ref FROM gex_tasks WHERE result_artifact_ref IS NOT NULL AND result_artifact_ref != '';`)
	if err != nil {
		return nil, err
	}
	for _, r := range taskRows {
		referenced[r[0].(string)] = true
	}

	attemptRows, err := db.queryLocked(`SELECT DISTINCT artifact_ref FROM gex_attempts WHERE artifact_ref IS NOT NULL AND artifact_ref != '';`)
	if err != nil {
		return nil, err
	}
	for _, r := range attemptRows {
		referenced[r[0].(string)] = true
	}

	manRows, err := db.queryLocked(`SELECT manifest_digest, COALESCE(artifact_ref, '') FROM gex_result_manifests;`)
	if err != nil {
		return nil, err
	}
	for _, r := range manRows {
		referenced[r[0].(string)] = true
		if ref := r[1].(string); ref != "" {
			referenced[ref] = true
		}
	}

	pinRows, err := db.queryLocked(`SELECT digest FROM gex_cas_pins;`)
	if err != nil {
		return nil, err
	}
	for _, r := range pinRows {
		referenced[r[0].(string)] = true
	}

	evRows, err := db.queryLocked(`SELECT canonical_json FROM pep_events;`)
	if err != nil {
		return nil, err
	}
	for _, r := range evRows {
		var ev EventEnvelope
		if json.Unmarshal([]byte(r[0].(string)), &ev) == nil {
			for _, ref := range ev.ArtifactRefs {
				referenced[ref] = true
			}
		}
	}
	return referenced, nil
}

// CollectOrphanCASArtifacts performs serialized, retention-safe garbage collection of unreferenced CAS objects.
// Holds s.pep.db.mu across ListDigests, full mark-root collection (tasks, attempts, manifests, PEP events,
// durable pins), and unlink so concurrent publication/pinning/commits cannot race with collection.
func (s *Scheduler) CollectOrphanCASArtifacts(minAge time.Duration, dryRun bool) (CASGCReport, error) {
	if s.cas == nil {
		return CASGCReport{}, nil
	}

	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	allDigests, err := s.cas.ListDigests()
	if err != nil {
		return CASGCReport{}, err
	}
	referenced, err := collectReferencedCASDigestsLocked(s.pep.db)
	if err != nil {
		return CASGCReport{}, err
	}

	report := CASGCReport{Scanned: len(allDigests)}
	now := s.now()
	for _, d := range allDigests {
		if referenced[d] {
			report.Referenced++
			continue
		}
		report.OrphansFound++
		p, err := s.cas.objectPath(d)
		if err != nil {
			continue
		}
		info, err := os.Stat(p)
		if err != nil {
			continue
		}
		if minAge > 0 && now.Sub(info.ModTime().UTC()) < minAge {
			report.SkippedByRetention++
			continue
		}
		if !dryRun {
			_ = os.Chmod(p, 0o644)
			if err := os.Remove(p); err != nil {
				return report, err
			}
			report.Collected++
		}
	}
	return report, nil
}
