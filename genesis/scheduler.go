package genesis

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

// GraphRecord is the immutable committed metadata for a (graph_id, revision) execution.
type GraphRecord struct {
	GraphID   string
	Revision  int
	SeedID    string
	GraphHash string
	Status    string
	TopoOrder []string
}

// TaskRecord represents the logical state of a single DAG node within a committed graph revision.
type TaskRecord struct {
	TaskPK             string
	GraphID            string
	Revision           int
	NodeID             string
	Status             string
	AttemptCount       int
	ActiveAttemptID    string
	ActiveFencingToken int64
	WinningAttemptID   string
	ResultArtifactRef  string
	ResultJSON         string
	LastError          string
}

// AttemptRecord represents an individual execution attempt of a task with its own fencing token.
type AttemptRecord struct {
	AttemptID      string
	TaskPK         string
	AttemptNo      int
	WorkerID       string
	FencingToken   int64
	IdempotencyKey string
	Status         string
	ArtifactRef    string
	ErrorMsg       string
}

// ReconcileReport summarizes recovery actions performed by the coordinator.
type ReconcileReport struct {
	ExpiredLeases int
	RequeuedTasks int
	FailedTasks   int
	PromotedTasks int
}

// WorkerFunc executes a single leased task attempt in the single-worker runner.
type WorkerFunc func(ctx context.Context, lease Lease) (result map[string]any, artifactRef string, err error)

// WorkerRunReport summarizes a single-worker drain pass.
type WorkerRunReport struct {
	Claimed   int
	Succeeded int
	Failed    int
	Canceled  int
}

// Scheduler is the authoritative single-coordinator GEX/1.0 DAG scheduler.
// All state transitions and PEP/1.0 events commit atomically in the shared SQLite WAL database.
type Scheduler struct {
	pep *PEPStore
	cas *CASStore

	clockMu sync.RWMutex
	nowFn   func() time.Time

	eventSeq atomic.Int64

	cancelMu      sync.Mutex
	activeCancels map[string]map[string]context.CancelFunc
}

// NewScheduler initializes the GEX/1.0 scheduler schema inside the authoritative PEPStore SQLite WAL database.
func NewScheduler(pep *PEPStore, cas *CASStore) (*Scheduler, error) {
	if pep == nil {
		return nil, errors.New("PEPStore is required")
	}
	s := &Scheduler{
		pep:           pep,
		cas:           cas,
		nowFn:         func() time.Time { return time.Now().UTC() },
		activeCancels: make(map[string]map[string]context.CancelFunc),
	}
	if err := s.initSchema(); err != nil {
		return nil, err
	}
	return s, nil
}

// SetClock overrides the scheduler clock (for deterministic lease-expiry and recovery tests).
func (s *Scheduler) SetClock(fn func() time.Time) {
	if fn != nil {
		s.clockMu.Lock()
		s.nowFn = fn
		s.clockMu.Unlock()
	}
}

func (s *Scheduler) now() time.Time {
	s.clockMu.RLock()
	fn := s.nowFn
	s.clockMu.RUnlock()
	return fn().UTC()
}

func (s *Scheduler) nextEventSeq() int64 {
	return s.eventSeq.Add(1)
}

func graphKey(graphID string, revision int) string {
	return fmt.Sprintf("%s@r%d", graphID, revision)
}

func makeTaskPK(graphID string, revision int, nodeID string) string {
	return fmt.Sprintf("%s@r%d/%s", graphID, revision, nodeID)
}

// FailureClass classifies attempt failures for retry vs. immediate-termination policy.
type FailureClass string

const (
	FailureTransient FailureClass = "transient"
	FailurePermanent FailureClass = "permanent"
	FailurePolicy    FailureClass = "policy"
	FailureTimeout   FailureClass = "timeout"
	FailureCanceled  FailureClass = "canceled"
)

func (s *Scheduler) initSchema() error {
	_, err := ApplyGEXMigrations(s.pep.db, s.now())
	return err
}

func (s *Scheduler) makeCoordinatorEvent(
	eventID, eventType, graphID, nodeID, epistemic string,
	payload map[string]any,
	artifactRefs []string,
	ts time.Time,
) EventEnvelope {
	nowStr := ts.UTC().Format(time.RFC3339Nano)
	if artifactRefs == nil {
		artifactRefs = []string{}
	}
	if payload == nil {
		payload = map[string]any{}
	}
	span := nodeID
	if span == "" {
		span = "coordinator"
	}
	return EventEnvelope{
		Protocol:     "PEP/1.0",
		EventID:      eventID,
		EventType:    eventType,
		EventVersion: "1.0.0",
		Timestamp:    EventTimestamp{OccurredAt: nowStr, RecordedAt: nowStr, MonotonicNS: nil},
		Identity: EventIdentity{
			ProducerID:   "gex-coordinator",
			ProducerType: "supervisor",
			RuntimeID:    "evr-universe",
		},
		Routing: EventRouting{
			Source:      "gex-scheduler",
			Destination: "genesis",
			Channel:     "execution",
		},
		Causality: EventCausality{
			TraceID:       "gex-" + graphID,
			SpanID:        span,
			CorrelationID: graphID,
		},
		Authorization: EventAuthorization{
			PolicyID:   "seed-002-gex-scheduler",
			DecisionID: "gex-coord-" + eventID,
			Capability: "scheduler.dispatch",
		},
		EpistemicState: epistemic,
		Payload:        payload,
		ArtifactRefs:   artifactRefs,
	}
}

// SubmitGraph validates a GEX/1.0 DAG and atomically commits an immutable (graph_id, revision) record,
// its initial task records, and its PEP/1.0 commit event.
func (s *Scheduler) SubmitGraph(g Graph) (GraphRecord, error) {
	topoOrder, err := ValidateGraph(g)
	if err != nil {
		return GraphRecord{}, err
	}
	graphHash, err := ComputeCanonicalHash(g)
	if err != nil {
		return GraphRecord{}, err
	}
	canonicalGraph, err := marshalCanonical(g)
	if err != nil {
		return GraphRecord{}, err
	}
	topoJSON, err := marshalCanonical(topoOrder)
	if err != nil {
		return GraphRecord{}, err
	}

	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return GraphRecord{}, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	// GEX-012: Committed graph revisions are immutable; reject duplicate (graph_id, revision).
	existing, err := s.pep.db.queryLocked(
		"SELECT 1 FROM gex_graphs WHERE graph_id = ? AND revision = ?;",
		g.GraphID, g.Revision,
	)
	if err != nil {
		return GraphRecord{}, err
	}
	if len(existing) > 0 {
		return GraphRecord{}, fmt.Errorf("%w: %s rev %d", ErrGraphRevisionExists, g.GraphID, g.Revision)
	}

	now := s.now()
	nowStr := now.Format(time.RFC3339Nano)

	if err := s.pep.db.execLocked(
		`INSERT INTO gex_graphs (graph_id, revision, seed_id, graph_hash, status, canonical_json, topo_order_json, created_at, updated_at)
		 VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?);`,
		g.GraphID, g.Revision, g.SeedID, graphHash, canonicalGraph, topoJSON, nowStr, nowStr,
	); err != nil {
		return GraphRecord{}, err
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
		depsJSON, err := marshalCanonical(deps)
		if err != nil {
			return GraphRecord{}, err
		}
		initStatus := "pending"
		if len(deps) == 0 {
			initStatus = "ready"
		}
		pk := makeTaskPK(g.GraphID, g.Revision, n.ID)
		if err := s.pep.db.execLocked(
			`INSERT INTO gex_tasks (task_pk, graph_id, revision, node_id, node_type, agent, depends_on_json, max_attempts, timeout_ms, status, updated_at)
			 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);`,
			pk, g.GraphID, g.Revision, n.ID, n.Type, n.Agent, depsJSON, n.Retry.MaxAttempts, n.TimeoutMS, initStatus, nowStr,
		); err != nil {
			return GraphRecord{}, err
		}
	}

	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("gex-commit-%s-r%d", g.GraphID, g.Revision),
		"task.graph.committed",
		g.GraphID,
		"graph",
		"OBSERVED",
		map[string]any{
			"graph_id":        g.GraphID,
			"revision":        g.Revision,
			"seed_id":         g.SeedID,
			"graph_hash":      graphHash,
			"canonical_graph": canonicalGraph,
			"topo_order":      topoOrder,
			"node_count":      len(g.Nodes),
		},
		nil,
		now,
	)
	if _, err := s.pep.appendLocked(ev); err != nil {
		return GraphRecord{}, err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return GraphRecord{}, err
	}
	committed = true

	return GraphRecord{
		GraphID:   g.GraphID,
		Revision:  g.Revision,
		SeedID:    g.SeedID,
		GraphHash: graphHash,
		Status:    "active",
		TopoOrder: topoOrder,
	}, nil
}

// ClaimNextTask atomically reconciles expired leases, selects the next deterministic ready task,
// creates a unique attempt record with a monotonic fencing token, grants a lease, and logs execution.started.
// Returns (nil, nil) when no ready tasks exist.
func (s *Scheduler) ClaimNextTask(workerID string, leaseTTL time.Duration) (*Lease, error) {
	if workerID == "" {
		return nil, errors.New("workerID is required")
	}
	if leaseTTL <= 0 {
		return nil, errors.New("leaseTTL must be positive")
	}

	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return nil, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	now := s.now()
	if _, err := s.reconcileLocked(now); err != nil {
		return nil, err
	}

	rows, err := s.pep.db.queryLocked(
		`SELECT t.task_pk, t.graph_id, t.revision, t.node_id, t.attempt_count, t.timeout_ms, g.canonical_json
		 FROM gex_tasks t
		 JOIN gex_graphs g ON g.graph_id = t.graph_id AND g.revision = t.revision
		 WHERE g.status = 'active' AND t.status = 'ready'
		 ORDER BY g.created_at ASC, t.graph_id ASC, t.revision ASC, t.task_pk ASC;`,
	)
	if err != nil {
		return nil, err
	}

	var chosen []any
	for _, r := range rows {
		gid := r[1].(string)
		rev := int(r[2].(int64))
		var gSpec Graph
		if err := json.Unmarshal([]byte(r[6].(string)), &gSpec); err != nil {
			return nil, err
		}
		// Enforce graph-level max_parallel_tasks and max_total_attempts policy budgets.
		statRows, err := s.pep.db.queryLocked(
			`SELECT
				(SELECT COUNT(*) FROM gex_tasks WHERE graph_id = ? AND revision = ? AND status = 'running'),
				(SELECT COUNT(*) FROM gex_attempts WHERE graph_id = ? AND revision = ?);`,
			gid, rev, gid, rev,
		)
		if err != nil {
			return nil, err
		}
		runningCount := int(statRows[0][0].(int64))
		totalAttempts := int(statRows[0][1].(int64))
		if runningCount >= gSpec.Policy.MaxParallelTasks || totalAttempts >= gSpec.Policy.MaxTotalAttempts {
			continue
		}
		chosen = r
		break
	}
	if chosen == nil {
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return nil, err
		}
		committed = true
		return nil, nil
	}

	taskPK := chosen[0].(string)
	graphID := chosen[1].(string)
	revision := int(chosen[2].(int64))
	nodeID := chosen[3].(string)
	prevAttempts := int(chosen[4].(int64))
	timeoutMS := chosen[5].(int64)

	token, err := nextFencingTokenLocked(s.pep.db)
	if err != nil {
		return nil, err
	}

	attemptNo := prevAttempts + 1
	attemptID := fmt.Sprintf("%s#a%d", taskPK, attemptNo)
	leaseID := fmt.Sprintf("lease-t%d", token)
	idemKey := fmt.Sprintf("idem-%s-t%d", attemptID, token)
	nowStr := now.Format(time.RFC3339Nano)
	exp := now.Add(leaseTTL)

	if err := s.pep.db.execLocked(
		`INSERT INTO gex_attempts (attempt_id, task_pk, graph_id, revision, node_id, attempt_no, worker_id, fencing_token, idempotency_key, status, started_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?);`,
		attemptID, taskPK, graphID, revision, nodeID, attemptNo, workerID, token, idemKey, nowStr,
	); err != nil {
		return nil, err
	}

	lease := Lease{
		LeaseID:        leaseID,
		AttemptID:      attemptID,
		TaskPK:         taskPK,
		GraphID:        graphID,
		Revision:       revision,
		NodeID:         nodeID,
		AttemptNo:      attemptNo,
		WorkerID:       workerID,
		FencingToken:   token,
		IdempotencyKey: idemKey,
		TimeoutMS:      timeoutMS,
		Status:         "active",
		AcquiredAt:     now,
		ExpiresAt:      exp,
	}
	if err := insertLeaseLocked(s.pep.db, lease); err != nil {
		return nil, err
	}

	if err := s.pep.db.execLocked(
		`UPDATE gex_tasks
		 SET status = 'running', attempt_count = ?, active_attempt_id = ?, active_fencing_token = ?, updated_at = ?
		 WHERE task_pk = ?;`,
		attemptNo, attemptID, token, nowStr, taskPK,
	); err != nil {
		return nil, err
	}

	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("exec-start-%s-t%d", attemptID, token),
		"execution.started",
		graphID,
		nodeID,
		"OBSERVED",
		map[string]any{
			"task_pk":         taskPK,
			"attempt_id":      attemptID,
			"attempt_no":      attemptNo,
			"worker_id":       workerID,
			"fencing_token":   token,
			"idempotency_key": idemKey,
			"lease_id":        leaseID,
			"expires_at":      exp.UTC().Format(time.RFC3339Nano),
		},
		nil,
		now,
	)
	if _, err := s.pep.appendLocked(ev); err != nil {
		return nil, err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return nil, err
	}
	committed = true
	return &lease, nil
}

// CompleteAttempt commits a worker's result if and only if the worker holds the current valid,
// unexpired fencing token for a running task on an active graph.
// Stale or expired tokens are rejected and audited without overwriting newer authoritative state.
func (s *Scheduler) CompleteAttempt(lease Lease, result map[string]any, artifactRef string) error {
	if artifactRef != "" {
		if !sha256PrefixPattern.MatchString(artifactRef) {
			return fmt.Errorf("invalid artifactRef %q", artifactRef)
		}
		if s.cas != nil {
			if err := s.cas.Verify(artifactRef); err != nil {
				return fmt.Errorf("artifact verification failed: %w", err)
			}
		}
	}
	if result == nil {
		result = map[string]any{}
	}
	resJSON, err := marshalCanonical(result)
	if err != nil {
		return err
	}

	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	now := s.now()
	nowStr := now.Format(time.RFC3339Nano)
	nowNS := now.UnixNano()

	rows, err := s.pep.db.queryLocked(
		`SELECT t.status, t.active_fencing_token, COALESCE(t.active_attempt_id, ''), t.attempt_count,
		        t.graph_id, t.revision, COALESCE(t.winning_attempt_id, ''),
		        COALESCE(t.result_json, ''), COALESCE(t.result_artifact_ref, ''),
		        g.status, l.attempt_id, l.worker_id, l.fencing_token, l.status, l.expires_at_ns
		 FROM gex_tasks t
		 JOIN gex_graphs g ON g.graph_id = t.graph_id AND g.revision = t.revision
		 JOIN gex_leases l ON l.lease_id = ? AND l.task_pk = t.task_pk
		 WHERE t.task_pk = ?;`,
		lease.LeaseID, lease.TaskPK,
	)
	if err != nil {
		return err
	}
	if len(rows) != 1 {
		return ErrLeaseNotActive
	}

	taskStatus := rows[0][0].(string)
	activeToken := rows[0][1].(int64)
	activeAttemptID := rows[0][2].(string)
	attemptCount := int(rows[0][3].(int64))
	dbGraphID := rows[0][4].(string)
	dbRevision := int(rows[0][5].(int64))
	winningAttemptID := rows[0][6].(string)
	existingResultJSON := rows[0][7].(string)
	existingArtifactRef := rows[0][8].(string)
	graphStatus := rows[0][9].(string)
	dbLeaseAttemptID := rows[0][10].(string)
	dbWorker := rows[0][11].(string)
	dbLeaseToken := rows[0][12].(int64)
	leaseStatus := rows[0][13].(string)
	expiresAtNS := rows[0][14].(int64)

	// Idempotent duplicate completion by the winning attempt with identical payload & artifact.
	if taskStatus == "succeeded" &&
		winningAttemptID == lease.AttemptID &&
		dbLeaseAttemptID == lease.AttemptID &&
		dbWorker == lease.WorkerID &&
		dbLeaseToken == lease.FencingToken &&
		dbGraphID == lease.GraphID &&
		dbRevision == lease.Revision &&
		existingResultJSON == resJSON &&
		existingArtifactRef == artifactRef {
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		return nil
	}

	// Reject completion if graph or task was canceled (cancellation won the race).
	if graphStatus == "canceled" || taskStatus == "canceled" || leaseStatus == "revoked" {
		_ = s.pep.db.execLocked(
			`UPDATE gex_attempts SET status = 'canceled', finished_at = ? WHERE attempt_id = ? AND status = 'running';`,
			nowStr, lease.AttemptID,
		)
		ev := s.makeCoordinatorEvent(
			fmt.Sprintf("exec-stale-cancel-%s-%d-%d", lease.AttemptID, nowNS, s.nextEventSeq()),
			"execution.stale_result.rejected",
			lease.GraphID,
			lease.NodeID,
			"OBSERVED",
			map[string]any{
				"attempt_id":    lease.AttemptID,
				"fencing_token": lease.FencingToken,
				"reason":        "task_or_graph_canceled",
			},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(ev); err != nil {
			return err
		}
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		return ErrTaskCanceled
	}

	// Critical invariant: validate all authoritative boundary fields (task, attempt ID, attempt generation,
	// lease owner, fencing token, graph version, task state, lease validity) before committing.
	if dbLeaseAttemptID != lease.AttemptID || dbLeaseToken != lease.FencingToken ||
		dbWorker != lease.WorkerID || activeToken != lease.FencingToken ||
		activeAttemptID != lease.AttemptID || attemptCount != lease.AttemptNo ||
		dbGraphID != lease.GraphID || dbRevision != lease.Revision ||
		taskStatus != "running" || (leaseStatus != "active" && leaseStatus != "renewed") {
		_ = s.pep.db.execLocked(
			`UPDATE gex_attempts SET status = 'rejected_stale', finished_at = ?, error_msg = 'stale_fencing_token'
			 WHERE attempt_id = ? AND status IN ('running', 'leased', 'expired');`,
			nowStr, lease.AttemptID,
		)
		ev := s.makeCoordinatorEvent(
			fmt.Sprintf("exec-stale-%s-%d-%d", lease.AttemptID, nowNS, s.nextEventSeq()),
			"execution.stale_result.rejected",
			lease.GraphID,
			lease.NodeID,
			"OBSERVED",
			map[string]any{
				"attempt_id":           lease.AttemptID,
				"submitted_token":      lease.FencingToken,
				"active_fencing_token": activeToken,
				"task_status":          taskStatus,
				"lease_status":         leaseStatus,
			},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(ev); err != nil {
			return err
		}
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		return ErrStaleFencingToken
	}

	// Reject completion if lease already expired on coordinator clock.
	if nowNS >= expiresAtNS {
		if _, err := s.reconcileLocked(now); err != nil {
			return err
		}
		ev := s.makeCoordinatorEvent(
			fmt.Sprintf("exec-expired-%s-%d-%d", lease.AttemptID, nowNS, s.nextEventSeq()),
			"execution.stale_result.rejected",
			lease.GraphID,
			lease.NodeID,
			"OBSERVED",
			map[string]any{
				"attempt_id":    lease.AttemptID,
				"fencing_token": lease.FencingToken,
				"reason":        "lease_expired",
			},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(ev); err != nil {
			return err
		}
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		return ErrLeaseExpired
	}

	// Authoritative commit of succeeded attempt + task + downstream frontier promotion.
	if err := s.pep.db.execLocked(
		`UPDATE gex_leases SET status = 'released', updated_at_ns = ? WHERE lease_id = ?;`,
		nowNS, lease.LeaseID,
	); err != nil {
		return err
	}

	var artVal any
	if artifactRef != "" {
		artVal = artifactRef
	}
	if err := s.pep.db.execLocked(
		`UPDATE gex_attempts SET status = 'succeeded', artifact_ref = ?, result_json = ?, finished_at = ? WHERE attempt_id = ?;`,
		artVal, resJSON, nowStr, lease.AttemptID,
	); err != nil {
		return err
	}

	if err := s.pep.db.execLocked(
		`UPDATE gex_tasks
		 SET status = 'succeeded', active_attempt_id = NULL, winning_attempt_id = ?, result_artifact_ref = ?, result_json = ?, updated_at = ?
		 WHERE task_pk = ?;`,
		lease.AttemptID, artVal, resJSON, nowStr, lease.TaskPK,
	); err != nil {
		return err
	}

	var refs []string
	if artifactRef != "" {
		refs = []string{artifactRef}
	}
	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("exec-done-%s", lease.AttemptID),
		"execution.completed",
		lease.GraphID,
		lease.NodeID,
		"OBSERVED",
		map[string]any{
			"task_pk":       lease.TaskPK,
			"attempt_id":    lease.AttemptID,
			"fencing_token": lease.FencingToken,
			"artifact_ref":  artVal,
			"result_json":   resJSON,
		},
		refs,
		now,
	)
	if _, err := s.pep.appendLocked(ev); err != nil {
		return err
	}

	if _, err := s.promoteReadyTasksLocked(lease.GraphID, lease.Revision, now); err != nil {
		return err
	}
	if err := s.updateGraphStatusLocked(lease.GraphID, lease.Revision, now); err != nil {
		return err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return err
	}
	committed = true
	return nil
}

// FailAttempt records a transient attempt failure under full 10-scalar / 8-category fencing protection.
func (s *Scheduler) FailAttempt(lease Lease, errMsg string) error {
	return s.FailAttemptClassified(lease, FailureTransient, errMsg)
}

// FailAttemptClassified records a classified attempt failure under full 10-scalar / 8-category fencing:
// (1) task_pk, (2) attempt_id, (3) attempt_no, (4) worker_id, (5) fencing_token,
// (6) graph_id & revision, (7) task_status, (8) lease_status & expires_at_ns.
// FailurePermanent and FailurePolicy fail immediately without retry and block dependent nodes.
func (s *Scheduler) FailAttemptClassified(lease Lease, class FailureClass, errMsg string) error {
	if class == "" {
		class = FailureTransient
	}
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	now := s.now()
	nowStr := now.Format(time.RFC3339Nano)
	nowNS := now.UnixNano()

	rows, err := s.pep.db.queryLocked(
		`SELECT t.status, t.active_fencing_token, COALESCE(t.active_attempt_id, ''), t.attempt_count, t.max_attempts,
		        t.graph_id, t.revision, g.status, l.attempt_id, l.worker_id, l.fencing_token, l.status, l.expires_at_ns
		 FROM gex_tasks t
		 JOIN gex_graphs g ON g.graph_id = t.graph_id AND g.revision = t.revision
		 JOIN gex_leases l ON l.lease_id = ? AND l.task_pk = t.task_pk
		 WHERE t.task_pk = ?;`,
		lease.LeaseID, lease.TaskPK,
	)
	if err != nil {
		return err
	}
	if len(rows) != 1 {
		return ErrLeaseNotActive
	}

	taskStatus := rows[0][0].(string)
	activeToken := rows[0][1].(int64)
	activeAttemptID := rows[0][2].(string)
	attemptCount := int(rows[0][3].(int64))
	maxAttempts := int(rows[0][4].(int64))
	dbGraphID := rows[0][5].(string)
	dbRevision := int(rows[0][6].(int64))
	graphStatus := rows[0][7].(string)
	dbAttemptID := rows[0][8].(string)
	dbWorker := rows[0][9].(string)
	dbLeaseToken := rows[0][10].(int64)
	leaseStatus := rows[0][11].(string)
	expiresAtNS := rows[0][12].(int64)

	if graphStatus == "canceled" || taskStatus == "canceled" || leaseStatus == "revoked" {
		return ErrTaskCanceled
	}
	// 10-scalar / 8-category authoritative commit boundary check.
	if dbAttemptID != lease.AttemptID || dbLeaseToken != lease.FencingToken ||
		dbWorker != lease.WorkerID || activeToken != lease.FencingToken ||
		activeAttemptID != lease.AttemptID || attemptCount != lease.AttemptNo ||
		dbGraphID != lease.GraphID || dbRevision != lease.Revision ||
		taskStatus != "running" || (leaseStatus != "active" && leaseStatus != "renewed") {
		ev := s.makeCoordinatorEvent(
			fmt.Sprintf("exec-fail-stale-%s-%d-%d", lease.AttemptID, nowNS, s.nextEventSeq()),
			"execution.stale_result.rejected",
			lease.GraphID,
			lease.NodeID,
			"OBSERVED",
			map[string]any{
				"attempt_id":           lease.AttemptID,
				"submitted_token":      lease.FencingToken,
				"active_fencing_token": activeToken,
				"task_status":          taskStatus,
				"reason":               "stale_fail_attempt",
			},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(ev); err != nil {
			return err
		}
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		return ErrStaleFencingToken
	}
	if nowNS >= expiresAtNS {
		if _, err := s.reconcileLocked(now); err != nil {
			return err
		}
		ev := s.makeCoordinatorEvent(
			fmt.Sprintf("exec-fail-expired-%s-%d-%d", lease.AttemptID, nowNS, s.nextEventSeq()),
			"execution.stale_result.rejected",
			lease.GraphID,
			lease.NodeID,
			"OBSERVED",
			map[string]any{
				"attempt_id":    lease.AttemptID,
				"fencing_token": lease.FencingToken,
				"reason":        "lease_expired_on_fail",
			},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(ev); err != nil {
			return err
		}
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		return ErrLeaseExpired
	}

	if err := s.pep.db.execLocked(
		`UPDATE gex_leases SET status = 'released', updated_at_ns = ? WHERE lease_id = ?;`,
		nowNS, lease.LeaseID,
	); err != nil {
		return err
	}
	if err := s.pep.db.execLocked(
		`UPDATE gex_attempts SET status = 'failed', error_msg = ?, finished_at = ? WHERE attempt_id = ?;`,
		errMsg, nowStr, lease.AttemptID,
	); err != nil {
		return err
	}
	_ = s.pep.db.execLocked(
		`INSERT OR REPLACE INTO gex_attempt_meta (attempt_id, failure_class, boot_epoch) VALUES (?, ?, 'local');`,
		lease.AttemptID, string(class),
	)

	evFail := s.makeCoordinatorEvent(
		fmt.Sprintf("exec-fail-%s", lease.AttemptID),
		"execution.failed",
		lease.GraphID,
		lease.NodeID,
		"OBSERVED",
		map[string]any{
			"task_pk":       lease.TaskPK,
			"attempt_id":    lease.AttemptID,
			"fencing_token": lease.FencingToken,
			"failure_class": string(class),
			"boot_epoch":    "local",
			"error":         errMsg,
		},
		nil,
		now,
	)
	if _, err := s.pep.appendLocked(evFail); err != nil {
		return err
	}

	nonRetryable := class == FailurePermanent || class == FailurePolicy
	if !nonRetryable && attemptCount < maxAttempts {
		if err := s.pep.db.execLocked(
			`UPDATE gex_tasks SET status = 'ready', active_attempt_id = NULL, last_error = ?, updated_at = ? WHERE task_pk = ?;`,
			errMsg, nowStr, lease.TaskPK,
		); err != nil {
			return err
		}
		evReq := s.makeCoordinatorEvent(
			fmt.Sprintf("task-requeue-%s", lease.AttemptID),
			"task.requeued",
			lease.GraphID,
			lease.NodeID,
			"OBSERVED",
			map[string]any{"task_pk": lease.TaskPK, "attempt_count": attemptCount, "max_attempts": maxAttempts},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(evReq); err != nil {
			return err
		}
	} else {
		if err := s.pep.db.execLocked(
			`UPDATE gex_tasks SET status = 'failed', active_attempt_id = NULL, active_fencing_token = 0, last_error = ?, updated_at = ? WHERE task_pk = ?;`,
			errMsg, nowStr, lease.TaskPK,
		); err != nil {
			return err
		}
		if err := s.blockDependentsLocked(lease.GraphID, lease.Revision, lease.NodeID, now); err != nil {
			return err
		}
		if err := s.updateGraphStatusLocked(lease.GraphID, lease.Revision, now); err != nil {
			return err
		}
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return err
	}
	committed = true
	return nil
}

// CancelGraph stops further dispatch, revokes active leases, commits cancellation in SQLite FIRST,
// and then propagates cancellation to any running in-process worker contexts so workers cannot beat
// the cancel commit into FailAttempt.
func (s *Scheduler) CancelGraph(graphID string, revision int, reason string) error {
	s.pep.db.mu.Lock()
	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		s.pep.db.mu.Unlock()
		return err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
			s.pep.db.mu.Unlock()
		}
	}()

	gRows, err := s.pep.db.queryLocked(
		"SELECT status FROM gex_graphs WHERE graph_id = ? AND revision = ?;",
		graphID, revision,
	)
	if err != nil {
		return err
	}
	if len(gRows) != 1 {
		return fmt.Errorf("graph %s rev %d not found", graphID, revision)
	}
	if gRows[0][0].(string) != "active" {
		if err := s.pep.db.execLocked("COMMIT;"); err != nil {
			return err
		}
		committed = true
		s.pep.db.mu.Unlock()
		return nil
	}

	now := s.now()
	nowStr := now.Format(time.RFC3339Nano)
	nowNS := now.UnixNano()

	if err := s.pep.db.execLocked(
		`UPDATE gex_graphs SET status = 'canceled', updated_at = ? WHERE graph_id = ? AND revision = ? AND status = 'active';`,
		nowStr, graphID, revision,
	); err != nil {
		return err
	}

	if err := s.pep.db.execLocked(
		`UPDATE gex_leases SET status = 'revoked', updated_at_ns = ?
		 WHERE status IN ('active', 'renewed')
		   AND task_pk IN (SELECT task_pk FROM gex_tasks WHERE graph_id = ? AND revision = ?);`,
		nowNS, graphID, revision,
	); err != nil {
		return err
	}

	if err := s.pep.db.execLocked(
		`UPDATE gex_attempts SET status = 'canceled', error_msg = ?, finished_at = ?
		 WHERE graph_id = ? AND revision = ? AND status IN ('leased', 'running');`,
		reason, nowStr, graphID, revision,
	); err != nil {
		return err
	}

	if err := s.pep.db.execLocked(
		`UPDATE gex_tasks SET status = 'canceled', active_attempt_id = NULL, active_fencing_token = 0, last_error = ?, updated_at = ?
		 WHERE graph_id = ? AND revision = ? AND status IN ('pending', 'ready', 'running');`,
		reason, nowStr, graphID, revision,
	); err != nil {
		return err
	}

	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("gex-cancel-%s-r%d-%d-%d", graphID, revision, nowNS, s.nextEventSeq()),
		"task.graph.canceled",
		graphID,
		"graph",
		"OBSERVED",
		map[string]any{"graph_id": graphID, "revision": revision, "reason": reason},
		nil,
		now,
	)
	if _, err := s.pep.appendLocked(ev); err != nil {
		return err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return err
	}
	committed = true
	s.pep.db.mu.Unlock()

	// Propagate in-process cancellation AFTER SQLite commit so waking workers observe canceled state.
	s.cancelMu.Lock()
	var cancels []context.CancelFunc
	if m, ok := s.activeCancels[graphKey(graphID, revision)]; ok {
		for _, fn := range m {
			cancels = append(cancels, fn)
		}
	}
	s.cancelMu.Unlock()
	for _, fn := range cancels {
		fn()
	}
	return nil
}

// Reconcile (and Recover) expires overdue leases, requeues or fails interrupted attempts,
// promotes newly unblocked tasks, and updates graph terminal statuses.
func (s *Scheduler) Reconcile() (ReconcileReport, error) {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return ReconcileReport{}, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	report, err := s.reconcileLocked(s.now())
	if err != nil {
		return ReconcileReport{}, err
	}
	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return ReconcileReport{}, err
	}
	committed = true
	return report, nil
}

// Recover reconciles interrupted attempts, expired leases, and incomplete transitions after a coordinator restart.
func (s *Scheduler) Recover() (ReconcileReport, error) {
	return s.Reconcile()
}

func (s *Scheduler) reconcileLocked(now time.Time) (ReconcileReport, error) {
	var report ReconcileReport
	nowStr := now.Format(time.RFC3339Nano)
	nowNS := now.UnixNano()

	// 1. Expire overdue active/renewed leases.
	expiredRows, err := s.pep.db.queryLocked(
		`SELECT l.lease_id, l.attempt_id, l.task_pk, t.graph_id, t.revision, t.node_id, t.attempt_count, t.max_attempts, g.status
		 FROM gex_leases l
		 JOIN gex_tasks t ON t.task_pk = l.task_pk
		 JOIN gex_graphs g ON g.graph_id = t.graph_id AND g.revision = t.revision
		 WHERE l.status IN ('active', 'renewed') AND l.expires_at_ns <= ?
		 ORDER BY l.fencing_token ASC;`,
		nowNS,
	)
	if err != nil {
		return report, err
	}

	touchedGraphs := make(map[string][2]any)
	for _, r := range expiredRows {
		leaseID := r[0].(string)
		attemptID := r[1].(string)
		taskPK := r[2].(string)
		graphID := r[3].(string)
		revision := int(r[4].(int64))
		nodeID := r[5].(string)
		attemptCount := int(r[6].(int64))
		maxAttempts := int(r[7].(int64))
		graphStatus := r[8].(string)

		if err := s.pep.db.execLocked(
			`UPDATE gex_leases SET status = 'expired', updated_at_ns = ? WHERE lease_id = ?;`,
			nowNS, leaseID,
		); err != nil {
			return report, err
		}
		if err := s.pep.db.execLocked(
			`UPDATE gex_attempts SET status = 'expired', error_msg = 'lease_expired', finished_at = ?
			 WHERE attempt_id = ? AND status IN ('leased', 'running');`,
			nowStr, attemptID,
		); err != nil {
			return report, err
		}
		report.ExpiredLeases++

		evExp := s.makeCoordinatorEvent(
			fmt.Sprintf("lease-exp-%s", leaseID),
			"task.lease.expired",
			graphID,
			nodeID,
			"OBSERVED",
			map[string]any{"lease_id": leaseID, "attempt_id": attemptID, "task_pk": taskPK},
			nil,
			now,
		)
		if _, err := s.pep.appendLocked(evExp); err != nil {
			return report, err
		}

		if graphStatus != "active" {
			continue
		}

		if attemptCount < maxAttempts {
			if err := s.pep.db.execLocked(
				`UPDATE gex_tasks SET status = 'ready', active_attempt_id = NULL, last_error = 'lease_expired', updated_at = ?
				 WHERE task_pk = ? AND status = 'running';`,
				nowStr, taskPK,
			); err != nil {
				return report, err
			}
			report.RequeuedTasks++
			evReq := s.makeCoordinatorEvent(
				fmt.Sprintf("task-requeue-%s", leaseID),
				"task.requeued",
				graphID,
				nodeID,
				"OBSERVED",
				map[string]any{"task_pk": taskPK, "reason": "lease_expired", "attempt_count": attemptCount, "max_attempts": maxAttempts},
				nil,
				now,
			)
			if _, err := s.pep.appendLocked(evReq); err != nil {
				return report, err
			}
		} else {
			if err := s.pep.db.execLocked(
				`UPDATE gex_tasks SET status = 'failed', active_attempt_id = NULL, active_fencing_token = 0, last_error = 'max_attempts_exceeded_after_lease_expiry', updated_at = ?
				 WHERE task_pk = ? AND status = 'running';`,
				nowStr, taskPK,
			); err != nil {
				return report, err
			}
			report.FailedTasks++
			evFail := s.makeCoordinatorEvent(
				fmt.Sprintf("exec-fail-exp-%s", leaseID),
				"execution.failed",
				graphID,
				nodeID,
				"OBSERVED",
				map[string]any{"task_pk": taskPK, "attempt_id": attemptID, "reason": "max_attempts_exceeded_after_lease_expiry"},
				nil,
				now,
			)
			if _, err := s.pep.appendLocked(evFail); err != nil {
				return report, err
			}
			if err := s.blockDependentsLocked(graphID, revision, nodeID, now); err != nil {
				return report, err
			}
			touchedGraphs[graphKey(graphID, revision)] = [2]any{graphID, revision}
		}
	}

	// 2. Promote any pending tasks on active graphs whose dependencies are satisfied (deterministic order).
	activeGraphs, err := s.pep.db.queryLocked(
		"SELECT graph_id, revision FROM gex_graphs WHERE status = 'active' ORDER BY created_at ASC, graph_id ASC, revision ASC;",
	)
	if err != nil {
		return report, err
	}
	for _, gr := range activeGraphs {
		gid := gr[0].(string)
		rev := int(gr[1].(int64))
		p, err := s.promoteReadyTasksLocked(gid, rev, now)
		if err != nil {
			return report, err
		}
		report.PromotedTasks += p
		touchedGraphs[graphKey(gid, rev)] = [2]any{gid, rev}
	}

	touchedKeys := make([]string, 0, len(touchedGraphs))
	for k := range touchedGraphs {
		touchedKeys = append(touchedKeys, k)
	}
	sort.Strings(touchedKeys)
	for _, k := range touchedKeys {
		pair := touchedGraphs[k]
		if err := s.updateGraphStatusLocked(pair[0].(string), pair[1].(int), now); err != nil {
			return report, err
		}
	}

	return report, nil
}

func (s *Scheduler) promoteReadyTasksLocked(graphID string, revision int, now time.Time) (int, error) {
	rows, err := s.pep.db.queryLocked(
		`SELECT task_pk, node_id, status, depends_on_json FROM gex_tasks WHERE graph_id = ? AND revision = ?;`,
		graphID, revision,
	)
	if err != nil {
		return 0, err
	}
	statusByNode := make(map[string]string, len(rows))
	for _, r := range rows {
		statusByNode[r[1].(string)] = r[2].(string)
	}

	nowStr := now.Format(time.RFC3339Nano)
	promoted := 0
	for _, r := range rows {
		if r[2].(string) != "pending" {
			continue
		}
		var deps []string
		if err := json.Unmarshal([]byte(r[3].(string)), &deps); err != nil {
			return promoted, err
		}
		allSucceeded := true
		for _, dep := range deps {
			if statusByNode[dep] != "succeeded" {
				allSucceeded = false
				break
			}
		}
		if allSucceeded {
			if err := s.pep.db.execLocked(
				`UPDATE gex_tasks SET status = 'ready', updated_at = ? WHERE task_pk = ?;`,
				nowStr, r[0].(string),
			); err != nil {
				return promoted, err
			}
			promoted++
		}
	}
	return promoted, nil
}

func (s *Scheduler) blockDependentsLocked(graphID string, revision int, failedNodeID string, now time.Time) error {
	rows, err := s.pep.db.queryLocked(
		`SELECT task_pk, node_id, status, depends_on_json FROM gex_tasks WHERE graph_id = ? AND revision = ?;`,
		graphID, revision,
	)
	if err != nil {
		return err
	}
	type nodeInfo struct {
		pk     string
		status string
		deps   []string
	}
	byNode := make(map[string]nodeInfo, len(rows))
	for _, r := range rows {
		var deps []string
		_ = json.Unmarshal([]byte(r[3].(string)), &deps)
		byNode[r[1].(string)] = nodeInfo{pk: r[0].(string), status: r[2].(string), deps: deps}
	}

	nodeIDs := make([]string, 0, len(byNode))
	for nodeID := range byNode {
		nodeIDs = append(nodeIDs, nodeID)
	}
	sort.Strings(nodeIDs)

	blocked := map[string]bool{failedNodeID: true}
	changed := true
	nowStr := now.Format(time.RFC3339Nano)
	for changed {
		changed = false
		for _, nodeID := range nodeIDs {
			info := byNode[nodeID]
			if blocked[nodeID] || (info.status != "pending" && info.status != "ready") {
				continue
			}
			sortedDeps := append([]string(nil), info.deps...)
			sort.Strings(sortedDeps)
			for _, dep := range sortedDeps {
				if blocked[dep] {
					if err := s.pep.db.execLocked(
						`UPDATE gex_tasks SET status = 'blocked', last_error = ?, updated_at = ? WHERE task_pk = ?;`,
						"prerequisite_failed:"+dep, nowStr, info.pk,
					); err != nil {
						return err
					}
					evBlk := s.makeCoordinatorEvent(
						fmt.Sprintf("task-blocked-%s", info.pk),
						"task.blocked",
						graphID,
						nodeID,
						"OBSERVED",
						map[string]any{"task_pk": info.pk, "failed_prerequisite": dep},
						nil,
						now,
					)
					if _, err := s.pep.appendLocked(evBlk); err != nil {
						return err
					}
					blocked[nodeID] = true
					changed = true
					break
				}
			}
		}
	}
	return nil
}

func (s *Scheduler) updateGraphStatusLocked(graphID string, revision int, now time.Time) error {
	gRows, err := s.pep.db.queryLocked(
		"SELECT status FROM gex_graphs WHERE graph_id = ? AND revision = ?;",
		graphID, revision,
	)
	if err != nil || len(gRows) != 1 || gRows[0][0].(string) != "active" {
		return err
	}

	tRows, err := s.pep.db.queryLocked(
		"SELECT status FROM gex_tasks WHERE graph_id = ? AND revision = ?;",
		graphID, revision,
	)
	if err != nil {
		return err
	}
	anyActive := false
	anyFailed := false
	for _, r := range tRows {
		st := r[0].(string)
		switch st {
		case "pending", "ready", "running":
			anyActive = true
		case "failed", "blocked":
			anyFailed = true
		}
	}
	if anyActive {
		return nil
	}

	nowStr := now.Format(time.RFC3339Nano)
	newStatus := "completed"
	eventType := "task.graph.completed"
	if anyFailed {
		newStatus = "failed"
		eventType = "task.graph.failed"
	}
	if err := s.pep.db.execLocked(
		`UPDATE gex_graphs SET status = ?, updated_at = ? WHERE graph_id = ? AND revision = ?;`,
		newStatus, nowStr, graphID, revision,
	); err != nil {
		return err
	}
	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("gex-%s-%s-r%d", newStatus, graphID, revision),
		eventType,
		graphID,
		"graph",
		"OBSERVED",
		map[string]any{"graph_id": graphID, "revision": revision, "status": newStatus},
		nil,
		now,
	)
	_, err = s.pep.appendLocked(ev)
	return err
}

// GetGraphStatus returns the authoritative status of a committed (graph_id, revision).
func (s *Scheduler) GetGraphStatus(graphID string, revision int) (string, error) {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	rows, err := s.pep.db.queryLocked(
		"SELECT status FROM gex_graphs WHERE graph_id = ? AND revision = ?;",
		graphID, revision,
	)
	if err != nil {
		return "", err
	}
	if len(rows) != 1 {
		return "", fmt.Errorf("graph %s rev %d not found", graphID, revision)
	}
	return rows[0][0].(string), nil
}

// GetTask returns the authoritative TaskRecord for a node in a committed graph revision.
func (s *Scheduler) GetTask(graphID string, revision int, nodeID string) (TaskRecord, error) {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	pk := makeTaskPK(graphID, revision, nodeID)
	rows, err := s.pep.db.queryLocked(
		`SELECT task_pk, graph_id, revision, node_id, status, attempt_count,
		        COALESCE(active_attempt_id, ''), active_fencing_token,
		        COALESCE(winning_attempt_id, ''), COALESCE(result_artifact_ref, ''),
		        COALESCE(result_json, ''), COALESCE(last_error, '')
		 FROM gex_tasks WHERE task_pk = ?;`,
		pk,
	)
	if err != nil {
		return TaskRecord{}, err
	}
	if len(rows) != 1 {
		return TaskRecord{}, fmt.Errorf("task %s not found", pk)
	}
	r := rows[0]
	return TaskRecord{
		TaskPK:             r[0].(string),
		GraphID:            r[1].(string),
		Revision:           int(r[2].(int64)),
		NodeID:             r[3].(string),
		Status:             r[4].(string),
		AttemptCount:       int(r[5].(int64)),
		ActiveAttemptID:    r[6].(string),
		ActiveFencingToken: r[7].(int64),
		WinningAttemptID:   r[8].(string),
		ResultArtifactRef:  r[9].(string),
		ResultJSON:         r[10].(string),
		LastError:          r[11].(string),
	}, nil
}

// ListAttempts returns all execution attempts for a task in attempt order.
func (s *Scheduler) ListAttempts(graphID string, revision int, nodeID string) ([]AttemptRecord, error) {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	pk := makeTaskPK(graphID, revision, nodeID)
	rows, err := s.pep.db.queryLocked(
		`SELECT attempt_id, task_pk, attempt_no, worker_id, fencing_token, idempotency_key,
		        status, COALESCE(artifact_ref, ''), COALESCE(error_msg, '')
		 FROM gex_attempts WHERE task_pk = ? ORDER BY attempt_no ASC;`,
		pk,
	)
	if err != nil {
		return nil, err
	}
	out := make([]AttemptRecord, 0, len(rows))
	for _, r := range rows {
		out = append(out, AttemptRecord{
			AttemptID:      r[0].(string),
			TaskPK:         r[1].(string),
			AttemptNo:      int(r[2].(int64)),
			WorkerID:       r[3].(string),
			FencingToken:   r[4].(int64),
			IdempotencyKey: r[5].(string),
			Status:         r[6].(string),
			ArtifactRef:    r[7].(string),
			ErrorMsg:       r[8].(string),
		})
	}
	return out, nil
}

// RunSingleWorker drains ready tasks sequentially using one bounded worker, propagating graph cancellation
// and task timeouts cleanly.
func (s *Scheduler) RunSingleWorker(ctx context.Context, workerID string, leaseTTL time.Duration, fn WorkerFunc) (WorkerRunReport, error) {
	var report WorkerRunReport
	for {
		if ctx.Err() != nil {
			return report, ctx.Err()
		}
		lease, err := s.ClaimNextTask(workerID, leaseTTL)
		if err != nil {
			return report, err
		}
		if lease == nil {
			return report, nil
		}
		report.Claimed++

		timeout := time.Duration(lease.TimeoutMS) * time.Millisecond
		taskCtx, cancel := context.WithTimeout(ctx, timeout)
		gKey := graphKey(lease.GraphID, lease.Revision)
		s.cancelMu.Lock()
		if s.activeCancels[gKey] == nil {
			s.activeCancels[gKey] = make(map[string]context.CancelFunc)
		}
		s.activeCancels[gKey][lease.LeaseID] = cancel
		s.cancelMu.Unlock()

		// If CancelGraph committed in the narrow window between ClaimNextTask and registration, cancel immediately.
		if st, err := s.GetGraphStatus(lease.GraphID, lease.Revision); err == nil && st == "canceled" {
			cancel()
		}

		res, artRef, execErr := fn(taskCtx, *lease)

		s.cancelMu.Lock()
		if m := s.activeCancels[gKey]; m != nil {
			delete(m, lease.LeaseID)
			if len(m) == 0 {
				delete(s.activeCancels, gKey)
			}
		}
		s.cancelMu.Unlock()
		cancel()

		if execErr != nil {
			if failErr := s.FailAttempt(*lease, execErr.Error()); errors.Is(failErr, ErrTaskCanceled) {
				report.Canceled++
			} else if failErr != nil && !errors.Is(failErr, ErrStaleFencingToken) {
				return report, failErr
			} else {
				report.Failed++
			}
			continue
		}

		if compErr := s.CompleteAttempt(*lease, res, artRef); errors.Is(compErr, ErrTaskCanceled) {
			report.Canceled++
		} else if compErr != nil {
			return report, compErr
		} else {
			report.Succeeded++
		}
	}
}

// FindOrphanCASArtifacts returns CAS digests that exist on disk but are not referenced by any
// authoritative SQLite table, PEP event, manifest, attempt, or durable CAS pin.
func (s *Scheduler) FindOrphanCASArtifacts() ([]string, error) {
	if s.cas == nil {
		return nil, nil
	}
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	allDigests, err := s.cas.ListDigests()
	if err != nil {
		return nil, err
	}
	referenced, err := collectReferencedCASDigestsLocked(s.pep.db)
	if err != nil {
		return nil, err
	}
	var orphans []string
	for _, d := range allDigests {
		if !referenced[d] {
			orphans = append(orphans, d)
		}
	}
	return orphans, nil
}
