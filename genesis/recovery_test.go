package genesis

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func makeRecoveryGraph(graphID string, rev int, maxAttempts int, nodes []GraphNode) Graph {
	for i := range nodes {
		if nodes[i].Retry.MaxAttempts == 0 {
			nodes[i].Retry.MaxAttempts = maxAttempts
		}
		if nodes[i].TimeoutMS == 0 {
			nodes[i].TimeoutMS = 5000
		}
		if len(nodes[i].Acceptance) == 0 {
			nodes[i].Acceptance = []GraphAcceptance{{ID: "acc-" + nodes[i].ID, Assertion: "pass_verified"}}
		}
	}
	return Graph{
		GraphVersion: "GEX/1.0",
		GraphID:      graphID,
		Revision:     rev,
		SeedID:       "seed-002-gex-scheduler",
		Mission:      GraphMission{Name: "Recovery Test", Objective: "Verify GEX-6A through GEX-6D hardening"},
		Policy: GraphPolicy{
			ExecutionMode:       "local_only",
			MaxParallelTasks:    1,
			MaxGraphRuntimeMS:   60000,
			MaxTotalAttempts:    10,
			FailClosed:          true,
			ExternalSideEffects: "deny",
			RequireEvidence:     true,
			RequireAcceptance:   true,
		},
		Nodes:   nodes,
		Outputs: []string{"final_artifact"},
	}
}

func newRecoveryTestEnv(t *testing.T) (*PEPStore, *CASStore, *Scheduler, *time.Time, *sync.Mutex) {
	t.Helper()
	dir := t.TempDir()
	pep, err := OpenPEPStore(filepath.Join(dir, "evr.db"))
	if err != nil {
		t.Fatalf("OpenPEPStore: %v", err)
	}
	t.Cleanup(func() { _ = pep.Close() })

	cas, err := NewCASStore(filepath.Join(dir, "cas"))
	if err != nil {
		t.Fatalf("NewCASStore: %v", err)
	}
	sched, err := NewScheduler(pep, cas)
	if err != nil {
		t.Fatalf("NewScheduler: %v", err)
	}

	var clockMu sync.Mutex
	now := time.Date(2026, 12, 30, 15, 0, 0, 0, time.UTC)
	sched.SetClock(func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return now
	})
	return pep, cas, sched, &now, &clockMu
}

// GEX-6A: Full 10-scalar/8-category fencing on FailAttempt, failure taxonomy, and backward clock protection.
func TestGEX6A_FailAttempt10ScalarFencingAndTaxonomy(t *testing.T) {
	pep, _, sched, now, clockMu := newRecoveryTestEnv(t)

	g := makeRecoveryGraph("gex6a.fencing", 1, 3, []GraphNode{
		{ID: "step_1", Type: "task", Agent: "dev", DependsOn: []string{}},
		{ID: "step_2", Type: "task", Agent: "dev", DependsOn: []string{"step_1"}},
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	// Worker 1 claims step_1; backward clock regression must be rejected on RenewLease.
	lease1, err := sched.ClaimNextTask("worker-1", 10*time.Second)
	if err != nil || lease1 == nil {
		t.Fatalf("ClaimNextTask 1: %v", err)
	}
	clockMu.Lock()
	*now = now.Add(-5 * time.Second)
	clockMu.Unlock()
	if _, err := sched.RenewLease(*lease1, 10*time.Second); !errors.Is(err, ErrClockRegression) {
		t.Fatalf("expected ErrClockRegression on backward wall-clock jump, got %v", err)
	}

	// Advance clock past lease1 expiry, reassign to worker-2, and complete step_1.
	clockMu.Lock()
	*now = now.Add(25 * time.Second)
	clockMu.Unlock()
	lease2, err := sched.ClaimNextTask("worker-2", 10*time.Second)
	if err != nil || lease2 == nil {
		t.Fatalf("ClaimNextTask 2: %v", err)
	}
	if err := sched.CompleteAttempt(*lease2, map[string]any{"ok": true}, ""); err != nil {
		t.Fatalf("CompleteAttempt 2: %v", err)
	}

	// Stale worker-1 attempting to report failure against succeeded task must be rejected.
	if err := sched.FailAttempt(*lease1, "stale-worker-crash"); !errors.Is(err, ErrStaleFencingToken) {
		t.Fatalf("expected ErrStaleFencingToken on stale FailAttempt, got %v", err)
	}
	t1, _ := sched.GetTask("gex6a.fencing", 1, "step_1")
	if t1.Status != "succeeded" || t1.WinningAttemptID != lease2.AttemptID {
		t.Fatalf("stale FailAttempt corrupted succeeded task: %+v", t1)
	}

	// FailurePermanent on step_2 fails immediately without retry even though max_attempts=3.
	leaseStep2, err := sched.ClaimNextTask("worker-2", 10*time.Second)
	if err != nil || leaseStep2 == nil || leaseStep2.NodeID != "step_2" {
		t.Fatalf("ClaimNextTask step_2: %v (%+v)", err, leaseStep2)
	}
	if err := sched.FailAttemptClassified(*leaseStep2, FailurePermanent, "invalid_input_schema"); err != nil {
		t.Fatalf("FailAttemptClassified permanent: %v", err)
	}
	t2, _ := sched.GetTask("gex6a.fencing", 1, "step_2")
	if t2.Status != "failed" || t2.AttemptCount != 1 {
		t.Fatalf("expected immediate permanent failure at attempt 1, got %+v", t2)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

// GEX-6B: Deterministic projection reconstruction from empty and deliberately corrupted projections.
func TestGEX6B_RebuildProjectionsFromEmptyAndCorruptedDB(t *testing.T) {
	pep, cas, sched, _, _ := newRecoveryTestEnv(t)

	g := makeRecoveryGraph("gex6b.rebuild", 1, 2, []GraphNode{
		{ID: "extract", Type: "task", Agent: "dev", DependsOn: []string{}},
		{ID: "verify", Type: "gate", Agent: "verifier", DependsOn: []string{"extract"}},
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	if _, err := sched.RunSingleWorker(context.Background(), "worker-1", 30*time.Second, func(ctx context.Context, lease Lease) (map[string]any, string, error) {
		dig, err := cas.Put([]byte("out-" + lease.NodeID))
		if err != nil {
			return nil, "", err
		}
		return map[string]any{"node": lease.NodeID}, dig, nil
	}); err != nil {
		t.Fatalf("RunSingleWorker: %v", err)
	}

	if err := sched.VerifyProjectionConsistency(); err != nil {
		t.Fatalf("initial VerifyProjectionConsistency failed: %v", err)
	}

	// Deliberately corrupt projection tables (flip task status and wipe leases).
	pep.db.mu.Lock()
	_ = pep.db.execLocked("UPDATE gex_tasks SET status = 'failed', winning_attempt_id = NULL WHERE node_id = 'extract';")
	_ = pep.db.execLocked("DELETE FROM gex_leases;")
	pep.db.mu.Unlock()

	if err := sched.VerifyProjectionConsistency(); !errors.Is(err, ErrProjectionMismatch) {
		t.Fatalf("expected ErrProjectionMismatch after deliberate corruption, got %v", err)
	}

	// Rebuild projections atomically from authoritative PEP events.
	rep, err := sched.RebuildProjectionsFromPEP()
	if err != nil {
		t.Fatalf("RebuildProjectionsFromPEP failed: %v", err)
	}
	if rep.GraphsRebuilt != 1 || rep.TasksRebuilt != 2 || rep.AttemptsRebuilt != 2 {
		t.Fatalf("unexpected rebuild report: %+v", rep)
	}
	if err := sched.VerifyProjectionConsistency(); err != nil {
		t.Fatalf("VerifyProjectionConsistency after rebuild failed: %v", err)
	}

	// Also verify rebuild from completely wiped projection tables.
	pep.db.mu.Lock()
	for _, stmt := range []string{"DELETE FROM gex_leases;", "DELETE FROM gex_attempts;", "DELETE FROM gex_tasks;", "DELETE FROM gex_graphs;"} {
		_ = pep.db.execLocked(stmt)
	}
	pep.db.mu.Unlock()

	if _, err := sched.RebuildProjectionsFromPEP(); err != nil {
		t.Fatalf("RebuildProjectionsFromPEP from empty tables failed: %v", err)
	}
	st, err := sched.GetGraphStatus("gex6b.rebuild", 1)
	if err != nil || st != "completed" {
		t.Fatalf("expected completed graph after empty-table rebuild, got %q (err=%v)", st, err)
	}
}

// GEX-6B: Fail closed on incompatible PEP event_version rather than silently skipping.
func TestGEX6B_RebuildFailsClosedOnIncompatibleEventVersion(t *testing.T) {
	pep, _, sched, _, _ := newRecoveryTestEnv(t)

	ev := makeTestEvent("evt-future-ver-001", "task.future.unknown", "supervisor", "OBSERVED")
	ev.EventVersion = "2.0.0"
	if _, err := pep.Append(ev); err != nil {
		t.Fatalf("Append future event: %v", err)
	}

	if _, err := sched.RebuildProjectionsFromPEP(); !errors.Is(err, ErrUnsupportedEventVersion) {
		t.Fatalf("expected ErrUnsupportedEventVersion, got %v", err)
	}
}

// GEX-6C: Versioned SQLite migrations are atomic, idempotent, and recover from interrupted upgrades.
func TestGEX6C_VersionedMigrationsAndInterruptedRecovery(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "evr.db")

	pep, err := OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("OpenPEPStore: %v", err)
	}
	defer pep.Close()

	sched, err := NewScheduler(pep, nil)
	if err != nil {
		t.Fatalf("NewScheduler: %v", err)
	}
	ver, err := sched.SchemaVersion()
	if err != nil || ver != len(gexMigrations) {
		t.Fatalf("expected schema version %d, got %d (err=%v)", len(gexMigrations), ver, err)
	}

	// Re-running ApplyGEXMigrations must be a no-op (0 newly applied).
	applied, err := ApplyGEXMigrations(pep.db, time.Now().UTC())
	if err != nil || applied != 0 {
		t.Fatalf("expected 0 migrations on idempotent rerun, got %d (err=%v)", applied, err)
	}

	// Simulate an interrupted v2 migration (rolled back) and confirm re-running applies cleanly.
	pep.db.mu.Lock()
	_ = pep.db.execLocked("DELETE FROM schema_migrations WHERE version = 2;")
	_ = pep.db.execLocked("BEGIN IMMEDIATE;")
	_ = pep.db.execLocked("INSERT INTO schema_migrations (version, name, applied_at) VALUES (2, 'interrupted', '2026-12-30T00:00:00Z');")
	_ = pep.db.execLocked("ROLLBACK;")
	pep.db.mu.Unlock()

	applied2, err := ApplyGEXMigrations(pep.db, time.Now().UTC())
	if err != nil || applied2 != 1 {
		t.Fatalf("expected 1 migration re-applied after interrupted rollback, got %d (err=%v)", applied2, err)
	}
}

// GEX-6D: Immutable CAS ResultManifest and retention-safe CAS orphan garbage collection.
func TestGEX6D_ResultManifestAndSafeCASGC(t *testing.T) {
	_, cas, sched, _, _ := newRecoveryTestEnv(t)

	g := makeRecoveryGraph("gex6d.casgc", 1, 1, []GraphNode{
		{ID: "produce", Type: "task", Agent: "dev", DependsOn: []string{}},
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}
	lease, err := sched.ClaimNextTask("worker-1", 30*time.Second)
	if err != nil || lease == nil {
		t.Fatalf("ClaimNextTask: %v", err)
	}

	// Create one unreferenced orphan artifact and one authoritative artifact + immutable manifest.
	orphanDigest, err := cas.Put([]byte("crashed-worker-orphan-bytes"))
	if err != nil {
		t.Fatalf("Put orphan: %v", err)
	}
	goodDigest, err := cas.Put([]byte("committed-artifact-bytes"))
	if err != nil {
		t.Fatalf("Put good: %v", err)
	}
	res := map[string]any{"status": "ok"}
	if err := sched.CompleteAttempt(*lease, res, goodDigest); err != nil {
		t.Fatalf("CompleteAttempt: %v", err)
	}
	_, manifestDigest, err := sched.PutResultManifest(*lease, res, goodDigest)
	if err != nil {
		t.Fatalf("PutResultManifest: %v", err)
	}

	// Retention window (1h) protects recent orphan from premature deletion.
	repRetained, err := sched.CollectOrphanCASArtifacts(time.Hour, false)
	if err != nil {
		t.Fatalf("CollectOrphanCASArtifacts retained: %v", err)
	}
	if repRetained.OrphansFound != 1 || repRetained.SkippedByRetention != 1 || repRetained.Collected != 0 {
		t.Fatalf("expected 1 orphan skipped by retention, got %+v", repRetained)
	}

	// Zero retention collects ONLY the orphan; committed artifact and manifest remain intact.
	repCollected, err := sched.CollectOrphanCASArtifacts(0, false)
	if err != nil {
		t.Fatalf("CollectOrphanCASArtifacts collect: %v", err)
	}
	if repCollected.Collected != 1 || repCollected.Referenced != 2 {
		t.Fatalf("expected 1 collected & 2 referenced (artifact+manifest), got %+v", repCollected)
	}
	if err := cas.Verify(goodDigest); err != nil {
		t.Fatalf("committed artifact was unexpectedly removed: %v", err)
	}
	if err := cas.Verify(manifestDigest); err != nil {
		t.Fatalf("result manifest was unexpectedly removed: %v", err)
	}
	if err := cas.Verify(orphanDigest); err == nil {
		t.Fatalf("expected orphan artifact to be collected")
	}
}
