package genesis

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func newTestScheduler(t *testing.T) (*Scheduler, *PEPStore, *CASStore, string) {
	t.Helper()
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "genesis.db")
	pep, err := OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("OpenPEPStore: %v", err)
	}
	cas, err := NewCASStore(filepath.Join(dir, "cas"))
	if err != nil {
		_ = pep.Close()
		t.Fatalf("NewCASStore: %v", err)
	}
	sched, err := NewScheduler(pep, cas)
	if err != nil {
		_ = pep.Close()
		t.Fatalf("NewScheduler: %v", err)
	}
	t.Cleanup(func() { _ = pep.Close() })
	return sched, pep, cas, dbPath
}

func makeValidGEXGraph(graphID string, rev int, maxParallel int, nodes []GraphNode) Graph {
	return Graph{
		GraphVersion: "GEX/1.0",
		GraphID:      graphID,
		Revision:     rev,
		SeedID:       "seed-002-gex-scheduler",
		Mission: GraphMission{
			Name:      "Stage 6 Verification",
			Objective: "Verify deterministic GEX/1.0 scheduler execution and recovery",
		},
		Policy: GraphPolicy{
			ExecutionMode:       "local_only",
			MaxParallelTasks:    maxParallel,
			MaxGraphRuntimeMS:   60000,
			MaxTotalAttempts:    20,
			FailClosed:          true,
			ExternalSideEffects: "deny",
			RequireEvidence:     true,
			RequireAcceptance:   true,
		},
		Nodes:   nodes,
		Outputs: []string{"verification_report"},
	}
}

func makeNode(id, nodeType string, deps []string, maxAttempts int) GraphNode {
	if deps == nil {
		deps = []string{}
	}
	return GraphNode{
		ID:         id,
		Type:       nodeType,
		Agent:      "worker_local",
		DependsOn:  deps,
		Acceptance: []GraphAcceptance{{ID: "acc_" + id, Assertion: "exit_code_zero"}},
		Retry:      GraphRetry{MaxAttempts: maxAttempts},
		TimeoutMS:  5000,
	}
}

func countEventsByType(t *testing.T, pep *PEPStore, eventType string) int {
	t.Helper()
	pep.db.mu.Lock()
	defer pep.db.mu.Unlock()
	rows, err := pep.db.queryLocked("SELECT COUNT(*) FROM pep_events WHERE event_type = ?;", eventType)
	if err != nil {
		t.Fatalf("countEventsByType(%s): %v", eventType, err)
	}
	return int(rows[0][0].(int64))
}

func TestGEX_SchemaValidationAndRevisionImmutability(t *testing.T) {
	sched, pep, _, _ := newTestScheduler(t)

	base := makeValidGEXGraph("gex.schema.test", 1, 1, []GraphNode{
		makeNode("n1", "task", nil, 2),
		makeNode("n2", "verify", []string{"n1"}, 1),
	})

	badCases := []struct {
		name   string
		mutate func(*Graph)
	}{
		{"wrong_version", func(g *Graph) { g.GraphVersion = "GEX/0.9" }},
		{"short_seed_id", func(g *Graph) { g.SeedID = "ab" }},
		{"short_mission_name", func(g *Graph) { g.Mission.Name = "ok" }},
		{"short_mission_objective", func(g *Graph) { g.Mission.Objective = "short" }},
		{"bad_execution_mode", func(g *Graph) { g.Policy.ExecutionMode = "cloud_wild" }},
		{"bad_side_effects", func(g *Graph) { g.Policy.ExternalSideEffects = "allow_all" }},
		{"short_output", func(g *Graph) { g.Outputs = []string{"x"} }},
		{"short_agent", func(g *Graph) { g.Nodes[0].Agent = "a" }},
		{"short_acceptance", func(g *Graph) { g.Nodes[0].Acceptance[0].Assertion = "ok" }},
		{"duplicate_node", func(g *Graph) { g.Nodes = append(g.Nodes, makeNode("n1", "task", nil, 1)) }},
		{"self_dep", func(g *Graph) { g.Nodes[0].DependsOn = []string{"n1"} }},
		{"missing_dep", func(g *Graph) { g.Nodes[1].DependsOn = []string{"ghost"} }},
		{"cycle_3node", func(g *Graph) {
			g.Nodes = []GraphNode{
				makeNode("a1", "task", []string{"c1"}, 1),
				makeNode("b1", "task", []string{"a1"}, 1),
				makeNode("c1", "task", []string{"b1"}, 1),
			}
		}},
		{"max_parallel_zero", func(g *Graph) { g.Policy.MaxParallelTasks = 0 }},
		{"max_attempts_six", func(g *Graph) { g.Nodes[0].Retry.MaxAttempts = 6 }},
		{"timeout_too_low", func(g *Graph) { g.Nodes[0].TimeoutMS = 50 }},
	}

	for _, tc := range badCases {
		g := base
		g.Nodes = append([]GraphNode(nil), base.Nodes...)
		g.Nodes[0].Acceptance = append([]GraphAcceptance(nil), base.Nodes[0].Acceptance...)
		g.Outputs = append([]string(nil), base.Outputs...)
		tc.mutate(&g)
		if _, err := sched.SubmitGraph(g); err == nil {
			t.Fatalf("case %s: expected SubmitGraph error, got nil", tc.name)
		}
	}

	// Zero rows should have been committed on rejected submissions.
	if got := countEventsByType(t, pep, "task.graph.committed"); got != 0 {
		t.Fatalf("expected 0 committed graph events after rejections, got %d", got)
	}

	// Valid commit succeeds with deterministic topo order.
	rec1, err := sched.SubmitGraph(base)
	if err != nil {
		t.Fatalf("SubmitGraph rev1: %v", err)
	}
	if len(rec1.TopoOrder) != 2 || rec1.TopoOrder[0] != "n1" || rec1.TopoOrder[1] != "n2" {
		t.Fatalf("unexpected topo order: %v", rec1.TopoOrder)
	}

	// GEX-012: Duplicate (graph_id, revision) must fail.
	if _, err := sched.SubmitGraph(base); !errors.Is(err, ErrGraphRevisionExists) {
		t.Fatalf("expected ErrGraphRevisionExists, got %v", err)
	}

	// Revision 2 commits independently without mutating revision 1.
	rev2 := base
	rev2.Revision = 2
	if _, err := sched.SubmitGraph(rev2); err != nil {
		t.Fatalf("SubmitGraph rev2: %v", err)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_ConcurrentClaimSafetyAndMaxParallelTasks(t *testing.T) {
	sched, pep, _, _ := newTestScheduler(t)

	// max_parallel_tasks = 1 with 2 ready root nodes -> at most 1 claimed across 8 concurrent workers.
	g1 := makeValidGEXGraph("gex.parallel.one", 1, 1, []GraphNode{
		makeNode("r1", "task", nil, 2),
		makeNode("r2", "task", nil, 2),
	})
	if _, err := sched.SubmitGraph(g1); err != nil {
		t.Fatalf("SubmitGraph g1: %v", err)
	}

	var wg sync.WaitGroup
	var mu sync.Mutex
	var claimed []*Lease
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			l, err := sched.ClaimNextTask(fmt.Sprintf("w-%d", id), 5*time.Second)
			if err != nil {
				t.Errorf("ClaimNextTask w-%d: %v", id, err)
				return
			}
			if l != nil {
				mu.Lock()
				claimed = append(claimed, l)
				mu.Unlock()
			}
		}(i)
	}
	wg.Wait()

	if len(claimed) != 1 {
		t.Fatalf("max_parallel_tasks=1: expected exactly 1 claimed lease, got %d", len(claimed))
	}

	// Complete first task so second becomes claimable.
	if err := sched.CompleteAttempt(*claimed[0], map[string]any{"ok": true}, ""); err != nil {
		t.Fatalf("CompleteAttempt: %v", err)
	}

	// max_parallel_tasks = 2 with 2 ready root nodes -> exactly 2 distinct tasks claimed, distinct monotonic tokens.
	g2 := makeValidGEXGraph("gex.parallel.two", 1, 2, []GraphNode{
		makeNode("p1", "task", nil, 2),
		makeNode("p2", "task", nil, 2),
	})
	if _, err := sched.SubmitGraph(g2); err != nil {
		t.Fatalf("SubmitGraph g2: %v", err)
	}
	// Drain remaining r2 from g1 first.
	l2, err := sched.ClaimNextTask("w-drain", 5*time.Second)
	if err != nil || l2 == nil {
		t.Fatalf("drain g1 r2: %v, %v", l2, err)
	}
	if err := sched.CompleteAttempt(*l2, map[string]any{"ok": true}, ""); err != nil {
		t.Fatalf("complete r2: %v", err)
	}

	claimed = nil
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			l, err := sched.ClaimNextTask(fmt.Sprintf("w2-%d", id), 5*time.Second)
			if err != nil {
				t.Errorf("ClaimNextTask w2-%d: %v", id, err)
				return
			}
			if l != nil {
				mu.Lock()
				claimed = append(claimed, l)
				mu.Unlock()
			}
		}(i)
	}
	wg.Wait()

	if len(claimed) != 2 {
		t.Fatalf("max_parallel_tasks=2: expected 2 claimed leases, got %d", len(claimed))
	}
	if claimed[0].TaskPK == claimed[1].TaskPK {
		t.Fatalf("duplicate dispatch on task %s", claimed[0].TaskPK)
	}
	if claimed[0].FencingToken == claimed[1].FencingToken {
		t.Fatalf("expected unique fencing tokens, both got %d", claimed[0].FencingToken)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_LeaseRenewalExpiryAndFailAttemptGuards(t *testing.T) {
	sched, pep, _, _ := newTestScheduler(t)

	now := time.Date(2026, 12, 30, 15, 0, 0, 0, time.UTC)
	sched.SetClock(func() time.Time { return now })

	g := makeValidGEXGraph("gex.lease.guards", 1, 1, []GraphNode{
		makeNode("t1", "task", nil, 3),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	lease, err := sched.ClaimNextTask("worker-1", 10*time.Second)
	if err != nil || lease == nil {
		t.Fatalf("ClaimNextTask: %v, %v", lease, err)
	}

	// Two renewals at the exact same frozen timestamp must both succeed and record 2 distinct PEP events.
	renewed1, err := sched.RenewLease(*lease, 15*time.Second)
	if err != nil {
		t.Fatalf("RenewLease #1: %v", err)
	}
	renewed2, err := sched.RenewLease(renewed1, 20*time.Second)
	if err != nil {
		t.Fatalf("RenewLease #2: %v", err)
	}
	if got := countEventsByType(t, pep, "task.lease.renewed"); got != 2 {
		t.Fatalf("expected 2 task.lease.renewed events under frozen clock, got %d", got)
	}

	// Wrong worker / forged attempt ID must be rejected.
	badWorker := renewed2
	badWorker.WorkerID = "worker-imposter"
	if _, err := sched.RenewLease(badWorker, 10*time.Second); !errors.Is(err, ErrStaleFencingToken) {
		t.Fatalf("expected ErrStaleFencingToken for wrong worker, got %v", err)
	}
	badAttempt := renewed2
	badAttempt.AttemptID = "forged-attempt"
	if err := sched.FailAttempt(badAttempt, "boom"); !errors.Is(err, ErrStaleFencingToken) {
		t.Fatalf("expected ErrStaleFencingToken for forged attempt_id on FailAttempt, got %v", err)
	}

	// Advance clock past expiry without calling Reconcile().
	now = now.Add(25 * time.Second)

	if _, err := sched.RenewLease(renewed2, 10*time.Second); !errors.Is(err, ErrLeaseExpired) {
		t.Fatalf("expected ErrLeaseExpired on RenewLease, got %v", err)
	}
	// FailAttempt on expired lease must return ErrLeaseExpired (and reconcile), NOT mark attempt 'failed'.
	if err := sched.FailAttempt(renewed2, "late-failure"); !errors.Is(err, ErrLeaseExpired) {
		t.Fatalf("expected ErrLeaseExpired on late FailAttempt, got %v", err)
	}
	attempts, err := sched.ListAttempts("gex.lease.guards", 1, "t1")
	if err != nil || len(attempts) != 1 {
		t.Fatalf("ListAttempts: %v, len=%d", err, len(attempts))
	}
	if attempts[0].Status != "expired" {
		t.Fatalf("expected expired attempt status, got %s", attempts[0].Status)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_KilledWorkerRecoveryAndStaleResultRejection(t *testing.T) {
	sched, pep, cas, _ := newTestScheduler(t)

	now := time.Date(2026, 12, 30, 15, 10, 0, 0, time.UTC)
	sched.SetClock(func() time.Time { return now })

	g := makeValidGEXGraph("gex.crash.recovery", 1, 1, []GraphNode{
		makeNode("step1", "task", nil, 3),
		makeNode("step2", "verify", []string{"step1"}, 2),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	// Worker 1 claims step1 and crashes (never completes).
	l1, err := sched.ClaimNextTask("worker-crashed", 5*time.Second)
	if err != nil || l1 == nil {
		t.Fatalf("ClaimNextTask l1: %v, %v", l1, err)
	}

	// Advance clock past TTL; late worker 1 tries to commit before Reconcile() -> ErrLeaseExpired (triggers reconcile).
	now = now.Add(6 * time.Second)
	if err := sched.CompleteAttempt(*l1, map[string]any{"stale": 1}, ""); !errors.Is(err, ErrLeaseExpired) {
		t.Fatalf("expected ErrLeaseExpired before reconcile, got %v", err)
	}

	// While step1 is requeued ('ready'), stale worker 1 retries -> ErrStaleFencingToken.
	if err := sched.CompleteAttempt(*l1, map[string]any{"stale": 2}, ""); !errors.Is(err, ErrStaleFencingToken) {
		t.Fatalf("expected ErrStaleFencingToken while requeued, got %v", err)
	}

	// Worker 2 claims step1 with strictly higher fencing token and completes with real CAS artifact.
	l2, err := sched.ClaimNextTask("worker-healthy", 10*time.Second)
	if err != nil || l2 == nil {
		t.Fatalf("ClaimNextTask l2: %v, %v", l2, err)
	}
	if l2.FencingToken <= l1.FencingToken {
		t.Fatalf("expected monotonic fencing token > %d, got %d", l1.FencingToken, l2.FencingToken)
	}
	artRef, err := cas.Put([]byte("verified-step1-artifact"))
	if err != nil {
		t.Fatalf("cas.Put: %v", err)
	}
	if err := sched.CompleteAttempt(*l2, map[string]any{"winner": "worker-healthy"}, artRef); err != nil {
		t.Fatalf("CompleteAttempt l2: %v", err)
	}

	// Stale worker 1 submits late result AFTER worker 2 succeeded -> must be rejected without mutating winning state.
	if err := sched.CompleteAttempt(*l1, map[string]any{"winner": "stale"}, ""); !errors.Is(err, ErrStaleFencingToken) {
		t.Fatalf("expected ErrStaleFencingToken after winner commit, got %v", err)
	}

	tr, err := sched.GetTask("gex.crash.recovery", 1, "step1")
	if err != nil {
		t.Fatalf("GetTask: %v", err)
	}
	if tr.Status != "succeeded" || tr.WinningAttemptID != l2.AttemptID || tr.ResultArtifactRef != artRef {
		t.Fatalf("authoritative winning state corrupted: %+v", tr)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_IdempotentWinningCompletion(t *testing.T) {
	sched, pep, cas, _ := newTestScheduler(t)

	g := makeValidGEXGraph("gex.idempotent", 1, 1, []GraphNode{
		makeNode("a1", "task", nil, 2),
		makeNode("b1", "task", []string{"a1"}, 2),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	l, err := sched.ClaimNextTask("worker-1", 10*time.Second)
	if err != nil || l == nil {
		t.Fatalf("ClaimNextTask: %v, %v", l, err)
	}
	artRef, err := cas.Put([]byte("artifact-a1"))
	if err != nil {
		t.Fatalf("cas.Put: %v", err)
	}

	payload := map[string]any{"value": 42}
	if err := sched.CompleteAttempt(*l, payload, artRef); err != nil {
		t.Fatalf("first CompleteAttempt: %v", err)
	}
	beforeStale := countEventsByType(t, pep, "execution.stale_result.rejected")

	// Identical retry by winning attempt must be an idempotent no-op.
	if err := sched.CompleteAttempt(*l, payload, artRef); err != nil {
		t.Fatalf("idempotent second CompleteAttempt failed: %v", err)
	}
	if got := countEventsByType(t, pep, "execution.stale_result.rejected"); got != beforeStale {
		t.Fatalf("idempotent retry must not log stale_result.rejected (got %d, want %d)", got, beforeStale)
	}

	// Conflicting payload retry by winning attempt must be rejected without mutating committed result.
	if err := sched.CompleteAttempt(*l, map[string]any{"value": 99}, artRef); !errors.Is(err, ErrStaleFencingToken) {
		t.Fatalf("expected ErrStaleFencingToken on conflicting retry, got %v", err)
	}
	tr, _ := sched.GetTask("gex.idempotent", 1, "a1")
	if tr.ResultJSON != `{"value":42}` {
		t.Fatalf("committed result mutated: %s", tr.ResultJSON)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_FailedPrerequisiteBlockingAndBoundedRetries(t *testing.T) {
	sched, pep, _, _ := newTestScheduler(t)

	// Diamond + tail: a1 -> b1, a1 -> c1, b1 -> d1 -> e1, c1 -> d1
	g := makeValidGEXGraph("gex.blocking", 1, 2, []GraphNode{
		makeNode("a1", "task", nil, 1),
		makeNode("b1", "task", []string{"a1"}, 2),
		makeNode("c1", "task", []string{"a1"}, 1),
		makeNode("d1", "task", []string{"b1", "c1"}, 1),
		makeNode("e1", "verify", []string{"d1"}, 1),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	la, _ := sched.ClaimNextTask("w", 5*time.Second)
	if err := sched.CompleteAttempt(*la, map[string]any{"done": true}, ""); err != nil {
		t.Fatalf("complete a1: %v", err)
	}

	// Claim b1 and fail attempt 1 -> should requeue.
	lb1, _ := sched.ClaimNextTask("w", 5*time.Second)
	if lb1.NodeID != "b1" {
		t.Fatalf("expected deterministic b1 claim, got %s", lb1.NodeID)
	}
	if err := sched.FailAttempt(*lb1, "transient"); err != nil {
		t.Fatalf("FailAttempt b1 #1: %v", err)
	}
	tb, _ := sched.GetTask("gex.blocking", 1, "b1")
	if tb.Status != "ready" {
		t.Fatalf("expected b1 requeued to ready, got %s", tb.Status)
	}

	// Claim b1 attempt 2 (higher fencing token) and fail -> exhausts max_attempts, blocks d1 & e1.
	lb2, _ := sched.ClaimNextTask("w", 5*time.Second)
	if lb2.NodeID != "b1" || lb2.FencingToken <= lb1.FencingToken {
		t.Fatalf("unexpected second claim: %+v", lb2)
	}
	if err := sched.FailAttempt(*lb2, "permanent"); err != nil {
		t.Fatalf("FailAttempt b1 #2: %v", err)
	}

	td, _ := sched.GetTask("gex.blocking", 1, "d1")
	te, _ := sched.GetTask("gex.blocking", 1, "e1")
	if td.Status != "blocked" || te.Status != "blocked" {
		t.Fatalf("expected d1 & e1 blocked, got d1=%s e1=%s", td.Status, te.Status)
	}

	// c1 is independent of b1 and still completes cleanly; graph then transitions to 'failed'.
	lc, _ := sched.ClaimNextTask("w", 5*time.Second)
	if lc == nil || lc.NodeID != "c1" {
		t.Fatalf("expected c1 claimable, got %+v", lc)
	}
	if err := sched.CompleteAttempt(*lc, map[string]any{"ok": true}, ""); err != nil {
		t.Fatalf("complete c1: %v", err)
	}
	gs, err := sched.GetGraphStatus("gex.blocking", 1)
	if err != nil || gs != "failed" {
		t.Fatalf("expected graph status failed, got %q (err=%v)", gs, err)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_SingleWorkerEndToEndAndPEPConsistency(t *testing.T) {
	sched, pep, cas, _ := newTestScheduler(t)

	g := makeValidGEXGraph("gex.sprint001", 1, 1, []GraphNode{
		makeNode("plan", "task", nil, 2),
		makeNode("build", "task", []string{"plan"}, 2),
		makeNode("test", "test", []string{"build"}, 2),
		makeNode("verify", "verify", []string{"test"}, 1),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	var executed []string
	report, err := sched.RunSingleWorker(context.Background(), "flash-worker-1", 10*time.Second, func(ctx context.Context, lease Lease) (map[string]any, string, error) {
		executed = append(executed, lease.NodeID)
		ref, err := cas.Put([]byte("evidence:" + lease.NodeID))
		if err != nil {
			return nil, "", err
		}
		return map[string]any{"node": lease.NodeID, "latency_ms": nil}, ref, nil
	})
	if err != nil {
		t.Fatalf("RunSingleWorker: %v", err)
	}
	if report.Claimed != 4 || report.Succeeded != 4 || report.Failed != 0 || report.Canceled != 0 {
		t.Fatalf("unexpected WorkerRunReport: %+v", report)
	}
	wantOrder := []string{"plan", "build", "test", "verify"}
	for i, w := range wantOrder {
		if executed[i] != w {
			t.Fatalf("execution order[%d] = %s, want %s", i, executed[i], w)
		}
	}
	if st, _ := sched.GetGraphStatus("gex.sprint001", 1); st != "completed" {
		t.Fatalf("expected completed graph, got %s", st)
	}

	// Verify PEP chain, derived JSONL export, and replay side-effect blocking.
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
	jsonlPath := filepath.Join(t.TempDir(), "gex_events.jsonl")
	if n, err := pep.ExportPendingJSONL(jsonlPath); err != nil || n == 0 {
		t.Fatalf("ExportPendingJSONL: n=%d err=%v", n, err)
	}
	replayRep, err := pep.Replay(ReplayVerification, nil)
	if err != nil {
		t.Fatalf("Replay: %v", err)
	}
	if replayRep.SideEffectsBlocked == 0 || replayRep.EventsReplayed == 0 {
		t.Fatalf("expected non-zero replayed & blocked side-effect events: %+v", replayRep)
	}
}

func TestGEX_CancelPropagationRaceStress(t *testing.T) {
	sched, pep, _, _ := newTestScheduler(t)

	// 20 iterations under -race: CancelGraph must commit before canceling worker ctx so graph never flips to 'failed'.
	for iter := 0; iter < 20; iter++ {
		gid := fmt.Sprintf("gex.cancel.race.%02d", iter)
		g := makeValidGEXGraph(gid, 1, 1, []GraphNode{
			makeNode("work", "task", nil, 1),
			makeNode("after", "verify", []string{"work"}, 1),
		})
		if _, err := sched.SubmitGraph(g); err != nil {
			t.Fatalf("iter %d SubmitGraph: %v", iter, err)
		}

		started := make(chan struct{})
		done := make(chan WorkerRunReport, 1)
		errCh := make(chan error, 1)

		go func() {
			rep, err := sched.RunSingleWorker(context.Background(), "worker-race", 10*time.Second, func(ctx context.Context, lease Lease) (map[string]any, string, error) {
				close(started)
				<-ctx.Done()
				return nil, "", ctx.Err()
			})
			errCh <- err
			done <- rep
		}()

		<-started
		if err := sched.CancelGraph(gid, 1, "operator_abort"); err != nil {
			t.Fatalf("iter %d CancelGraph: %v", iter, err)
		}

		if err := <-errCh; err != nil {
			t.Fatalf("iter %d RunSingleWorker err: %v", iter, err)
		}
		rep := <-done
		if rep.Canceled != 1 || rep.Failed != 0 {
			t.Fatalf("iter %d: expected Canceled=1 Failed=0, got %+v", iter, rep)
		}
		if st, _ := sched.GetGraphStatus(gid, 1); st != "canceled" {
			t.Fatalf("iter %d: expected graph status canceled, got %s", iter, st)
		}
	}

	// CancelGraph on already-completed graph must NOT emit a contradictory task.graph.canceled event.
	doneGraph := makeValidGEXGraph("gex.cancel.completed", 1, 1, []GraphNode{makeNode("only", "task", nil, 1)})
	if _, err := sched.SubmitGraph(doneGraph); err != nil {
		t.Fatalf("SubmitGraph doneGraph: %v", err)
	}
	l, _ := sched.ClaimNextTask("w", 5*time.Second)
	if err := sched.CompleteAttempt(*l, map[string]any{"ok": true}, ""); err != nil {
		t.Fatalf("CompleteAttempt: %v", err)
	}
	cancelsBefore := countEventsByType(t, pep, "task.graph.canceled")
	if err := sched.CancelGraph("gex.cancel.completed", 1, "too_late"); err != nil {
		t.Fatalf("CancelGraph on completed graph: %v", err)
	}
	if got := countEventsByType(t, pep, "task.graph.canceled"); got != cancelsBefore {
		t.Fatalf("expected no task.graph.canceled event on already-completed graph")
	}
	if err := sched.CancelGraph("gex.does.not.exist", 1, "missing"); err == nil {
		t.Fatalf("expected error canceling nonexistent graph")
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX_CoordinatorRestartRecovery(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "restart.db")
	casDir := filepath.Join(dir, "cas")

	t0 := time.Date(2026, 12, 30, 16, 0, 0, 0, time.UTC)

	// Coordinator instance #1
	pep1, err := OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("OpenPEPStore #1: %v", err)
	}
	cas1, err := NewCASStore(casDir)
	if err != nil {
		t.Fatalf("NewCASStore #1: %v", err)
	}
	sched1, err := NewScheduler(pep1, cas1)
	if err != nil {
		t.Fatalf("NewScheduler #1: %v", err)
	}
	sched1.SetClock(func() time.Time { return t0 })

	gExp := makeValidGEXGraph("gex.restart.exp", 1, 1, []GraphNode{makeNode("n1", "task", nil, 2)})
	gLive := makeValidGEXGraph("gex.restart.live", 1, 1, []GraphNode{makeNode("n1", "task", nil, 2)})
	if _, err := sched1.SubmitGraph(gExp); err != nil {
		t.Fatalf("SubmitGraph gExp: %v", err)
	}
	if _, err := sched1.SubmitGraph(gLive); err != nil {
		t.Fatalf("SubmitGraph gLive: %v", err)
	}

	lExp, err := sched1.ClaimNextTask("w-crashed", 5*time.Second)
	if err != nil || lExp == nil {
		t.Fatalf("ClaimNextTask lExp: %v, %v", lExp, err)
	}
	lLive, err := sched1.ClaimNextTask("w-alive", 60*time.Second)
	if err != nil || lLive == nil {
		t.Fatalf("ClaimNextTask lLive: %v, %v", lLive, err)
	}

	// Simulate coordinator crash & restart by closing SQLite store and opening fresh instances.
	if err := pep1.Close(); err != nil {
		t.Fatalf("Close #1: %v", err)
	}

	pep2, err := OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("OpenPEPStore #2: %v", err)
	}
	defer pep2.Close()
	cas2, err := NewCASStore(casDir)
	if err != nil {
		t.Fatalf("NewCASStore #2: %v", err)
	}
	sched2, err := NewScheduler(pep2, cas2)
	if err != nil {
		t.Fatalf("NewScheduler #2: %v", err)
	}
	t1 := t0.Add(10 * time.Second) // lExp expired (5s), lLive still valid (60s)
	sched2.SetClock(func() time.Time { return t1 })

	recRep, err := sched2.Recover()
	if err != nil {
		t.Fatalf("Recover: %v", err)
	}
	if recRep.ExpiredLeases != 1 || recRep.RequeuedTasks != 1 {
		t.Fatalf("unexpected ReconcileReport: %+v", recRep)
	}

	// Unexpired lease survives restart and completes cleanly on new coordinator.
	if _, err := sched2.RenewLease(*lLive, 30*time.Second); err != nil {
		t.Fatalf("RenewLease after restart: %v", err)
	}
	if err := sched2.CompleteAttempt(*lLive, map[string]any{"survived": true}, ""); err != nil {
		t.Fatalf("CompleteAttempt lLive after restart: %v", err)
	}

	// Expired task gets claimed with strictly higher fencing token across restart.
	lRecovered, err := sched2.ClaimNextTask("w-recovery", 10*time.Second)
	if err != nil || lRecovered == nil {
		t.Fatalf("ClaimNextTask lRecovered: %v, %v", lRecovered, err)
	}
	if lRecovered.FencingToken <= lLive.FencingToken {
		t.Fatalf("fencing token did not remain monotonic across restart: %d <= %d", lRecovered.FencingToken, lLive.FencingToken)
	}
	if err := sched2.CompleteAttempt(*lRecovered, map[string]any{"recovered": true}, ""); err != nil {
		t.Fatalf("CompleteAttempt lRecovered: %v", err)
	}

	if st, _ := sched2.GetGraphStatus("gex.restart.exp", 1); st != "completed" {
		t.Fatalf("expected gex.restart.exp completed, got %s", st)
	}
	if st, _ := sched2.GetGraphStatus("gex.restart.live", 1); st != "completed" {
		t.Fatalf("expected gex.restart.live completed, got %s", st)
	}
	if err := pep2.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain after restart: %v", err)
	}
}
