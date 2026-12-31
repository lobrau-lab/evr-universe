package genesis

import (
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"
)

func TestGEX6E_LosslessRebuildAcrossAllSevenTables(t *testing.T) {
	sched, pep, cas, _ := newTestScheduler(t)

	g := makeValidGEXGraph("gex.6e.lossless", 1, 1, []GraphNode{
		makeNode("step1", "task", nil, 3),
		makeNode("step2", "verify", []string{"step1"}, 1),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	// Attempt 1 fails with classified transient error -> populates gex_attempt_meta.
	l1, err := sched.ClaimNextTask("w-1", 10*time.Second)
	if err != nil || l1 == nil {
		t.Fatalf("ClaimNextTask l1: %v, %v", l1, err)
	}
	if err := sched.FailAttemptClassified(*l1, FailureTransient, "temporary_glitch"); err != nil {
		t.Fatalf("FailAttemptClassified: %v", err)
	}

	// Attempt 2 succeeds with CAS artifact + immutable ResultManifest -> populates gex_result_manifests.
	l2, err := sched.ClaimNextTask("w-2", 10*time.Second)
	if err != nil || l2 == nil {
		t.Fatalf("ClaimNextTask l2: %v, %v", l2, err)
	}
	artRef, err := cas.Put([]byte("gex6e-step1-evidence"))
	if err != nil {
		t.Fatalf("cas.Put: %v", err)
	}
	resMap := map[string]any{"ok": true, "attempt": 2}
	if err := sched.CompleteAttempt(*l2, resMap, artRef); err != nil {
		t.Fatalf("CompleteAttempt l2: %v", err)
	}
	_, manifestDigest, err := sched.PutResultManifest(*l2, resMap, artRef)
	if err != nil {
		t.Fatalf("PutResultManifest: %v", err)
	}

	// Complete step2.
	l3, err := sched.ClaimNextTask("w-2", 10*time.Second)
	if err != nil || l3 == nil {
		t.Fatalf("ClaimNextTask l3: %v, %v", l3, err)
	}
	if err := sched.CompleteAttempt(*l3, map[string]any{"verified": true}, ""); err != nil {
		t.Fatalf("CompleteAttempt l3: %v", err)
	}

	// Live tables must pass full 7-table consistency check before rebuild.
	if err := sched.VerifyProjectionConsistency(); err != nil {
		t.Fatalf("pre-rebuild VerifyProjectionConsistency: %v", err)
	}

	// Rebuild from PEP and verify all 7 tables are reconstructed losslessly.
	rep, err := sched.RebuildProjectionsFromPEP()
	if err != nil {
		t.Fatalf("RebuildProjectionsFromPEP: %v", err)
	}
	if rep.GraphsRebuilt != 1 || rep.TasksRebuilt != 2 || rep.AttemptsRebuilt != 3 ||
		rep.LeasesRebuilt != 3 || rep.ManifestsRebuilt != 1 || rep.AttemptMetaRebuilt != 1 {
		t.Fatalf("incomplete 7-table rebuild report: %+v", rep)
	}
	if err := sched.VerifyProjectionConsistency(); err != nil {
		t.Fatalf("post-rebuild VerifyProjectionConsistency: %v", err)
	}

	// Zero-retention CAS GC after rebuild MUST NOT delete manifestDigest or artRef.
	gcRep, err := sched.CollectOrphanCASArtifacts(0, false)
	if err != nil {
		t.Fatalf("CollectOrphanCASArtifacts: %v", err)
	}
	if gcRep.Collected != 0 || gcRep.OrphansFound != 0 {
		t.Fatalf("expected 0 orphans after lossless rebuild, got %+v", gcRep)
	}
	if err := cas.Verify(manifestDigest); err != nil {
		t.Fatalf("manifestDigest lost after rebuild+GC: %v", err)
	}
	if err := cas.Verify(artRef); err != nil {
		t.Fatalf("artRef lost after rebuild+GC: %v", err)
	}
	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestGEX6E_FinalRowSQLHashAndSequenceTamperFailClosed(t *testing.T) {
	sched, pep, _, _ := newTestScheduler(t)

	g := makeValidGEXGraph("gex.6e.tamper", 1, 1, []GraphNode{
		makeNode("n1", "task", nil, 1),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}

	// Tamper the SQL event_hash column on the FINAL row (no subsequent row chains to it).
	pep.db.mu.Lock()
	err := pep.db.execLocked(
		`UPDATE pep_events SET event_hash = 'sha256:0000000000000000000000000000000000000000000000000000000000000000'
		 WHERE sequence = (SELECT MAX(sequence) FROM pep_events);`,
	)
	pep.db.mu.Unlock()
	if err != nil {
		t.Fatalf("inject tamper: %v", err)
	}

	if _, err := sched.RebuildProjectionsFromPEP(); err == nil {
		t.Fatal("expected RebuildProjectionsFromPEP to fail closed on final-row SQL event_hash tamper")
	}

	// Authoritative graph row must remain intact because rebuild rolled back.
	if st, err := sched.GetGraphStatus("gex.6e.tamper", 1); err != nil || st != "active" {
		t.Fatalf("expected rolled-back graph status active, got %q (err=%v)", st, err)
	}
}

func TestGEX6E_ProjectionConsistencyDetectsAllTableDrift(t *testing.T) {
	sched, pep, cas, _ := newTestScheduler(t)

	g := makeValidGEXGraph("gex.6e.drift", 1, 1, []GraphNode{
		makeNode("n1", "task", nil, 2),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}
	l1, _ := sched.ClaimNextTask("w-1", 10*time.Second)
	_ = sched.FailAttemptClassified(*l1, FailureTransient, "err1")
	l2, _ := sched.ClaimNextTask("w-2", 10*time.Second)
	art, _ := cas.Put([]byte("drift-art"))
	_ = sched.CompleteAttempt(*l2, map[string]any{"ok": true}, art)
	_, _, _ = sched.PutResultManifest(*l2, map[string]any{"ok": true}, art)

	mutations := []struct {
		name string
		sql  string
	}{
		{"attempts_drift", "UPDATE gex_attempts SET status = 'failed' WHERE attempt_no = 2;"},
		{"leases_drift", "UPDATE gex_leases SET status = 'expired' WHERE fencing_token = 2;"},
		{"fencing_seq_drift", "UPDATE gex_fencing_seq SET next_token = 1 WHERE id = 1;"},
		{"manifest_drift", "UPDATE gex_result_manifests SET result_hash = 'sha256:bad';"},
		{"attempt_meta_drift", "UPDATE gex_attempt_meta SET failure_class = 'permanent';"},
	}

	for _, m := range mutations {
		pep.db.mu.Lock()
		err := pep.db.execLocked(m.sql)
		pep.db.mu.Unlock()
		if err != nil {
			t.Fatalf("%s inject sql: %v", m.name, err)
		}
		if err := sched.VerifyProjectionConsistency(); !errors.Is(err, ErrProjectionMismatch) {
			t.Fatalf("%s: expected ErrProjectionMismatch, got %v", m.name, err)
		}
		// Self-heal via rebuild before testing next drift table.
		if _, err := sched.RebuildProjectionsFromPEP(); err != nil {
			t.Fatalf("%s rebuild heal: %v", m.name, err)
		}
	}
}

func TestGEX6E_CASAttemptMarkRootAndDurablePins(t *testing.T) {
	sched, pep, cas, _ := newTestScheduler(t)

	g := makeValidGEXGraph("gex.6e.casroots", 1, 1, []GraphNode{
		makeNode("n1", "task", nil, 2),
	})
	if _, err := sched.SubmitGraph(g); err != nil {
		t.Fatalf("SubmitGraph: %v", err)
	}
	l1, _ := sched.ClaimNextTask("w-1", 10*time.Second)

	// Attach an artifact ONLY to gex_attempts.artifact_ref (not on gex_tasks, not in pep_events).
	attemptOnlyArt, err := cas.Put([]byte("historical-attempt-only-artifact"))
	if err != nil {
		t.Fatalf("cas.Put attemptOnlyArt: %v", err)
	}
	pep.db.mu.Lock()
	err = pep.db.execLocked("UPDATE gex_attempts SET artifact_ref = ? WHERE attempt_id = ?;", attemptOnlyArt, l1.AttemptID)
	pep.db.mu.Unlock()
	if err != nil {
		t.Fatalf("update attempt artifact_ref: %v", err)
	}

	// Publish a pinned artifact and an unreferenced orphan artifact.
	pinnedDigest, err := sched.PutPinnedCASArtifact([]byte("pinned-retention-root"), "owner_retention", "owner:tk")
	if err != nil {
		t.Fatalf("PutPinnedCASArtifact: %v", err)
	}
	orphanDigest, err := cas.Put([]byte("true-orphan-artifact"))
	if err != nil {
		t.Fatalf("cas.Put orphan: %v", err)
	}

	orphans, err := sched.FindOrphanCASArtifacts()
	if err != nil {
		t.Fatalf("FindOrphanCASArtifacts: %v", err)
	}
	if len(orphans) != 1 || orphans[0] != orphanDigest {
		t.Fatalf("expected only orphanDigest=%s, got %v", orphanDigest, orphans)
	}

	gcRep, err := sched.CollectOrphanCASArtifacts(0, false)
	if err != nil {
		t.Fatalf("CollectOrphanCASArtifacts: %v", err)
	}
	if gcRep.Collected != 1 {
		t.Fatalf("expected 1 collected orphan, got %+v", gcRep)
	}
	if err := cas.Verify(attemptOnlyArt); err != nil {
		t.Fatalf("attempt-only artifact was wrongly deleted: %v", err)
	}
	if err := cas.Verify(pinnedDigest); err != nil {
		t.Fatalf("pinned artifact was wrongly deleted: %v", err)
	}

	// Unpinning allows subsequent GC to collect it.
	if err := sched.UnpinCASArtifact(pinnedDigest); err != nil {
		t.Fatalf("UnpinCASArtifact: %v", err)
	}
	gcRep2, err := sched.CollectOrphanCASArtifacts(0, false)
	if err != nil || gcRep2.Collected != 1 {
		t.Fatalf("expected unpinned artifact collected, got %+v (err=%v)", gcRep2, err)
	}
}

func TestGEX6E_ConcurrentCASPublicationPinningAndZeroRetentionGC(t *testing.T) {
	sched, _, cas, _ := newTestScheduler(t)

	const total = 30
	published := make([]string, total)

	var wg sync.WaitGroup
	stopGC := make(chan struct{})

	// Concurrent zero-retention GC loop.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stopGC:
				return
			default:
				if _, err := sched.CollectOrphanCASArtifacts(0, false); err != nil {
					t.Errorf("concurrent GC error: %v", err)
					return
				}
			}
		}
	}()

	// Concurrent publishers atomically writing and pinning artifacts.
	var pubWG sync.WaitGroup
	for i := 0; i < total; i++ {
		pubWG.Add(1)
		go func(idx int) {
			defer pubWG.Done()
			d, err := sched.PutPinnedCASArtifact(
				[]byte(fmt.Sprintf("concurrent-pinned-artifact-%03d", idx)),
				"race_test",
				"verifier",
			)
			if err != nil {
				t.Errorf("PutPinnedCASArtifact %d: %v", idx, err)
				return
			}
			published[idx] = d
		}(i)
	}
	pubWG.Wait()
	close(stopGC)
	wg.Wait()

	// Every single published & pinned artifact MUST survive intact.
	for i, d := range published {
		if d == "" {
			t.Fatalf("missing digest at index %d", i)
		}
		if err := cas.Verify(d); err != nil {
			t.Fatalf("concurrent GC corrupted or deleted live pinned artifact %d (%s): %v", i, d, err)
		}
	}
}
