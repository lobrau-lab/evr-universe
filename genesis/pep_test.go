package genesis

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func makeTestEvent(eventID, eventType, producerType, epistemic string) EventEnvelope {
	now := time.Now().UTC().Format(time.RFC3339Nano)
	return EventEnvelope{
		Protocol:     "PEP/1.0",
		EventID:      eventID,
		EventType:    eventType,
		EventVersion: "1.0.0",
		Timestamp:    EventTimestamp{OccurredAt: now, RecordedAt: now, MonotonicNS: nil},
		Identity: EventIdentity{
			ProducerID:   producerType + "-01",
			ProducerType: producerType,
			RuntimeID:    "evr-universe",
		},
		Routing: EventRouting{
			Source:      producerType,
			Destination: "genesis",
			Channel:     "pep",
		},
		Causality: EventCausality{
			TraceID:       "trace-stage5-001",
			SpanID:        "span-" + eventID,
			CorrelationID: "corr-stage5",
		},
		Authorization: EventAuthorization{
			PolicyID:   "genesis-000-policy",
			DecisionID: "dec-" + eventID,
			Capability: "pep.write",
		},
		EpistemicState: epistemic,
		Payload: map[string]any{
			"note":    "stage5-test",
			"latency": nil, // DS-004: unknown telemetry remains null
		},
		ArtifactRefs: []string{},
	}
}

func TestPEPStore_AuthoritativeCommitDecoupledFromJSONL(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "evr.db")

	store, err := OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("OpenPEPStore failed: %v", err)
	}
	defer store.Close()

	// Verify WAL journal mode is active.
	store.db.mu.Lock()
	modeRows, err := store.db.queryLocked("PRAGMA journal_mode;")
	store.db.mu.Unlock()
	if err != nil {
		t.Fatalf("PRAGMA journal_mode query failed: %v", err)
	}
	if len(modeRows) != 1 || strings.ToLower(fmt.Sprint(modeRows[0][0])) != "wal" {
		t.Fatalf("expected WAL journal_mode, got %v", modeRows)
	}

	ev, err := store.Append(makeTestEvent("evt-decoupled-001", "observation.recorded", "supervisor", "OBSERVED"))
	if err != nil {
		t.Fatalf("Append failed: %v", err)
	}
	if ev.Sequence != 1 {
		t.Fatalf("expected sequence 1, got %d", ev.Sequence)
	}

	// Pass a directory path as JSONL destination to force an export failure.
	badJSONLPath := filepath.Join(dir, "blocked-dir")
	if err := os.MkdirAll(badJSONLPath, 0o755); err != nil {
		t.Fatalf("mkdir failed: %v", err)
	}
	if _, err := store.ExportPendingJSONL(badJSONLPath); err == nil {
		t.Fatalf("expected ExportPendingJSONL to fail on directory path")
	}

	// Committed SQLite event must remain intact and valid despite JSONL failure.
	if err := store.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain failed after JSONL error: %v", err)
	}

	// Recovery: exporting to a valid path later succeeds without losing the event.
	goodJSONLPath := filepath.Join(dir, "events.jsonl")
	n, err := store.ExportPendingJSONL(goodJSONLPath)
	if err != nil {
		t.Fatalf("ExportPendingJSONL recovery failed: %v", err)
	}
	if n != 1 {
		t.Fatalf("expected 1 exported event, got %d", n)
	}
}

func TestPEPStore_OutboxAndDerivedJSONLIdempotency(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "evr.db")
	jsonlPath := filepath.Join(dir, "derived", "events.jsonl")

	store, err := OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("OpenPEPStore failed: %v", err)
	}

	ev1, err := store.Append(makeTestEvent("evt-outbox-001", "observation.recorded", "supervisor", "OBSERVED"))
	if err != nil {
		t.Fatalf("Append ev1 failed: %v", err)
	}
	ev2, err := store.Append(makeTestEvent("evt-outbox-002", "knowledge.verified", "verifier", "VERIFIED"))
	if err != nil {
		t.Fatalf("Append ev2 failed: %v", err)
	}

	// Simulate crash after writing ev1 to JSONL but before marking pep_outbox row published.
	if err := os.MkdirAll(filepath.Dir(jsonlPath), 0o755); err != nil {
		t.Fatalf("mkdir failed: %v", err)
	}
	raw1, err := marshalCanonical(ev1)
	if err != nil {
		t.Fatalf("marshalCanonical failed: %v", err)
	}
	if err := os.WriteFile(jsonlPath, []byte(raw1+"\n"), 0o644); err != nil {
		t.Fatalf("write pre-crash jsonl failed: %v", err)
	}

	// Close and reopen store to verify WAL durability across restart.
	if err := store.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	store, err = OpenPEPStore(dbPath)
	if err != nil {
		t.Fatalf("reopen OpenPEPStore failed: %v", err)
	}
	defer store.Close()

	// ExportPendingJSONL must deduplicate ev1 and append only ev2.
	exported, err := store.ExportPendingJSONL(jsonlPath)
	if err != nil {
		t.Fatalf("ExportPendingJSONL failed: %v", err)
	}
	if exported != 2 {
		t.Fatalf("expected 2 outbox entries reconciled, got %d", exported)
	}

	// Second call must be a no-op.
	exportedAgain, err := store.ExportPendingJSONL(jsonlPath)
	if err != nil {
		t.Fatalf("second ExportPendingJSONL failed: %v", err)
	}
	if exportedAgain != 0 {
		t.Fatalf("expected 0 pending entries on second export, got %d", exportedAgain)
	}

	data, err := os.ReadFile(jsonlPath)
	if err != nil {
		t.Fatalf("read jsonl failed: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected exactly 2 JSONL lines (no duplicate), got %d", len(lines))
	}
	if !strings.Contains(lines[0], ev1.EventID) || !strings.Contains(lines[1], ev2.EventID) {
		t.Fatalf("unexpected JSONL line ordering or content: %v", lines)
	}
}

func TestPEPStore_HashChainAndTamperDetection(t *testing.T) {
	dir := t.TempDir()
	store, err := OpenPEPStore(filepath.Join(dir, "evr.db"))
	if err != nil {
		t.Fatalf("OpenPEPStore failed: %v", err)
	}
	defer store.Close()

	for i := 1; i <= 3; i++ {
		if _, err := store.Append(makeTestEvent(
			fmt.Sprintf("evt-chain-%03d", i),
			"observation.recorded",
			"supervisor",
			"OBSERVED",
		)); err != nil {
			t.Fatalf("Append %d failed: %v", i, err)
		}
	}

	if err := store.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain failed on valid chain: %v", err)
	}

	// Directly tamper with event 2's stored canonical_json payload in SQLite.
	store.db.mu.Lock()
	err = store.db.execLocked(
		`UPDATE pep_events SET canonical_json = REPLACE(canonical_json, 'stage5-test', 'tampered-payload') WHERE sequence = 2;`,
	)
	store.db.mu.Unlock()
	if err != nil {
		t.Fatalf("tamper SQL failed: %v", err)
	}

	if err := store.VerifyChain(); err == nil {
		t.Fatalf("expected VerifyChain to detect payload tampering at sequence 2")
	}
}

func TestPEPStore_AuthorizeSeed001AndReplaySafety(t *testing.T) {
	rawSeed, err := os.ReadFile(filepath.Join("seeds", "seed_001_data_pep.json"))
	if err != nil {
		t.Fatalf("read seed_001_data_pep.json failed: %v", err)
	}
	var seed Seed
	if err := json.Unmarshal(rawSeed, &seed); err != nil {
		t.Fatalf("unmarshal seed failed: %v", err)
	}

	dir := t.TempDir()
	store, err := OpenPEPStore(filepath.Join(dir, "evr.db"))
	if err != nil {
		t.Fatalf("OpenPEPStore failed: %v", err)
	}
	defer store.Close()

	// Reject agent self-authorization.
	if _, err := store.RecordSeedAuthorization(seed, "agent:executor", "trace-bad"); err == nil {
		t.Fatalf("expected RecordSeedAuthorization to reject agent approver")
	}

	// Record binding Owner authorization event.
	authEv, err := store.RecordSeedAuthorization(seed, "owner:tk", "trace-auth-seed-001")
	if err != nil {
		t.Fatalf("RecordSeedAuthorization failed: %v", err)
	}
	expectedSeedHash, err := ComputeCanonicalHash(seed)
	if err != nil {
		t.Fatalf("ComputeCanonicalHash failed: %v", err)
	}
	if authEv.Payload["seed_hash"] != expectedSeedHash {
		t.Fatalf("seed_hash mismatch: got %v, want %s", authEv.Payload["seed_hash"], expectedSeedHash)
	}

	// Append an external side-effect event to confirm Replay blocks it.
	if _, err := store.Append(makeTestEvent("evt-exec-001", "execution.started", "agent", "OBSERVED")); err != nil {
		t.Fatalf("Append execution.started failed: %v", err)
	}

	var replayedIDs []string
	report, err := store.Replay(ReplaySimulation, func(ev EventEnvelope) error {
		replayedIDs = append(replayedIDs, ev.EventID)
		return nil
	})
	if err != nil {
		t.Fatalf("Replay failed: %v", err)
	}
	if report.EventsReplayed != 1 || report.SideEffectsBlocked != 1 || report.LastSequence != 2 {
		t.Fatalf("unexpected replay report: %+v", report)
	}
	if len(replayedIDs) != 1 || replayedIDs[0] != authEv.EventID {
		t.Fatalf("expected only authorization event replayed, got %v", replayedIDs)
	}
}

func TestCASStore_ImmutabilityAndCorruptionDetection(t *testing.T) {
	dir := t.TempDir()
	cas, err := NewCASStore(filepath.Join(dir, "cas"))
	if err != nil {
		t.Fatalf("NewCASStore failed: %v", err)
	}

	payload := []byte("immutable-genesis-artifact-v1")
	digest, err := cas.Put(payload)
	if err != nil {
		t.Fatalf("CAS Put failed: %v", err)
	}

	// Duplicate Put is idempotent and returns same digest.
	digest2, err := cas.Put(payload)
	if err != nil || digest2 != digest {
		t.Fatalf("idempotent Put failed: %v (got %s, want %s)", err, digest2, digest)
	}

	got, err := cas.Get(digest)
	if err != nil || string(got) != string(payload) {
		t.Fatalf("CAS Get failed: %v, got %q", err, string(got))
	}

	// Verify read-only permissions (0o444).
	objPath, err := cas.objectPath(digest)
	if err != nil {
		t.Fatalf("objectPath failed: %v", err)
	}
	info, err := os.Stat(objPath)
	if err != nil {
		t.Fatalf("Stat failed: %v", err)
	}
	if info.Mode().Perm()&0o222 != 0 {
		t.Fatalf("expected read-only CAS object permissions, got %o", info.Mode().Perm())
	}

	// Simulate on-disk bitrot and confirm Verify/Get catch it.
	if err := os.Chmod(objPath, 0o644); err != nil {
		t.Fatalf("chmod failed: %v", err)
	}
	if err := os.WriteFile(objPath, []byte("corrupted-artifact-bytes"), 0o444); err != nil {
		t.Fatalf("corrupt write failed: %v", err)
	}
	if err := cas.Verify(digest); err == nil {
		t.Fatalf("expected CAS Verify to fail after bitrot")
	}
}

func TestPEPStore_ConcurrentAppendRace(t *testing.T) {
	dir := t.TempDir()
	store, err := OpenPEPStore(filepath.Join(dir, "evr.db"))
	if err != nil {
		t.Fatalf("OpenPEPStore failed: %v", err)
	}
	defer store.Close()

	const workers = 8
	const perWorker = 5
	var wg sync.WaitGroup
	errCh := make(chan error, workers*perWorker)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				id := fmt.Sprintf("evt-race-w%02d-i%02d", worker, i)
				ev := makeTestEvent(id, "observation.recorded", "supervisor", "OBSERVED")
				committed, err := store.Append(ev)
				if err != nil {
					errCh <- err
					return
				}
				// Re-submit same event_id to test concurrent idempotency.
				dup, err := store.Append(ev)
				if err != nil {
					errCh <- err
					return
				}
				if dup.Sequence != committed.Sequence || dup.Integrity.EventHash != committed.Integrity.EventHash {
					errCh <- fmt.Errorf("duplicate event_id %s returned mismatched seq/hash", id)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)

	for err := range errCh {
		t.Fatalf("concurrent Append error: %v", err)
	}

	if err := store.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain failed after concurrent appends: %v", err)
	}

	report, err := store.Replay(ReplayVerification, nil)
	if err != nil {
		t.Fatalf("Replay failed: %v", err)
	}
	if report.EventsReplayed != workers*perWorker || report.LastSequence != workers*perWorker {
		t.Fatalf("expected %d contiguous events, got %+v", workers*perWorker, report)
	}
}
