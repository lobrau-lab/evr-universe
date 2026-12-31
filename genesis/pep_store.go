package genesis

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ReplayMode governs how historical PEP/1.0 events are replayed.
type ReplayMode string

const (
	ReplaySimulation   ReplayMode = "simulation"
	ReplayHistorical   ReplayMode = "historical"
	ReplayVerification ReplayMode = "verification"
)

// ReplayReport summarizes a completed replay pass.
type ReplayReport struct {
	Mode               ReplayMode
	EventsReplayed     int
	SideEffectsBlocked int
	LastSequence       int64
}

// PEPStore is the authoritative SQLite WAL PEP/1.0 event journal and transactional outbox.
// JSONL export is strictly derived and never blocks or invalidates a SQLite commit.
type PEPStore struct {
	db *sqliteDB
}

// OpenPEPStore opens (or initializes) the authoritative SQLite WAL database.
func OpenPEPStore(dbPath string) (*PEPStore, error) {
	if err := os.MkdirAll(filepath.Dir(dbPath), 0o755); err != nil {
		return nil, err
	}
	db, err := openSQLiteWAL(dbPath)
	if err != nil {
		return nil, err
	}
	s := &PEPStore{db: db}
	if err := s.initSchema(); err != nil {
		_ = db.Close()
		return nil, err
	}
	return s, nil
}

func (s *PEPStore) Close() error {
	return s.db.Close()
}

func (s *PEPStore) initSchema() error {
	s.db.mu.Lock()
	defer s.db.mu.Unlock()

	stmts := []string{
		`CREATE TABLE IF NOT EXISTS pep_events (
			sequence INTEGER PRIMARY KEY,
			event_id TEXT NOT NULL UNIQUE,
			event_type TEXT NOT NULL,
			trace_id TEXT NOT NULL,
			epistemic_state TEXT NOT NULL,
			previous_hash TEXT,
			event_hash TEXT NOT NULL UNIQUE,
			canonical_json TEXT NOT NULL,
			recorded_at TEXT NOT NULL
		);`,
		`CREATE TABLE IF NOT EXISTS pep_outbox (
			outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
			sequence INTEGER NOT NULL UNIQUE REFERENCES pep_events(sequence),
			event_id TEXT NOT NULL UNIQUE,
			status TEXT NOT NULL CHECK(status IN ('pending', 'published', 'failed')),
			attempts INTEGER NOT NULL DEFAULT 0,
			last_error TEXT,
			published_at TEXT
		);`,
		`CREATE TABLE IF NOT EXISTS pep_checkpoints (
			consumer_id TEXT PRIMARY KEY,
			last_sequence INTEGER NOT NULL,
			updated_at TEXT NOT NULL
		);`,
	}
	for _, stmt := range stmts {
		if err := s.db.execLocked(stmt); err != nil {
			return err
		}
	}
	return nil
}

func marshalCanonical(v any) (string, error) {
	var buf strings.Builder
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buf.String(), "\n"), nil
}

// Append atomically commits a PEP/1.0 event and its outbox publication intent in SQLite WAL.
// Duplicate event_id submissions are idempotent and return the already-committed event.
func (s *PEPStore) Append(ev EventEnvelope) (EventEnvelope, error) {
	s.db.mu.Lock()
	defer s.db.mu.Unlock()

	if err := s.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return EventEnvelope{}, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.db.execLocked("ROLLBACK;")
		}
	}()

	out, err := s.appendLocked(ev)
	if err != nil {
		return EventEnvelope{}, err
	}
	if err := s.db.execLocked("COMMIT;"); err != nil {
		return EventEnvelope{}, err
	}
	committed = true
	return out, nil
}

// appendLocked inserts a PEP/1.0 event and its outbox row inside an already-open
// SQLite transaction while s.db.mu is held. Used by Scheduler for atomic state+event commits.
func (s *PEPStore) appendLocked(ev EventEnvelope) (EventEnvelope, error) {
	// Idempotent deduplication by event_id.
	existing, err := s.db.queryLocked("SELECT canonical_json FROM pep_events WHERE event_id = ?;", ev.EventID)
	if err != nil {
		return EventEnvelope{}, err
	}
	if len(existing) == 1 {
		var prev EventEnvelope
		if err := json.Unmarshal([]byte(existing[0][0].(string)), &prev); err != nil {
			return EventEnvelope{}, err
		}
		return prev, nil
	}

	// Read authoritative chain tip.
	tipRows, err := s.db.queryLocked("SELECT sequence, event_hash FROM pep_events ORDER BY sequence DESC LIMIT 1;")
	if err != nil {
		return EventEnvelope{}, err
	}
	var nextSeq int64 = 1
	var prevHash *string
	if len(tipRows) == 1 {
		nextSeq = tipRows[0][0].(int64) + 1
		h := tipRows[0][1].(string)
		prevHash = &h
	}

	if ev.Protocol == "" {
		ev.Protocol = "PEP/1.0"
	}
	if ev.EventVersion == "" {
		ev.EventVersion = "1.0.0"
	}
	if ev.Timestamp.RecordedAt == "" {
		ev.Timestamp.RecordedAt = time.Now().UTC().Format(time.RFC3339Nano)
	}
	if ev.Timestamp.OccurredAt == "" {
		ev.Timestamp.OccurredAt = ev.Timestamp.RecordedAt
	}
	if ev.ArtifactRefs == nil {
		ev.ArtifactRefs = []string{}
	}
	if ev.Payload == nil {
		ev.Payload = map[string]any{}
	}

	ev.Sequence = nextSeq
	ev.Integrity.HashAlgorithm = "sha256"
	ev.Integrity.PreviousHash = prevHash
	evHash, err := ComputeEventHash(ev)
	if err != nil {
		return EventEnvelope{}, err
	}
	ev.Integrity.EventHash = evHash

	// Enforce full PEP/1.0 contract and epistemic boundaries before writing.
	if err := ValidateEventEnvelope(ev, prevHash); err != nil {
		return EventEnvelope{}, err
	}

	canonical, err := marshalCanonical(ev)
	if err != nil {
		return EventEnvelope{}, err
	}

	if err := s.db.execLocked(
		`INSERT INTO pep_events (sequence, event_id, event_type, trace_id, epistemic_state, previous_hash, event_hash, canonical_json, recorded_at)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);`,
		ev.Sequence, ev.EventID, ev.EventType, ev.Causality.TraceID, ev.EpistemicState,
		ev.Integrity.PreviousHash, ev.Integrity.EventHash, canonical, ev.Timestamp.RecordedAt,
	); err != nil {
		return EventEnvelope{}, err
	}

	if err := s.db.execLocked(
		`INSERT INTO pep_outbox (sequence, event_id, status, attempts) VALUES (?, ?, 'pending', 0);`,
		ev.Sequence, ev.EventID,
	); err != nil {
		return EventEnvelope{}, err
	}

	return ev, nil
}

// VerifyChain validates sequence continuity, hash linkage, and canonical SHA-256 digests across all committed events.
func (s *PEPStore) VerifyChain() error {
	s.db.mu.Lock()
	defer s.db.mu.Unlock()

	rows, err := s.db.queryLocked("SELECT sequence, previous_hash, event_hash, canonical_json FROM pep_events ORDER BY sequence ASC;")
	if err != nil {
		return err
	}

	var expectedSeq int64 = 1
	var expectedPrev *string
	for _, row := range rows {
		seq := row[0].(int64)
		if seq != expectedSeq {
			return fmt.Errorf("sequence gap detected: got %d, want %d", seq, expectedSeq)
		}
		var ev EventEnvelope
		if err := json.Unmarshal([]byte(row[3].(string)), &ev); err != nil {
			return fmt.Errorf("corrupt canonical_json at sequence %d: %w", seq, err)
		}
		if ev.Sequence != seq {
			return fmt.Errorf("sequence column/body mismatch at %d", seq)
		}
		if err := ValidateEventEnvelope(ev, expectedPrev); err != nil {
			return fmt.Errorf("integrity failure at sequence %d: %w", seq, err)
		}
		storedHash := row[2].(string)
		if ev.Integrity.EventHash != storedHash {
			return fmt.Errorf("event_hash column mismatch at sequence %d", seq)
		}
		h := storedHash
		expectedPrev = &h
		expectedSeq++
	}
	return nil
}

// ExportPendingJSONL derives a portable JSONL stream from committed SQLite outbox entries.
// Failures here never roll back or invalidate committed SQLite events.
func (s *PEPStore) ExportPendingJSONL(jsonlPath string) (int, error) {
	// Read already-exported event_ids so crash-recovery retries never duplicate lines.
	seen := make(map[string]bool)
	if f, err := os.Open(jsonlPath); err == nil {
		scanner := bufio.NewScanner(f)
		buf := make([]byte, 0, 64*1024)
		scanner.Buffer(buf, 4*1024*1024)
		for scanner.Scan() {
			var stub struct {
				EventID string `json:"event_id"`
			}
			if json.Unmarshal(scanner.Bytes(), &stub) == nil && stub.EventID != "" {
				seen[stub.EventID] = true
			}
		}
		_ = f.Close()
	}

	s.db.mu.Lock()
	pending, err := s.db.queryLocked(`
		SELECT o.outbox_id, o.event_id, e.canonical_json
		FROM pep_outbox o
		JOIN pep_events e ON e.sequence = o.sequence
		WHERE o.status IN ('pending', 'failed')
		ORDER BY o.sequence ASC;`)
	s.db.mu.Unlock()
	if err != nil {
		return 0, err
	}
	if len(pending) == 0 {
		return 0, nil
	}

	if err := os.MkdirAll(filepath.Dir(jsonlPath), 0o755); err != nil {
		return 0, err
	}
	f, err := os.OpenFile(jsonlPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	exported := 0
	for _, row := range pending {
		outboxID := row[0].(int64)
		eventID := row[1].(string)
		canonical := row[2].(string)

		if !seen[eventID] {
			if _, err := f.WriteString(canonical + "\n"); err != nil {
				s.recordOutboxFailure(outboxID, err.Error())
				return exported, err
			}
			if err := f.Sync(); err != nil {
				s.recordOutboxFailure(outboxID, err.Error())
				return exported, err
			}
			seen[eventID] = true
		}

		now := time.Now().UTC().Format(time.RFC3339Nano)
		s.db.mu.Lock()
		err := s.db.execLocked(
			`UPDATE pep_outbox SET status = 'published', attempts = attempts + 1, last_error = NULL, published_at = ? WHERE outbox_id = ?;`,
			now, outboxID,
		)
		s.db.mu.Unlock()
		if err != nil {
			return exported, err
		}
		exported++
	}
	return exported, nil
}

func (s *PEPStore) recordOutboxFailure(outboxID int64, msg string) {
	s.db.mu.Lock()
	defer s.db.mu.Unlock()
	_ = s.db.execLocked(
		`UPDATE pep_outbox SET status = 'failed', attempts = attempts + 1, last_error = ? WHERE outbox_id = ?;`,
		msg, outboxID,
	)
}

func isExternalSideEffectEvent(eventType string) bool {
	return strings.HasPrefix(eventType, "execution.") ||
		strings.HasPrefix(eventType, "tool.") ||
		strings.HasPrefix(eventType, "communication.")
}

// Replay verifies chain integrity and walks committed events in sequence order.
// In simulation/historical/verification modes, external side-effect events are blocked from invoking handlers.
func (s *PEPStore) Replay(mode ReplayMode, handler func(EventEnvelope) error) (ReplayReport, error) {
	if err := s.VerifyChain(); err != nil {
		return ReplayReport{Mode: mode}, err
	}

	s.db.mu.Lock()
	rows, err := s.db.queryLocked("SELECT canonical_json FROM pep_events ORDER BY sequence ASC;")
	s.db.mu.Unlock()
	if err != nil {
		return ReplayReport{Mode: mode}, err
	}

	report := ReplayReport{Mode: mode}
	for _, row := range rows {
		var ev EventEnvelope
		if err := json.Unmarshal([]byte(row[0].(string)), &ev); err != nil {
			return report, err
		}
		report.LastSequence = ev.Sequence
		if isExternalSideEffectEvent(ev.EventType) {
			report.SideEffectsBlocked++
			continue
		}
		if handler != nil {
			if err := handler(ev); err != nil {
				return report, err
			}
		}
		report.EventsReplayed++
	}
	return report, nil
}

// RecordSeedAuthorization records a binding Owner authorization event tied to the exact canonical seed hash.
func (s *PEPStore) RecordSeedAuthorization(seed Seed, approver string, traceID string) (EventEnvelope, error) {
	if isSelfOrAgentApprover(seed.Provenance.Generator, approver) {
		return EventEnvelope{}, errors.New("seed authorization requires independent non-agent owner approver")
	}
	seedHash, err := ComputeCanonicalHash(seed)
	if err != nil {
		return EventEnvelope{}, err
	}
	now := time.Now().UTC().Format(time.RFC3339Nano)
	ev := EventEnvelope{
		Protocol:     "PEP/1.0",
		EventID:      fmt.Sprintf("auth-%s-rev%d", seed.SeedID, seed.Revision),
		EventType:    "authority.seed.authorized",
		EventVersion: "1.0.0",
		Timestamp:    EventTimestamp{OccurredAt: now, RecordedAt: now, MonotonicNS: nil},
		Identity:     EventIdentity{ProducerID: approver, ProducerType: "owner", RuntimeID: "evr-universe"},
		Routing:      EventRouting{Source: "owner", Destination: "genesis", Channel: "authority"},
		Causality:    EventCausality{TraceID: traceID, SpanID: "auth_01", CorrelationID: seed.SeedID},
		Authorization: EventAuthorization{
			PolicyID:   "genesis-000-authority",
			DecisionID: fmt.Sprintf("approve-%s-rev%d", seed.SeedID, seed.Revision),
			Capability: "genesis.seed.authorize",
		},
		EpistemicState: "VERIFIED",
		Payload: map[string]any{
			"seed_id":    seed.SeedID,
			"seed_level": seed.Level,
			"seed_hash":  seedHash,
			"approver":   approver,
		},
		ArtifactRefs: []string{},
	}
	return s.Append(ev)
}
