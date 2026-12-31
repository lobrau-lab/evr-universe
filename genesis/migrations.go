package genesis

import (
	"fmt"
	"time"
)

type schemaMigration struct {
	version int
	name    string
	stmts   []string
}

var gexMigrations = []schemaMigration{
	{
		version: 1,
		name:    "gex_core_tables",
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS gex_graphs (
				graph_id TEXT NOT NULL,
				revision INTEGER NOT NULL,
				seed_id TEXT NOT NULL,
				graph_hash TEXT NOT NULL,
				status TEXT NOT NULL CHECK(status IN ('active', 'completed', 'failed', 'canceled')),
				canonical_json TEXT NOT NULL,
				topo_order_json TEXT NOT NULL,
				created_at TEXT NOT NULL,
				updated_at TEXT NOT NULL,
				PRIMARY KEY (graph_id, revision)
			);`,
			`CREATE TABLE IF NOT EXISTS gex_tasks (
				task_pk TEXT PRIMARY KEY,
				graph_id TEXT NOT NULL,
				revision INTEGER NOT NULL,
				node_id TEXT NOT NULL,
				node_type TEXT NOT NULL,
				agent TEXT NOT NULL,
				depends_on_json TEXT NOT NULL,
				max_attempts INTEGER NOT NULL,
				timeout_ms INTEGER NOT NULL,
				status TEXT NOT NULL CHECK(status IN ('pending', 'ready', 'running', 'succeeded', 'failed', 'blocked', 'canceled')),
				attempt_count INTEGER NOT NULL DEFAULT 0,
				active_attempt_id TEXT,
				active_fencing_token INTEGER NOT NULL DEFAULT 0,
				winning_attempt_id TEXT,
				result_artifact_ref TEXT,
				result_json TEXT,
				last_error TEXT,
				updated_at TEXT NOT NULL,
				FOREIGN KEY (graph_id, revision) REFERENCES gex_graphs(graph_id, revision)
			);`,
			`CREATE TABLE IF NOT EXISTS gex_attempts (
				attempt_id TEXT PRIMARY KEY,
				task_pk TEXT NOT NULL REFERENCES gex_tasks(task_pk),
				graph_id TEXT NOT NULL,
				revision INTEGER NOT NULL,
				node_id TEXT NOT NULL,
				attempt_no INTEGER NOT NULL,
				worker_id TEXT NOT NULL,
				fencing_token INTEGER NOT NULL UNIQUE,
				idempotency_key TEXT NOT NULL UNIQUE,
				status TEXT NOT NULL CHECK(status IN ('leased', 'running', 'succeeded', 'failed', 'expired', 'canceled', 'rejected_stale')),
				artifact_ref TEXT,
				result_json TEXT,
				error_msg TEXT,
				started_at TEXT NOT NULL,
				finished_at TEXT
			);`,
			`CREATE TABLE IF NOT EXISTS gex_fencing_seq (
				id INTEGER PRIMARY KEY CHECK(id = 1),
				next_token INTEGER NOT NULL
			);`,
			`INSERT OR IGNORE INTO gex_fencing_seq (id, next_token) VALUES (1, 1);`,
			`CREATE TABLE IF NOT EXISTS gex_leases (
				lease_id TEXT PRIMARY KEY,
				attempt_id TEXT NOT NULL UNIQUE REFERENCES gex_attempts(attempt_id),
				task_pk TEXT NOT NULL REFERENCES gex_tasks(task_pk),
				worker_id TEXT NOT NULL,
				fencing_token INTEGER NOT NULL UNIQUE,
				status TEXT NOT NULL CHECK(status IN ('active', 'renewed', 'released', 'expired', 'revoked')),
				acquired_at_ns INTEGER NOT NULL,
				expires_at_ns INTEGER NOT NULL,
				updated_at_ns INTEGER NOT NULL
			);`,
		},
	},
	{
		version: 2,
		name:    "gex_hardening_6a_6d",
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS gex_attempt_meta (
				attempt_id TEXT PRIMARY KEY REFERENCES gex_attempts(attempt_id),
				failure_class TEXT,
				boot_epoch TEXT NOT NULL
			);`,
			`CREATE TABLE IF NOT EXISTS gex_result_manifests (
				manifest_digest TEXT PRIMARY KEY,
				task_pk TEXT NOT NULL REFERENCES gex_tasks(task_pk),
				attempt_id TEXT NOT NULL UNIQUE REFERENCES gex_attempts(attempt_id),
				fencing_token INTEGER NOT NULL,
				artifact_ref TEXT,
				result_hash TEXT NOT NULL,
				created_at TEXT NOT NULL
			);`,
		},
	},
	{
		version: 3,
		name:    "gex_6e_cas_pins",
		stmts: []string{
			`CREATE TABLE IF NOT EXISTS gex_cas_pins (
				digest TEXT PRIMARY KEY,
				reason TEXT NOT NULL,
				pinned_by TEXT NOT NULL,
				pinned_at TEXT NOT NULL
			);`,
		},
	},
}

// ApplyGEXMigrations applies all pending versioned SQLite schema migrations atomically.
// Each migration runs in its own BEGIN IMMEDIATE transaction so an interrupted upgrade rolls back cleanly.
func ApplyGEXMigrations(db *sqliteDB, now time.Time) (int, error) {
	db.mu.Lock()
	defer db.mu.Unlock()

	if err := db.execLocked(`CREATE TABLE IF NOT EXISTS schema_migrations (
		version INTEGER PRIMARY KEY,
		name TEXT NOT NULL,
		applied_at TEXT NOT NULL
	);`); err != nil {
		return 0, err
	}

	applied := 0
	for _, m := range gexMigrations {
		rows, err := db.queryLocked("SELECT 1 FROM schema_migrations WHERE version = ?;", m.version)
		if err != nil {
			return applied, err
		}
		if len(rows) > 0 {
			continue
		}

		if err := db.execLocked("BEGIN IMMEDIATE;"); err != nil {
			return applied, err
		}
		committed := false
		for _, stmt := range m.stmts {
			if err := db.execLocked(stmt); err != nil {
				_ = db.execLocked("ROLLBACK;")
				return applied, fmt.Errorf("migration v%d (%s) failed: %w", m.version, m.name, err)
			}
		}
		if err := db.execLocked(
			"INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
			m.version, m.name, now.UTC().Format(time.RFC3339Nano),
		); err != nil {
			_ = db.execLocked("ROLLBACK;")
			return applied, fmt.Errorf("record migration v%d failed: %w", m.version, err)
		}
		if err := db.execLocked("COMMIT;"); err != nil {
			_ = db.execLocked("ROLLBACK;")
			return applied, err
		}
		committed = true
		_ = committed
		applied++
	}
	return applied, nil
}

// SchemaVersion returns the highest applied GEX migration version.
func (s *Scheduler) SchemaVersion() (int, error) {
	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()
	rows, err := s.pep.db.queryLocked("SELECT COALESCE(MAX(version), 0) FROM schema_migrations;")
	if err != nil {
		return 0, err
	}
	if len(rows) != 1 {
		return 0, nil
	}
	return int(rows[0][0].(int64)), nil
}
