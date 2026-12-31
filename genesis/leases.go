package genesis

import (
	"errors"
	"fmt"
	"time"
)

var (
	ErrStaleFencingToken   = errors.New("stale fencing token")
	ErrLeaseExpired        = errors.New("lease expired")
	ErrLeaseNotActive      = errors.New("lease not active")
	ErrTaskCanceled        = errors.New("task canceled")
	ErrGraphRevisionExists = errors.New("graph revision already committed")
	ErrClockRegression     = errors.New("clock regression prevented lease extension")
)

// Lease represents temporary execution authority granted to a worker for a single attempt.
// A lease never grants ownership of task truth; only the coordinator commits authoritative state.
type Lease struct {
	LeaseID        string
	AttemptID      string
	TaskPK         string
	GraphID        string
	Revision       int
	NodeID         string
	AttemptNo      int
	WorkerID       string
	FencingToken   int64
	IdempotencyKey string
	TimeoutMS      int64
	Status         string
	AcquiredAt     time.Time
	ExpiresAt      time.Time
}

func initLeaseSchemaLocked(db *sqliteDB) error {
	stmts := []string{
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
	}
	for _, stmt := range stmts {
		if err := db.execLocked(stmt); err != nil {
			return err
		}
	}
	return nil
}

// nextFencingTokenLocked allocates a strictly monotonically increasing fencing token persisted in SQLite.
func nextFencingTokenLocked(db *sqliteDB) (int64, error) {
	rows, err := db.queryLocked("SELECT next_token FROM gex_fencing_seq WHERE id = 1;")
	if err != nil {
		return 0, err
	}
	if len(rows) != 1 {
		return 0, errors.New("gex_fencing_seq row missing")
	}
	token := rows[0][0].(int64)
	if err := db.execLocked("UPDATE gex_fencing_seq SET next_token = ? WHERE id = 1;", token+1); err != nil {
		return 0, err
	}
	return token, nil
}

func insertLeaseLocked(db *sqliteDB, l Lease) error {
	nowNS := l.AcquiredAt.UTC().UnixNano()
	return db.execLocked(
		`INSERT INTO gex_leases (lease_id, attempt_id, task_pk, worker_id, fencing_token, status, acquired_at_ns, expires_at_ns, updated_at_ns)
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);`,
		l.LeaseID, l.AttemptID, l.TaskPK, l.WorkerID, l.FencingToken, l.Status,
		nowNS, l.ExpiresAt.UTC().UnixNano(), nowNS,
	)
}

// RenewLease extends an active lease if and only if the worker holds the current valid fencing token
// and the lease has not yet expired.
func (s *Scheduler) RenewLease(lease Lease, ttl time.Duration) (Lease, error) {
	if ttl <= 0 {
		return Lease{}, errors.New("lease ttl must be positive")
	}

	s.pep.db.mu.Lock()
	defer s.pep.db.mu.Unlock()

	if err := s.pep.db.execLocked("BEGIN IMMEDIATE;"); err != nil {
		return Lease{}, err
	}
	committed := false
	defer func() {
		if !committed {
			_ = s.pep.db.execLocked("ROLLBACK;")
		}
	}()

	now := s.now()
	nowNS := now.UnixNano()

	rows, err := s.pep.db.queryLocked(
		`SELECT l.attempt_id, l.worker_id, l.fencing_token, l.status, l.expires_at_ns, l.updated_at_ns, t.status, t.active_fencing_token, g.status
		 FROM gex_leases l
		 JOIN gex_tasks t ON t.task_pk = l.task_pk
		 JOIN gex_graphs g ON g.graph_id = t.graph_id AND g.revision = t.revision
		 WHERE l.lease_id = ?;`,
		lease.LeaseID,
	)
	if err != nil {
		return Lease{}, err
	}
	if len(rows) != 1 {
		return Lease{}, ErrLeaseNotActive
	}

	dbAttemptID := rows[0][0].(string)
	dbWorker := rows[0][1].(string)
	dbToken := rows[0][2].(int64)
	leaseStatus := rows[0][3].(string)
	expiresAtNS := rows[0][4].(int64)
	updatedAtNS := rows[0][5].(int64)
	taskStatus := rows[0][6].(string)
	activeToken := rows[0][7].(int64)
	graphStatus := rows[0][8].(string)

	if graphStatus == "canceled" || taskStatus == "canceled" || leaseStatus == "revoked" {
		return Lease{}, ErrTaskCanceled
	}
	if dbAttemptID != lease.AttemptID || dbWorker != lease.WorkerID || dbToken != lease.FencingToken || activeToken != lease.FencingToken {
		return Lease{}, ErrStaleFencingToken
	}
	if leaseStatus != "active" && leaseStatus != "renewed" {
		return Lease{}, ErrLeaseNotActive
	}
	if nowNS < updatedAtNS {
		return Lease{}, ErrClockRegression
	}
	if nowNS >= expiresAtNS {
		return Lease{}, ErrLeaseExpired
	}

	newExp := now.Add(ttl)
	if err := s.pep.db.execLocked(
		`UPDATE gex_leases SET status = 'renewed', expires_at_ns = ?, updated_at_ns = ? WHERE lease_id = ?;`,
		newExp.UnixNano(), nowNS, lease.LeaseID,
	); err != nil {
		return Lease{}, err
	}

	ev := s.makeCoordinatorEvent(
		fmt.Sprintf("lease-renew-%s-%d-%d", lease.LeaseID, nowNS, s.nextEventSeq()),
		"task.lease.renewed",
		lease.GraphID,
		lease.NodeID,
		"OBSERVED",
		map[string]any{
			"lease_id":      lease.LeaseID,
			"attempt_id":    lease.AttemptID,
			"worker_id":     lease.WorkerID,
			"fencing_token": lease.FencingToken,
			"expires_at":    newExp.UTC().Format(time.RFC3339Nano),
		},
		nil,
		now,
	)
	if _, err := s.pep.appendLocked(ev); err != nil {
		return Lease{}, err
	}

	if err := s.pep.db.execLocked("COMMIT;"); err != nil {
		return Lease{}, err
	}
	committed = true

	updated := lease
	updated.Status = "renewed"
	updated.ExpiresAt = newExp
	return updated, nil
}
