package main

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultMetalLockPath     = "/tmp/deepclaw-locks/metal_compute.lock"
	defaultMetalLeaseTimeout = 15 * time.Second
	defaultSupervisorGrantS  = 60.0
	metalLeasePollInterval   = 15 * time.Millisecond
)

// MetalLeaseConfig configures the two-layer Metal lease acquired before GPU work:
//  1. Nova-Claw MetalLeaseSupervisor UDS socket (if present on disk)
//  2. POSIX exclusive flock on metal_compute.lock
type MetalLeaseConfig struct {
	SupervisorSock string
	LockPath       string
	WaitTimeout    time.Duration
	GrantSeconds   float64
	Disabled       bool
}

func DefaultMetalLeaseConfigFromEnv() MetalLeaseConfig {
	cfg := MetalLeaseConfig{
		LockPath:     defaultMetalLockPath,
		WaitTimeout:  defaultMetalLeaseTimeout,
		GrantSeconds: defaultSupervisorGrantS,
		Disabled:     os.Getenv("EVR_METAL_LEASE_DISABLE") == "1",
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		cfg.SupervisorSock = filepath.Join(home, ".deepclaw", "supervisor.sock")
	}
	if v := strings.TrimSpace(os.Getenv("EVR_SUPERVISOR_SOCK")); v != "" {
		cfg.SupervisorSock = v
	}
	if v := strings.TrimSpace(os.Getenv("EVR_METAL_LOCK_PATH")); v != "" {
		cfg.LockPath = v
	}
	if v := strings.TrimSpace(os.Getenv("EVR_METAL_LEASE_TIMEOUT_MS")); v != "" {
		if ms, err := strconv.Atoi(v); err == nil && ms > 0 {
			cfg.WaitTimeout = time.Duration(ms) * time.Millisecond
		}
	}
	return cfg
}

// MetalLease represents an acquired GPU lease. Release is idempotent and safe
// to call via defer on success, error, panic, or cancellation.
type MetalLease struct {
	once      sync.Once
	lockFile  *os.File
	udsConn   net.Conn
	udsReader *bufio.Reader
	udsToken  string
	udsID     string
	pid       int
}

func (l *MetalLease) Release() {
	if l == nil {
		return
	}
	l.once.Do(func() {
		// Release in strict reverse acquisition order: flock first, then supervisor UDS.
		if l.lockFile != nil {
			_ = syscall.Flock(int(l.lockFile.Fd()), syscall.LOCK_UN)
			_ = l.lockFile.Close()
			l.lockFile = nil
		}
		if l.udsConn != nil {
			if l.udsToken != "" {
				_ = l.udsConn.SetWriteDeadline(time.Now().Add(2 * time.Second))
				msg := map[string]any{
					"op":       "release",
					"pid":      l.pid,
					"token":    l.udsToken,
					"lease_id": l.udsID,
					"settled":  false,
				}
				if b, err := json.Marshal(msg); err == nil {
					_, _ = l.udsConn.Write(append(b, '\n'))
					// Best-effort drain of one response line before closing.
					if l.udsReader != nil {
						_ = l.udsConn.SetReadDeadline(time.Now().Add(500 * time.Millisecond))
						_, _ = l.udsReader.ReadString('\n')
					}
				}
			}
			_ = l.udsConn.Close()
			l.udsConn = nil
			l.udsReader = nil
		}
	})
}

func randomWaiterSuffix() string {
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 16)
	}
	return hex.EncodeToString(b[:])
}

// AcquireMetalLease acquires the supervisor UDS lease (if present) first and
// the POSIX flock second, with bounded waiting. On any failure or cancellation
// after partial acquisition, already-held locks are released before returning.
func AcquireMetalLease(ctx context.Context, cfg MetalLeaseConfig, owner, opName string) (*MetalLease, error) {
	if cfg.Disabled {
		return &MetalLease{}, nil
	}
	timeout := cfg.WaitTimeout
	if timeout <= 0 {
		timeout = defaultMetalLeaseTimeout
	}
	waitCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	grantS := cfg.GrantSeconds
	if grantS <= 0 {
		grantS = defaultSupervisorGrantS
	}
	if owner == "" {
		owner = "evrd"
	}
	if opName == "" {
		opName = "inference"
	}

	lease := &MetalLease{pid: os.Getpid()}

	// Step 1: Acquire Nova-Claw MetalLeaseSupervisor UDS lease if socket exists.
	if sock := strings.TrimSpace(cfg.SupervisorSock); sock != "" {
		if info, err := os.Stat(sock); err == nil && info.Mode()&os.ModeSocket != 0 {
			if err := acquireSupervisorUDS(waitCtx, sock, owner, opName, grantS, lease); err != nil {
				lease.Release()
				return nil, err
			}
		}
	}

	// Step 2: Acquire POSIX exclusive flock on metal_compute.lock.
	if lockPath := strings.TrimSpace(cfg.LockPath); lockPath != "" {
		if err := acquireMetalFlock(waitCtx, lockPath, lease); err != nil {
			lease.Release()
			return nil, err
		}
	}

	return lease, nil
}

func acquireSupervisorUDS(ctx context.Context, sockPath, owner, opName string, grantS float64, lease *MetalLease) error {
	dialer := net.Dialer{Timeout: 2 * time.Second}
	conn, err := dialer.DialContext(ctx, "unix", sockPath)
	if err != nil {
		return fmt.Errorf("metal lease supervisor dial (%s): %w", sockPath, err)
	}
	reader := bufio.NewReader(conn)
	waiterID := fmt.Sprintf("%d:%s", lease.pid, randomWaiterSuffix())

	for {
		if err := ctx.Err(); err != nil {
			_ = conn.Close()
			return fmt.Errorf("metal lease supervisor wait aborted: %w", err)
		}
		deadline, ok := ctx.Deadline()
		if ok {
			_ = conn.SetDeadline(deadline)
		}
		req := map[string]any{
			"op":         "acquire",
			"pid":        lease.pid,
			"owner":      owner,
			"deadline_s": grantS,
			"op_name":    opName,
			"waiter_id":  waiterID,
			"enqueue":    true,
		}
		raw, err := json.Marshal(req)
		if err != nil {
			_ = conn.Close()
			return err
		}
		if _, err := conn.Write(append(raw, '\n')); err != nil {
			_ = conn.Close()
			return fmt.Errorf("metal lease supervisor write: %w", err)
		}
		line, err := reader.ReadString('\n')
		if err != nil {
			_ = conn.Close()
			return fmt.Errorf("metal lease supervisor read: %w", err)
		}
		var resp struct {
			OK      bool   `json:"ok"`
			Error   string `json:"error"`
			Token   string `json:"token"`
			LeaseID string `json:"lease_id"`
		}
		if err := json.Unmarshal([]byte(strings.TrimSpace(line)), &resp); err != nil {
			_ = conn.Close()
			return fmt.Errorf("metal lease supervisor invalid response: %w", err)
		}
		if resp.OK {
			_ = conn.SetDeadline(time.Time{})
			lease.udsConn = conn
			lease.udsReader = reader
			lease.udsToken = resp.Token
			lease.udsID = resp.LeaseID
			return nil
		}
		if resp.Error == "BUSY" {
			timer := time.NewTimer(metalLeasePollInterval)
			select {
			case <-ctx.Done():
				timer.Stop()
				_ = conn.Close()
				return fmt.Errorf("metal lease supervisor busy timeout: %w", ctx.Err())
			case <-timer.C:
			}
			continue
		}
		_ = conn.Close()
		return fmt.Errorf("metal lease supervisor denied: %s", resp.Error)
	}
}

func acquireMetalFlock(ctx context.Context, lockPath string, lease *MetalLease) error {
	clean := filepath.Clean(lockPath)
	if err := os.MkdirAll(filepath.Dir(clean), 0o700); err != nil {
		return fmt.Errorf("metal lock dir: %w", err)
	}
	f, err := os.OpenFile(clean, os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		return fmt.Errorf("metal lock open (%s): %w", clean, err)
	}
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			lease.lockFile = f
			return nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EAGAIN) {
			_ = f.Close()
			return fmt.Errorf("metal flock (%s): %w", clean, err)
		}
		timer := time.NewTimer(metalLeasePollInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			_ = f.Close()
			return fmt.Errorf("metal flock wait timeout (%s): %w", clean, ctx.Err())
		case <-timer.C:
		}
	}
}
