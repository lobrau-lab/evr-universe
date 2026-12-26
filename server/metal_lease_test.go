package main

import (
	"bufio"
	"context"
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestMetalLeaseFlockMutualExclusionAndRelease(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "metal_compute.lock")
	cfg := MetalLeaseConfig{
		LockPath:     lockPath,
		WaitTimeout:  80 * time.Millisecond,
		GrantSeconds: 10,
	}

	first, err := AcquireMetalLease(context.Background(), cfg, "evrd", "first")
	if err != nil {
		t.Fatalf("first acquire failed: %v", err)
	}

	// Second acquisition must time out cleanly while first is held.
	_, err = AcquireMetalLease(context.Background(), cfg, "evrd", "second")
	if err == nil {
		first.Release()
		t.Fatal("expected second acquire to fail with timeout while lock is held")
	}

	// Double release must be idempotent and safe.
	first.Release()
	first.Release()

	// Subsequent acquisition succeeds after release.
	third, err := AcquireMetalLease(context.Background(), cfg, "evrd", "third")
	if err != nil {
		t.Fatalf("third acquire after release failed: %v", err)
	}
	third.Release()
}

func TestMetalLeaseSupervisorAndFlockOrder(t *testing.T) {
	// Use /tmp so the Unix socket path stays below macOS's 104-byte sun_path limit.
	dir, err := os.MkdirTemp("/tmp", "evr-ml-")
	if err != nil {
		t.Fatalf("mkdirtemp failed: %v", err)
	}
	defer os.RemoveAll(dir)
	sockPath := filepath.Join(dir, "s.sock")
	lockPath := filepath.Join(dir, "metal_compute.lock")

	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Skipf("unix socket listen blocked in sandbox: %v", err)
	}
	defer ln.Close()

	var (
		mu     sync.Mutex
		events []string
	)
	record := func(e string) {
		mu.Lock()
		events = append(events, e)
		mu.Unlock()
	}

	go func() {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		r := bufio.NewReader(conn)
		for {
			line, err := r.ReadString('\n')
			if err != nil {
				return
			}
			var req map[string]any
			if json.Unmarshal([]byte(line), &req) != nil {
				return
			}
			op, _ := req["op"].(string)
			record(op)
			var resp map[string]any
			if op == "acquire" {
				resp = map[string]any{"ok": true, "token": "tok-1", "lease_id": "lid-1"}
			} else {
				resp = map[string]any{"ok": true}
			}
			b, _ := json.Marshal(resp)
			_, _ = conn.Write(append(b, '\n'))
		}
	}()

	cfg := MetalLeaseConfig{
		SupervisorSock: sockPath,
		LockPath:       lockPath,
		WaitTimeout:    2 * time.Second,
		GrantSeconds:   10,
	}
	lease, err := AcquireMetalLease(context.Background(), cfg, "evrd", "unit")
	if err != nil {
		t.Fatalf("acquire with supervisor+flock failed: %v", err)
	}
	lease.Release()
	time.Sleep(30 * time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	if len(events) != 2 || events[0] != "acquire" || events[1] != "release" {
		t.Fatalf("unexpected supervisor events: %v, want [acquire release]", events)
	}
}

func TestMetalLeaseCancelWhileWaiting(t *testing.T) {
	lockPath := filepath.Join(t.TempDir(), "metal_compute.lock")
	cfg := MetalLeaseConfig{LockPath: lockPath, WaitTimeout: 5 * time.Second}

	held, err := AcquireMetalLease(context.Background(), cfg, "evrd", "holder")
	if err != nil {
		t.Fatal(err)
	}
	defer held.Release()

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(40 * time.Millisecond)
		cancel()
	}()
	start := time.Now()
	_, err = AcquireMetalLease(ctx, cfg, "evrd", "waiter")
	if err == nil {
		t.Fatal("expected cancelled acquire to return error")
	}
	if time.Since(start) > 2*time.Second {
		t.Fatalf("cancel took too long: %v", time.Since(start))
	}
}

func TestMetalLeaseDisabledIsNoOp(t *testing.T) {
	cfg := MetalLeaseConfig{Disabled: true}
	lease, err := AcquireMetalLease(context.Background(), cfg, "evrd", "noop")
	if err != nil {
		t.Fatal(err)
	}
	lease.Release()
	lease.Release()
}

var _ = os.ErrNotExist
