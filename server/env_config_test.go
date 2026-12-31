package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestEnvDebugMode(t *testing.T) {
	t.Setenv("EVR_DEBUG", "1")
	enabled, level, set := debugModeFromEnv()
	if !set || !enabled || level != "debug" {
		t.Fatalf("EVR_DEBUG=1: got (%v, %q, %v), want (true, debug, true)", enabled, level, set)
	}
	if err := validateRuntimeEnvVars(); err != nil {
		t.Fatalf("EVR_DEBUG=1 should be valid: %v", err)
	}

	t.Setenv("EVR_DEBUG", "trace")
	enabled, level, set = debugModeFromEnv()
	if !set || !enabled || level != "trace" {
		t.Fatalf("EVR_DEBUG=trace: got (%v, %q, %v), want (true, trace, true)", enabled, level, set)
	}

	t.Setenv("EVR_DEBUG", "0")
	enabled, _, set = debugModeFromEnv()
	if !set || enabled {
		t.Fatalf("EVR_DEBUG=0: got enabled=%v set=%v, want false/true", enabled, set)
	}

	t.Setenv("EVR_DEBUG", "bogus")
	if err := validateRuntimeEnvVars(); err == nil {
		t.Fatal("expected invalid EVR_DEBUG to fail validation")
	}
}

func TestEnvHostNormalization(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"", "127.0.0.1:8080"},
		{"127.0.0.1", "127.0.0.1:8080"},
		{"127.0.0.1:9001", "127.0.0.1:9001"},
		{"localhost", "127.0.0.1:8080"},
		{"localhost:9002", "127.0.0.1:9002"},
		{":9090", "127.0.0.1:9090"},
		{"::1", "[::1]:8080"},
		{"[::1]:9091", "[::1]:9091"},
	}
	for _, tc := range cases {
		if got := normalizeListenAddr(tc.in); got != tc.want {
			t.Errorf("normalizeListenAddr(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	t.Setenv("EVR_ADDR", "127.0.0.1:8081")
	t.Setenv("EVR_HOST", "localhost:8099")
	addr, set := resolveListenAddrFromEnv()
	if !set || addr != "127.0.0.1:8099" {
		t.Fatalf("EVR_HOST should take precedence over EVR_ADDR: got (%q, %v)", addr, set)
	}
	if err := validateListenAddr(addr); err != nil {
		t.Fatalf("normalized loopback addr should pass validateListenAddr: %v", err)
	}
}

func TestEnvContextLength(t *testing.T) {
	t.Setenv("EVR_CONTEXT_LENGTH", "")
	t.Setenv("EVR_NUM_CTX", "65536")
	val, set, err := parseContextLengthEnv()
	if err != nil || !set || val != 65536 {
		t.Fatalf("EVR_NUM_CTX=65536: got (%d, %v, %v)", val, set, err)
	}

	t.Setenv("EVR_CONTEXT_LENGTH", "32768")
	val, set, err = parseContextLengthEnv()
	if err != nil || !set || val != 32768 {
		t.Fatalf("EVR_CONTEXT_LENGTH=32768: got (%d, %v, %v)", val, set, err)
	}

	r := &Router{control: NewControlPlaneFromEnv()}
	if got := r.effectiveOllamaContextLength("mlx-community/gpt-oss-20b-MXFP4-Q8"); got != 32768 {
		t.Fatalf("effectiveOllamaContextLength with EVR_CONTEXT_LENGTH=32768: got %d", got)
	}

	t.Setenv("EVR_CONTEXT_LENGTH", "-5")
	if err := validateRuntimeEnvVars(); err == nil {
		t.Fatal("expected negative EVR_CONTEXT_LENGTH to fail validation")
	}
}

func TestEnvKeepAliveAndImmediateReap(t *testing.T) {
	unload, secs, canon, err := parseKeepAlive("15m")
	if err != nil || !unload || secs != 900 || canon != "15m0s" {
		t.Fatalf("parseKeepAlive(15m) = (%v, %d, %q, %v)", unload, secs, canon, err)
	}

	unload, secs, canon, err = parseKeepAlive("-1")
	if err != nil || unload || secs != 0 || canon != "-1" {
		t.Fatalf("parseKeepAlive(-1) = (%v, %d, %q, %v)", unload, secs, canon, err)
	}

	unload, secs, canon, err = parseKeepAlive("forever")
	if err != nil || unload || secs != 0 || canon != "-1" {
		t.Fatalf("parseKeepAlive(forever) = (%v, %d, %q, %v)", unload, secs, canon, err)
	}

	unload, secs, canon, err = parseKeepAlive("0")
	if err != nil || !unload || secs != 0 || canon != "0s" {
		t.Fatalf("parseKeepAlive(0) = (%v, %d, %q, %v)", unload, secs, canon, err)
	}

	// Verify EVR_KEEP_ALIVE=0 immediately reaps idle non-pinned workers.
	reg := NewProviderRegistry("m1", EchoEngine{})
	stopped := false
	if err := reg.AdmitResident("m1", 1024, func() bool { stopped = true; return true }); err != nil {
		t.Fatalf("AdmitResident: %v", err)
	}
	reaped := reg.ReapIdleResidents(0, nil)
	if !stopped || len(reaped) != 1 || reaped[0] != "m1" {
		t.Fatalf("expected immediate reap for keep_alive=0: stopped=%v reaped=%v", stopped, reaped)
	}

	if _, _, _, err := parseKeepAlive("not-a-duration"); err == nil {
		t.Fatal("expected bogus keep_alive to fail")
	}
}

func TestEnvMaxLoadedModelsLRUAndFailClosed(t *testing.T) {
	reg := NewProviderRegistry("m1", EchoEngine{})
	reg.SetResidencyBudgetMB(32768)
	reg.SetMaxLoadedModels(2)

	evicted := map[string]bool{}
	if err := reg.AdmitResident("m1", 1024, func() bool { evicted["m1"] = true; return true }); err != nil {
		t.Fatalf("admit m1: %v", err)
	}
	time.Sleep(2 * time.Millisecond)
	if err := reg.AdmitResident("m2", 1024, func() bool { evicted["m2"] = true; return true }); err != nil {
		t.Fatalf("admit m2: %v", err)
	}
	// Admitting m3 should evict LRU idle m1.
	if err := reg.AdmitResident("m3", 1024, func() bool { return false }); err != nil {
		t.Fatalf("admit m3 should evict m1: %v", err)
	}
	if !evicted["m1"] || evicted["m2"] {
		t.Fatalf("expected only m1 evicted, got %v", evicted)
	}
	snap := reg.ResidencyStats()
	if snap.MaxLoadedModels != 2 || len(snap.ActiveWorkers) != 2 {
		t.Fatalf("unexpected residency snapshot: %+v", snap)
	}

	// Now make both resident workers busy (stop returns false) -> 3rd must fail closed.
	reg2 := NewProviderRegistry("b1", EchoEngine{})
	reg2.SetResidencyBudgetMB(32768)
	reg2.SetMaxLoadedModels(1)
	if err := reg2.AdmitResident("b1", 1024, func() bool { return false }); err != nil {
		t.Fatalf("admit b1: %v", err)
	}
	err := reg2.AdmitResident("b2", 1024, func() bool { return true })
	if err == nil || !IsUMAPressureError(err) {
		t.Fatalf("expected UMAPressureError when all max_loaded_models slots are busy, got %v", err)
	}
}

func TestConcurrencyLimiterMaxQueue(t *testing.T) {
	var lim concurrencyLimiter

	// limit=1, maxQueue=0: second acquire fails immediately with ErrQueueFull.
	rel1, err := lim.AcquireWithQueue(context.Background(), 1, 0)
	if err != nil {
		t.Fatalf("first acquire failed: %v", err)
	}
	if _, err := lim.AcquireWithQueue(context.Background(), 1, 0); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("expected ErrQueueFull when maxQueue=0, got %v", err)
	}
	rel1()

	// limit=1, maxQueue=1: 1 active + 1 queued allowed, 3rd rejected immediately.
	relA, err := lim.AcquireWithQueue(context.Background(), 1, 1)
	if err != nil {
		t.Fatalf("active acquire failed: %v", err)
	}
	waiterDone := make(chan error, 1)
	go func() {
		relB, wErr := lim.AcquireWithQueue(context.Background(), 1, 1)
		if relB != nil {
			relB()
		}
		waiterDone <- wErr
	}()
	// Wait until waiter is queued.
	deadline := time.Now().Add(1 * time.Second)
	for time.Now().Before(deadline) {
		_, q := lim.Stats()
		if q == 1 {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if _, err := lim.AcquireWithQueue(context.Background(), 1, 1); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("expected ErrQueueFull for 2nd waiter when maxQueue=1, got %v", err)
	}
	relA()
	if err := <-waiterDone; err != nil {
		t.Fatalf("queued waiter should succeed after release: %v", err)
	}
}

func TestEnvOverridesPersistedControlConfig(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "control_config.json")
	persisted := ServerControlConfig{
		ListenAddr:            "127.0.0.1:8080",
		DefaultContextWindow:  8192,
		MaxConcurrentRequests: 2,
		MaxLoadedModels:       1,
		MaxTransferStreams:    1,
		MaxQueue:              16,
		KeepAlive:             "10m",
		IdleTimeoutSeconds:    600,
		UnloadOnIdle:          true,
		DebugMode:             false,
		LogLevel:              "info",
	}
	raw, _ := json.Marshal(persisted)
	if err := os.WriteFile(cfgPath, raw, 0o600); err != nil {
		t.Fatalf("write temp config: %v", err)
	}

	t.Setenv("EVR_CONTROL_CONFIG", cfgPath)
	t.Setenv("EVR_DEBUG", "1")
	t.Setenv("EVR_HOST", "localhost:8181")
	t.Setenv("EVR_CONTEXT_LENGTH", "65536")
	t.Setenv("EVR_KEEP_ALIVE", "30m")
	t.Setenv("EVR_MAX_LOADED_MODELS", "3")
	t.Setenv("EVR_MAX_TRANSFER_STREAMS", "4")
	t.Setenv("EVR_MAX_QUEUE", "64")

	cp := NewControlPlaneFromEnv()
	if !cp.DebugMode() {
		t.Fatal("expected DebugMode=true from EVR_DEBUG=1")
	}
	if cp.config.ListenAddr != "127.0.0.1:8181" {
		t.Fatalf("ListenAddr=%q, want 127.0.0.1:8181", cp.config.ListenAddr)
	}
	if cp.DefaultContextWindow() != 65536 {
		t.Fatalf("DefaultContextWindow=%d, want 65536", cp.DefaultContextWindow())
	}
	unload, timeout, _ := cp.IdlePolicy()
	if !unload || timeout != 30*time.Minute || cp.KeepAliveString() != "30m0s" {
		t.Fatalf("IdlePolicy=(%v, %v, %q), want (true, 30m, 30m0s)", unload, timeout, cp.KeepAliveString())
	}
	if cp.MaxLoadedModels() != 3 {
		t.Fatalf("MaxLoadedModels=%d, want 3", cp.MaxLoadedModels())
	}
	if cp.MaxTransferStreams() != 4 {
		t.Fatalf("MaxTransferStreams=%d, want 4", cp.MaxTransferStreams())
	}
	if cp.MaxQueue() != 64 {
		t.Fatalf("MaxQueue=%d, want 64", cp.MaxQueue())
	}
}
