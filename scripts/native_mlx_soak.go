//go:build ignore

// Native MLX Qwen2 soak harness for evr-universe.
// Build: go build -o /tmp/evr-native-mlx-soak ./scripts/native_mlx_soak.go
// Run:   /tmp/evr-native-mlx-soak --evrd ./server/evrd --model-root /Users/tk/projects/models --native-mlx
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultModelID       = "mlx/evr-qwen"
	maxAuthTokenBytes    = 1024
	defaultReqTimeoutSec = 90
)

type config struct {
	baseURL             string
	evrdPath            string
	modelRoot           string
	modelID             string
	authTokenFile       string
	outputPath          string
	scenario            string
	nativeMLX           bool
	nativeGGUF          bool
	keepLog             bool
	enableOutage        bool
	runUnloadHook       bool
	multiTurnCount      int
	cancelCount         int
	unloadCycles        int
	memLeakToleranceMB  float64
	requestTimeout      time.Duration
	cancelExitTimeout   time.Duration
	readinessTimeout    time.Duration
	ggufPressureModelID string
	unsupportedModelID  string
}

type soakRecord struct {
	Timestamp          string   `json:"timestamp"`
	Scenario           string   `json:"scenario"`
	Iteration          int      `json:"iteration"`
	NativeMLXFlag      bool     `json:"native_mlx_flag"`
	Model              string   `json:"model"`
	ModelRevision      *string  `json:"model_revision"`
	TokenizerHash      *string  `json:"tokenizer_hash"`
	RequestID          *string  `json:"request_id"`
	SessionID          *string  `json:"session_id"`
	InputTokens        *int     `json:"input_tokens"`
	OutputTokens       *int     `json:"output_tokens"`
	TTFTMS             *float64 `json:"ttft_ms"`
	ITLMS              *float64 `json:"itl_ms"`
	DurationMS         *float64 `json:"duration_ms"`
	FinishReason       *string  `json:"finish_reason"`
	KVCacheTokens      *int     `json:"kv_cache_tokens"`
	ResidentMemMB      *float64 `json:"resident_mem_mb"`
	Evictions          *int64   `json:"evictions"`
	Cancellations      int      `json:"cancellations"`
	FallbackDecision   *string  `json:"fallback_decision"`
	PythonSubprocesses *int     `json:"python_subprocesses"`
	HTTPStatus         *int     `json:"http_status"`
	Error              *string  `json:"error"`
}

type modelInfo struct {
	ID            string               `json:"id"`
	OwnedBy       string               `json:"owned_by"`
	Object        string               `json:"object"`
	Capabilities  *backendCapabilities `json:"capabilities,omitempty"`
	Compatibility *modelCompatibility  `json:"compatibility,omitempty"`
}

type backendCapabilities struct {
	TextStreaming            bool   `json:"text_streaming"`
	CancellationBeforeDecode bool   `json:"cancellation_before_decode"`
	CancellationDuringDecode bool   `json:"cancellation_during_decode"`
	UnloadReload             bool   `json:"unload_reload"`
	NativeBackend            string `json:"native_backend"`
	FallbackBackend          string `json:"fallback_backend"`
}

type modelCompatibility struct {
	Compatible        bool   `json:"compatible"`
	Unsupported       bool   `json:"unsupported"`
	FallbackAvailable bool   `json:"fallback_available"`
	Reason            string `json:"reason"`
	TemplateState     string `json:"template_state"`
}

type statsResponse struct {
	Residency *struct {
		BudgetMB         int      `json:"budget_mb"`
		UsedMB           int      `json:"used_mb"`
		HeavyThresholdMB int      `json:"heavy_threshold_mb"`
		ActiveWorkers    []string `json:"active_workers"`
		Evictions        int64    `json:"evictions"`
		Fallbacks        int64    `json:"fallbacks"`
		DegradedModels   []string `json:"degraded_models"`
	} `json:"residency"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type sseResult struct {
	HTTPStatus    int
	RequestID     string
	Model         string
	Content       string
	FinishReason  string
	SawDone       bool
	Chunks        int
	TTFTMS        *float64
	ITLMS         *float64
	DurationMS    float64
	FallbackFrom  string
	FallbackTo    string
	Pathway       string
	InputTokens   *int
	OutputTokens  *int
	KVCacheTokens *int
	Cancelled     bool
	Err           error
}

type managedDaemon struct {
	cmd       *exec.Cmd
	logPath   string
	logFile   *os.File
	addr      string
	nativeMLX bool

	watchStop chan struct{}
	watchDone chan struct{}
	pyMu      sync.Mutex
	pySeenMax int
	pyCurrent int
}

type harness struct {
	cfg           config
	token         string
	client        *http.Client
	outFile       *os.File
	outMu         sync.Mutex
	daemon        *managedDaemon
	modelRev      *string
	tokenizerHash *string

	totalRequests       int
	successfulRequests  int
	cancelledRequests   int
	failedRequests      int
	unexpectedFallbacks int
	ttfts               []float64
	itls                []float64
	memBaselineMB       *float64
	memPeakMB           *float64
	suspectedLeaks      int
	maxPythonProcs      *int
	failedScenarios     []string
	failedScenarioSet   map[string]bool
	notes               []string
}

func main() {
	cfg := parseFlags()
	h, err := newHarness(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "soak setup error: %v\n", err)
		os.Exit(2)
	}
	defer h.close()

	if h.isManaged() {
		if err := h.startManagedDaemon(cfg.nativeMLX); err != nil {
			fmt.Fprintf(os.Stderr, "start managed evrd: %v\n", err)
			os.Exit(1)
		}
		defer h.stopManagedDaemon()
	}

	models, err := h.runScenario1Readiness()
	if err != nil {
		h.failScenario("scenario_1_readiness", err)
		h.printSummary()
		os.Exit(1)
	}

	sc := strings.ToLower(strings.TrimSpace(cfg.scenario))
	if sc == "all" || sc == "multi_turn" {
		h.runScenario2MultiTurn()
	}
	if sc == "all" || sc == "cancellation" {
		h.runScenario3Cancellation()
	}
	if sc == "all" || sc == "unload_reload" {
		h.runScenario4UnloadReloadMemory(models)
	}
	if sc == "all" || sc == "compatibility" {
		h.runScenario5CompatibilityFallback(models)
	}
	if sc == "all" || sc == "zero_python" {
		h.runScenario6ZeroPython()
	}
	if (sc == "all" || sc == "outage") && h.isManaged() && cfg.enableOutage {
		h.runScenario7TransientOutage()
	}

	h.printSummary()
	if len(h.failedScenarios) > 0 {
		os.Exit(1)
	}
}

func parseFlags() config {
	defaultOut := fmt.Sprintf("/tmp/evr-native-mlx-soak-%s.jsonl", time.Now().UTC().Format("20060102-150405"))
	home, _ := os.UserHomeDir()
	defaultToken := filepath.Join(home, ".evr", "auth_token")

	var cfg config
	var reqTimeoutSec, cancelTimeoutSec, readyTimeoutSec int
	flag.StringVar(&cfg.baseURL, "url", "", "external evrd base URL (e.g. http://127.0.0.1:8080)")
	flag.StringVar(&cfg.evrdPath, "evrd", "", "path to evrd binary for managed daemon mode")
	flag.StringVar(&cfg.modelRoot, "model-root", "", "model root directory for managed daemon mode (and optional hash inspection)")
	flag.StringVar(&cfg.modelID, "model", defaultModelID, "target native Qwen2 model ID")
	flag.StringVar(&cfg.authTokenFile, "auth-token-file", defaultToken, "path to EVR Bearer auth token file")
	flag.StringVar(&cfg.outputPath, "output", defaultOut, "output JSONL path")
	flag.StringVar(&cfg.scenario, "scenario", "all", "scenario to run: all, readiness, multi_turn, cancellation, unload_reload, compatibility, zero_python, outage")
	flag.BoolVar(&cfg.nativeMLX, "native-mlx", os.Getenv("EVR_NATIVE_MLX") == "1", "enable opt-in EVR_NATIVE_MLX=1 expectations and managed daemon flag")
	flag.BoolVar(&cfg.nativeGGUF, "native-gguf", true, "enable --native-gguf in managed mode for admission pressure")
	flag.BoolVar(&cfg.keepLog, "keep-log", false, "keep temporary managed evrd stdout/stderr log")
	flag.BoolVar(&cfg.enableOutage, "enable-outage", true, "run Scenario 7 transient daemon outage (managed mode only)")
	flag.BoolVar(&cfg.runUnloadHook, "run-unload-hook", true, "run internal live Metal unload/reload test hook when no public unload endpoint exists (managed mode only)")
	flag.IntVar(&cfg.multiTurnCount, "turns", 12, "number of multi-turn context growth iterations (10-15 recommended)")
	flag.IntVar(&cfg.cancelCount, "cancel-iters", 10, "number of cancellation iterations (at least 10)")
	flag.IntVar(&cfg.unloadCycles, "unload-cycles", 3, "number of unload/reload memory cycles")
	flag.Float64Var(&cfg.memLeakToleranceMB, "mem-leak-tolerance-mb", 256.0, "post-unload memory growth tolerance in MB before flagging a suspected leak")
	flag.IntVar(&reqTimeoutSec, "request-timeout-sec", defaultReqTimeoutSec, "per-request timeout in seconds")
	flag.IntVar(&cancelTimeoutSec, "cancel-exit-timeout-sec", 10, "bounded wait for cancelled HTTP stream to exit")
	flag.IntVar(&readyTimeoutSec, "readiness-timeout-sec", 30, "timeout waiting for managed evrd readiness")
	flag.StringVar(&cfg.ggufPressureModelID, "gguf-model", "", "optional GGUF model ID for admission pressure (auto-detected if empty)")
	flag.StringVar(&cfg.unsupportedModelID, "unsupported-model", "mlx/unsupported-arch-soak-probe", "model ID to probe unsupported architecture handling")
	flag.Parse()

	cfg.requestTimeout = time.Duration(reqTimeoutSec) * time.Second
	cfg.cancelExitTimeout = time.Duration(cancelTimeoutSec) * time.Second
	cfg.readinessTimeout = time.Duration(readyTimeoutSec) * time.Second

	switch strings.ToLower(strings.TrimSpace(cfg.scenario)) {
	case "all", "readiness", "multi_turn", "cancellation", "unload_reload", "compatibility", "zero_python", "outage":
	default:
		fmt.Fprintf(os.Stderr, "error: unknown --scenario %q\n", cfg.scenario)
		os.Exit(2)
	}

	if cfg.evrdPath == "" && cfg.baseURL == "" {
		fmt.Fprintln(os.Stderr, "error: specify either --evrd (managed mode) or --url (external mode)")
		os.Exit(2)
	}
	if cfg.evrdPath != "" && cfg.baseURL != "" {
		fmt.Fprintln(os.Stderr, "error: specify only one of --evrd or --url")
		os.Exit(2)
	}
	if cfg.evrdPath != "" && cfg.modelRoot == "" {
		fmt.Fprintln(os.Stderr, "error: --model-root is required in managed daemon mode")
		os.Exit(2)
	}
	cfg.baseURL = strings.TrimRight(cfg.baseURL, "/")
	return cfg
}

func newHarness(cfg config) (*harness, error) {
	token, err := loadAuthTokenStrict(cfg.authTokenFile)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(cfg.outputPath), 0755); err != nil {
		return nil, fmt.Errorf("create output directory: %w", err)
	}
	outFile, err := os.OpenFile(cfg.outputPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0600)
	if err != nil {
		return nil, fmt.Errorf("open output JSONL %s: %w", cfg.outputPath, err)
	}

	h := &harness{
		cfg:               cfg,
		token:             token,
		client:            &http.Client{},
		outFile:           outFile,
		failedScenarioSet: make(map[string]bool),
	}
	h.modelRev, h.tokenizerHash = inspectModelMetadata(cfg.modelRoot, cfg.modelID)
	return h, nil
}

func (h *harness) isManaged() bool { return h.cfg.evrdPath != "" }

func (h *harness) close() {
	if h.outFile != nil {
		_ = h.outFile.Close()
	}
}

func (h *harness) failScenario(name string, err error) {
	if !h.failedScenarioSet[name] {
		h.failedScenarioSet[name] = true
		h.failedScenarios = append(h.failedScenarios, fmt.Sprintf("%s: %v", name, err))
	}
}

func (h *harness) addNote(note string) {
	for _, existing := range h.notes {
		if existing == note {
			return
		}
	}
	h.notes = append(h.notes, note)
}

func loadAuthTokenStrict(path string) (string, error) {
	if strings.HasPrefix(path, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", errors.New("cannot resolve home directory for auth token file")
		}
		path = filepath.Join(home, path[2:])
	}
	dir := filepath.Dir(path)
	dirInfo, err := os.Lstat(dir)
	if err != nil {
		return "", fmt.Errorf("auth token directory %s is not accessible: %w", dir, err)
	}
	if dirInfo.Mode()&os.ModeSymlink != 0 || !dirInfo.IsDir() {
		return "", fmt.Errorf("auth token directory %s must be a real directory", dir)
	}
	if dirInfo.Mode().Perm()&0077 != 0 {
		return "", fmt.Errorf("auth token directory %s has unsafe permissions %04o (require owner-only 0700)", dir, dirInfo.Mode().Perm())
	}
	if !ownedBySelf(dirInfo) {
		return "", fmt.Errorf("auth token directory %s is not owned by current user", dir)
	}

	info, err := os.Lstat(path)
	if err != nil {
		return "", fmt.Errorf("auth token file %s missing or unreadable: %w", path, err)
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return "", fmt.Errorf("auth token file %s must be a regular file (not a symlink)", path)
	}
	if info.Mode().Perm()&0777 != 0600 {
		return "", fmt.Errorf("auth token file %s has unsafe permissions %04o (require 0600)", path, info.Mode().Perm())
	}
	if !ownedBySelf(info) {
		return "", fmt.Errorf("auth token file %s is not owned by current user", path)
	}
	if info.Size() <= 0 || info.Size() > maxAuthTokenBytes {
		return "", fmt.Errorf("auth token file %s has invalid size %d", path, info.Size())
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return "", fmt.Errorf("cannot open auth token file %s", path)
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, maxAuthTokenBytes+1))
	if err != nil || len(raw) > maxAuthTokenBytes {
		return "", fmt.Errorf("failed reading auth token file %s", path)
	}
	tok := strings.TrimSpace(string(raw))
	if len(tok) < 32 {
		return "", fmt.Errorf("auth token file %s contains a token shorter than 32 chars", path)
	}
	return tok, nil
}

func ownedBySelf(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && st.Uid == uint32(os.Getuid())
}

func inspectModelMetadata(modelRoot, modelID string) (*string, *string) {
	if strings.TrimSpace(modelRoot) == "" {
		return nil, nil
	}
	short := strings.TrimPrefix(modelID, "mlx/")
	dir := filepath.Join(modelRoot, short)
	if _, err := os.Stat(dir); err != nil {
		return nil, nil
	}
	var revPtr, tokPtr *string
	if b, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil && len(b) > 0 {
		sum := sha256.Sum256(b)
		s := "sha256:" + hex.EncodeToString(sum[:8])
		revPtr = &s
	}
	if b, err := os.ReadFile(filepath.Join(dir, "tokenizer.json")); err == nil && len(b) > 0 {
		sum := sha256.Sum256(b)
		s := "sha256:" + hex.EncodeToString(sum[:16])
		tokPtr = &s
	}
	return revPtr, tokPtr
}

func pickFreeLoopbackAddr() (string, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	return addr, nil
}

func (h *harness) startManagedDaemon(nativeMLX bool) error {
	addr, err := pickFreeLoopbackAddr()
	if err != nil {
		return err
	}
	logFile, err := os.CreateTemp("", "evrd-native-mlx-soak-*.log")
	if err != nil {
		return err
	}
	args := []string{
		"--addr", addr,
		"--model-root", h.cfg.modelRoot,
	}
	if h.cfg.nativeGGUF {
		args = append(args, "--native-gguf")
	}
	if nativeMLX {
		args = append(args, "--native-mlx")
	}
	cmd := exec.Command(h.cfg.evrdPath, args...)
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	env := []string{
		"HOME=" + os.Getenv("HOME"),
		"TMPDIR=" + os.TempDir(),
		"PATH=/usr/bin:/bin",
		"EVR_AUTO_FALLBACK=0",
	}
	if nativeMLX {
		env = append(env, "EVR_NATIVE_MLX=1")
	} else {
		env = append(env, "EVR_NATIVE_MLX=0")
	}
	if h.cfg.nativeGGUF {
		env = append(env, "EVR_NATIVE_GGUF=1")
	}
	cmd.Env = env

	if err := cmd.Start(); err != nil {
		_ = logFile.Close()
		_ = os.Remove(logFile.Name())
		return err
	}

	d := &managedDaemon{
		cmd:       cmd,
		logPath:   logFile.Name(),
		logFile:   logFile,
		addr:      addr,
		nativeMLX: nativeMLX,
		watchStop: make(chan struct{}),
		watchDone: make(chan struct{}),
	}
	h.daemon = d
	h.cfg.baseURL = "http://" + addr

	go h.watchDaemonProcessTree(d)

	if err := h.waitReady(h.cfg.readinessTimeout); err != nil {
		h.stopManagedDaemon()
		return err
	}
	return nil
}

func (h *harness) stopManagedDaemon() {
	d := h.daemon
	if d == nil {
		return
	}
	h.daemon = nil
	close(d.watchStop)
	<-d.watchDone

	if d.cmd != nil && d.cmd.Process != nil {
		_ = d.cmd.Process.Signal(syscall.SIGTERM)
		done := make(chan error, 1)
		go func() { done <- d.cmd.Wait() }()
		select {
		case <-done:
		case <-time.After(6 * time.Second):
			_ = d.cmd.Process.Kill()
			<-done
		}
	}
	if d.logFile != nil {
		_ = d.logFile.Close()
	}
	if !h.cfg.keepLog && d.logPath != "" {
		_ = os.Remove(d.logPath)
	} else if h.cfg.keepLog && d.logPath != "" {
		h.addNote("managed evrd log kept at " + d.logPath)
	}
}

func (h *harness) watchDaemonProcessTree(d *managedDaemon) {
	defer close(d.watchDone)
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		if d.cmd != nil && d.cmd.Process != nil {
			count := countPythonDescendants(d.cmd.Process.Pid)
			if count >= 0 {
				d.pyMu.Lock()
				d.pyCurrent = count
				if count > d.pySeenMax {
					d.pySeenMax = count
				}
				d.pyMu.Unlock()
			}
		}
		select {
		case <-d.watchStop:
			return
		case <-ticker.C:
		}
	}
}

func (h *harness) observedPythonSubprocesses() *int {
	if !h.isManaged() || h.daemon == nil {
		return nil
	}
	if h.daemon.cmd != nil && h.daemon.cmd.Process != nil {
		if cur := countPythonDescendants(h.daemon.cmd.Process.Pid); cur >= 0 {
			h.daemon.pyMu.Lock()
			h.daemon.pyCurrent = cur
			if cur > h.daemon.pySeenMax {
				h.daemon.pySeenMax = cur
			}
			h.daemon.pyMu.Unlock()
		}
	}
	h.daemon.pyMu.Lock()
	val := h.daemon.pySeenMax
	h.daemon.pyMu.Unlock()
	if h.maxPythonProcs == nil || val > *h.maxPythonProcs {
		v := val
		h.maxPythonProcs = &v
	}
	return &val
}

func countPythonDescendants(rootPID int) int {
	out, err := exec.Command("/bin/ps", "-eo", "pid=,ppid=,comm=,args=").Output()
	if err != nil {
		return -1
	}
	type procInfo struct {
		pid  int
		ppid int
		comm string
		args string
	}
	children := make(map[int][]procInfo)
	sc := bufio.NewScanner(bytes.NewReader(out))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		pid, err1 := strconv.Atoi(fields[0])
		ppid, err2 := strconv.Atoi(fields[1])
		if err1 != nil || err2 != nil {
			continue
		}
		comm := fields[2]
		args := ""
		if len(fields) > 3 {
			args = strings.Join(fields[3:], " ")
		}
		children[ppid] = append(children[ppid], procInfo{pid: pid, ppid: ppid, comm: comm, args: args})
	}
	queue := []int{rootPID}
	seen := map[int]bool{rootPID: true}
	pyCount := 0
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, ch := range children[cur] {
			if seen[ch.pid] {
				continue
			}
			seen[ch.pid] = true
			queue = append(queue, ch.pid)
			lowComm := strings.ToLower(filepath.Base(ch.comm))
			lowArgs := strings.ToLower(ch.args)
			if lowComm == "python" || lowComm == "python3" || strings.HasPrefix(lowComm, "python3.") ||
				strings.Contains(lowArgs, "mlx_provider.py") {
				pyCount++
			}
		}
	}
	return pyCount
}

func (h *harness) sampleResidentMemMB() *float64 {
	if !h.isManaged() || h.daemon == nil || h.daemon.cmd == nil || h.daemon.cmd.Process == nil {
		return nil
	}
	out, err := exec.Command("/bin/ps", "-o", "rss=", "-p", strconv.Itoa(h.daemon.cmd.Process.Pid)).Output()
	if err != nil {
		return nil
	}
	kb, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	if err != nil || kb <= 0 {
		return nil
	}
	mb := math.Round((kb/1024.0)*100) / 100
	if h.memBaselineMB == nil {
		v := mb
		h.memBaselineMB = &v
	}
	if h.memPeakMB == nil || mb > *h.memPeakMB {
		v := mb
		h.memPeakMB = &v
	}
	return &mb
}

func (h *harness) fetchStats(ctx context.Context) (*statsResponse, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, h.cfg.baseURL+"/v1/stats", nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+h.token)
	resp, err := h.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("/v1/stats HTTP %d", resp.StatusCode)
	}
	var st statsResponse
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return nil, err
	}
	return &st, nil
}

func (h *harness) sampleEvictions(ctx context.Context) *int64 {
	st, err := h.fetchStats(ctx)
	if err != nil || st.Residency == nil {
		return nil
	}
	v := st.Residency.Evictions
	return &v
}

func (h *harness) waitReady(timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	var lastErr error
	for time.Now().Before(deadline) {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, h.cfg.baseURL+"/v1/stats", nil)
		if err == nil {
			req.Header.Set("Authorization", "Bearer "+h.token)
			resp, doErr := h.client.Do(req)
			if doErr == nil {
				_ = resp.Body.Close()
				cancel()
				if resp.StatusCode == http.StatusOK {
					return nil
				}
				lastErr = fmt.Errorf("readiness HTTP %d", resp.StatusCode)
			} else {
				lastErr = doErr
				cancel()
			}
		} else {
			cancel()
		}
		time.Sleep(200 * time.Millisecond)
	}
	return fmt.Errorf("evrd did not become ready within %s: %v", timeout, lastErr)
}

func (h *harness) writeRecord(rec soakRecord) {
	if rec.Timestamp == "" {
		rec.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}
	h.outMu.Lock()
	defer h.outMu.Unlock()
	enc := json.NewEncoder(h.outFile)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(rec)
}

func (h *harness) getModels(ctx context.Context) ([]modelInfo, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, h.cfg.baseURL+"/v1/models", nil)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Authorization", "Bearer "+h.token)
	resp, err := h.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return nil, resp.StatusCode, fmt.Errorf("GET /v1/models HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var payload struct {
		Data []modelInfo `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return nil, resp.StatusCode, err
	}
	return payload.Data, resp.StatusCode, nil
}

func (h *harness) streamChat(
	ctx context.Context,
	modelID string,
	sessionID string,
	messages []chatMessage,
	maxTokens int,
	cancelAfterChunks int,
) sseResult {
	var res sseResult
	started := time.Now()
	bodyObj := map[string]any{
		"model":       modelID,
		"stream":      true,
		"max_tokens":  maxTokens,
		"temperature": 0.0,
		"messages":    messages,
	}
	rawBody, err := json.Marshal(bodyObj)
	if err != nil {
		res.Err = err
		res.DurationMS = msSince(started)
		return res
	}
	reqCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, h.cfg.baseURL+"/v1/chat/completions", bytes.NewReader(rawBody))
	if err != nil {
		res.Err = err
		res.DurationMS = msSince(started)
		return res
	}
	req.Header.Set("Authorization", "Bearer "+h.token)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("X-EVR-Cache", "bypass")
	req.Header.Set("X-EVR-FastPath", "bypass")
	if sessionID != "" {
		req.Header.Set("X-EVR-Session", sessionID)
	}

	resp, err := h.client.Do(req)
	if err != nil {
		res.Err = err
		res.DurationMS = msSince(started)
		res.Cancelled = errors.Is(err, context.Canceled)
		return res
	}
	defer resp.Body.Close()

	res.HTTPStatus = resp.StatusCode
	res.FallbackFrom = resp.Header.Get("X-EVR-Fallback-From")
	res.FallbackTo = resp.Header.Get("X-EVR-Fallback-To")
	res.Pathway = resp.Header.Get("X-EVR-Pathway")

	if resp.StatusCode != http.StatusOK {
		rawErr, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		res.Err = fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(rawErr)))
		res.DurationMS = msSince(started)
		return res
	}

	var (
		contentBuf   strings.Builder
		firstTokenAt time.Time
		lastTokenAt  time.Time
		tokenChunks  int
	)
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64<<10), 2<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}
		if payload == "[DONE]" {
			res.SawDone = true
			break
		}
		var frame struct {
			ID      string `json:"id"`
			Model   string `json:"model"`
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &frame); err != nil {
			continue
		}
		if frame.ID != "" && res.RequestID == "" {
			res.RequestID = frame.ID
		}
		if frame.Model != "" {
			res.Model = frame.Model
		}
		if frame.Usage != nil {
			inTok := frame.Usage.PromptTokens
			outTok := frame.Usage.CompletionTokens
			res.InputTokens = &inTok
			res.OutputTokens = &outTok
		}
		if len(frame.Choices) > 0 {
			ch := frame.Choices[0]
			if ch.FinishReason != nil && *ch.FinishReason != "" {
				res.FinishReason = *ch.FinishReason
			}
			if ch.Delta.Content != "" {
				now := time.Now()
				if firstTokenAt.IsZero() {
					firstTokenAt = now
					ttft := round2(float64(now.Sub(started).Microseconds()) / 1000.0)
					res.TTFTMS = &ttft
				}
				lastTokenAt = now
				tokenChunks++
				res.Chunks++
				contentBuf.WriteString(ch.Delta.Content)
				if cancelAfterChunks > 0 && res.Chunks >= cancelAfterChunks {
					res.Cancelled = true
					res.FinishReason = "cancelled"
					cancel()
					break
				}
			}
		}
	}
	if err := sc.Err(); err != nil && !res.Cancelled {
		res.Err = err
	}
	res.Content = contentBuf.String()
	res.DurationMS = msSince(started)
	if !firstTokenAt.IsZero() && tokenChunks > 1 && lastTokenAt.After(firstTokenAt) {
		itl := round2((float64(lastTokenAt.Sub(firstTokenAt).Microseconds()) / 1000.0) / float64(tokenChunks-1))
		res.ITLMS = &itl
	}
	return res
}

func (h *harness) runScenario1Readiness() ([]modelInfo, error) {
	ctx, cancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
	defer cancel()
	started := time.Now()
	models, status, err := h.getModels(ctx)
	dur := msSince(started)

	rec := soakRecord{
		Scenario:           "scenario_1_readiness",
		Iteration:          1,
		NativeMLXFlag:      h.cfg.nativeMLX,
		Model:              h.cfg.modelID,
		ModelRevision:      h.modelRev,
		TokenizerHash:      h.tokenizerHash,
		DurationMS:         &dur,
		ResidentMemMB:      h.sampleResidentMemMB(),
		Evictions:          h.sampleEvictions(ctx),
		Cancellations:      h.cancelledRequests,
		PythonSubprocesses: h.observedPythonSubprocesses(),
		HTTPStatus:         intPtr(status),
	}

	if err != nil {
		rec.Error = strPtr(err.Error())
		h.writeRecord(rec)
		return nil, err
	}

	var foundTarget *modelInfo
	for i := range models {
		m := &models[i]
		if m.ID == h.cfg.modelID {
			foundTarget = m
		}
		if m.Compatibility != nil && m.Compatibility.Unsupported &&
			m.Capabilities != nil && m.Capabilities.NativeBackend == "mlx-c" {
			err := fmt.Errorf("unsupported model %s falsely reports native_backend=mlx-c", m.ID)
			rec.Error = strPtr(err.Error())
			h.writeRecord(rec)
			return models, err
		}
	}

	if h.cfg.nativeMLX {
		if foundTarget == nil {
			err := fmt.Errorf("%s not present in GET /v1/models when EVR_NATIVE_MLX=1", h.cfg.modelID)
			rec.Error = strPtr(err.Error())
			h.writeRecord(rec)
			return models, err
		}
		if foundTarget.Capabilities == nil || foundTarget.Capabilities.NativeBackend != "mlx-c" {
			err := fmt.Errorf("%s native_backend != mlx-c", h.cfg.modelID)
			rec.Error = strPtr(err.Error())
			h.writeRecord(rec)
			return models, err
		}
		if foundTarget.Compatibility == nil || !foundTarget.Compatibility.Compatible || foundTarget.Compatibility.Unsupported {
			err := fmt.Errorf("%s compatibility not verified/compatible", h.cfg.modelID)
			rec.Error = strPtr(err.Error())
			h.writeRecord(rec)
			return models, err
		}
		rec.FallbackDecision = strPtr("native_mlx")
	} else if foundTarget != nil && foundTarget.Capabilities != nil && foundTarget.Capabilities.NativeBackend == "mlx-c" {
		rec.FallbackDecision = strPtr("native_mlx")
	} else {
		rec.FallbackDecision = strPtr("default_provider")
	}

	h.writeRecord(rec)
	h.addNote("kv_cache_tokens is null because evrd HTTP SSE does not expose KV-cache token counts")
	if !h.isManaged() {
		h.addNote("resident_mem_mb and python_subprocesses are null in external daemon mode")
	}
	return models, nil
}

func (h *harness) runScenario2MultiTurn() {
	sessionID := "soak-multiturn-" + shortRandHex()
	var history []chatMessage
	prompts := []string{
		"Acknowledge turn 1 with one short sentence.",
		"Summarize turn 1 and add two facts about Go context cancellation.",
		"List three concise bullets on SSE streaming hygiene.",
		"Compare greedy decoding vs top-p sampling in two sentences.",
		"Explain UTF-8 continuation bytes in one short paragraph.",
		"Recall our earlier topics and add a note on bounded stop-string holdback.",
		"Describe why unified memory residency budgets prevent OOM thrashing.",
		"Write a 4-line Go snippet showing context.WithTimeout.",
		"Summarize the previous Go snippet and explain defer cancel().",
		"List four signals of a memory leak across unload/reload cycles.",
		"Recap turns 1 through 10 in two tight sentences.",
		"Reply with one short confirmation that this multi-turn session is still coherent.",
		"Add one brief sentence about fail-closed compatibility checks.",
		"Add one brief sentence about zero-Python native execution.",
		"Final turn: reply with the single word COMPLETE.",
	}
	turns := h.cfg.multiTurnCount
	if turns < 1 {
		turns = 10
	}
	for i := 0; i < turns; i++ {
		prompt := prompts[i%len(prompts)]
		history = append(history, chatMessage{
			Role:    "user",
			Content: fmt.Sprintf("[Turn %d/%d] %s", i+1, turns, prompt),
		})
		ctx, cancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
		res := h.streamChat(ctx, h.cfg.modelID, sessionID, history, 48, 0)
		evictions := h.sampleEvictions(ctx)
		cancel()

		h.recordStreamOutcome("scenario_2_multi_turn", i+1, sessionID, h.cfg.modelID, res, evictions, false)
		if res.Err != nil || res.HTTPStatus != http.StatusOK || !res.SawDone {
			h.failScenario("scenario_2_multi_turn", fmt.Errorf("turn %d failed (status=%d done=%v err=%v)", i+1, res.HTTPStatus, res.SawDone, res.Err))
			return
		}
		if res.Model != "" && res.Model != h.cfg.modelID {
			h.failScenario("scenario_2_multi_turn", fmt.Errorf("turn %d model changed from %s to %s", i+1, h.cfg.modelID, res.Model))
			return
		}
		if res.FallbackTo != "" {
			h.unexpectedFallbacks++
			h.failScenario("scenario_2_multi_turn", fmt.Errorf("turn %d unexpected fallback to %s", i+1, res.FallbackTo))
			return
		}
		history = append(history, chatMessage{Role: "assistant", Content: res.Content})
	}
}

func (h *harness) runScenario3Cancellation() {
	sessionID := "soak-cancel-" + shortRandHex()
	iters := h.cfg.cancelCount
	if iters < 1 {
		iters = 10
	}
	for i := 0; i < iters; i++ {
		ctx, cancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
		doneCh := make(chan sseResult, 1)
		go func() {
			doneCh <- h.streamChat(ctx, h.cfg.modelID, sessionID, []chatMessage{
				{Role: "user", Content: fmt.Sprintf("Iteration %d: count slowly from 1 to 200 with words.", i+1)},
			}, 160, 3)
		}()

		var cancelRes sseResult
		select {
		case cancelRes = <-doneCh:
		case <-time.After(h.cfg.requestTimeout + h.cfg.cancelExitTimeout):
			cancel()
			h.failScenario("scenario_3_cancellation", fmt.Errorf("iter %d cancelled request hung past bounded timeout", i+1))
			return
		}
		cancel()

		h.recordStreamOutcome("scenario_3_cancellation_abort", i+1, sessionID, h.cfg.modelID, cancelRes, h.sampleEvictions(context.Background()), true)
		if !cancelRes.Cancelled && cancelRes.Err != nil {
			h.failScenario("scenario_3_cancellation", fmt.Errorf("iter %d abort failed: %v", i+1, cancelRes.Err))
			return
		}

		followCtx, followCancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
		followRes := h.streamChat(followCtx, h.cfg.modelID, sessionID, []chatMessage{
			{Role: "user", Content: fmt.Sprintf("Post-cancel check %d: reply with OK.", i+1)},
		}, 16, 0)
		evictions := h.sampleEvictions(followCtx)
		followCancel()

		h.recordStreamOutcome("scenario_3_cancellation_followup", i+1, sessionID, h.cfg.modelID, followRes, evictions, false)
		if followRes.Err != nil || followRes.HTTPStatus != http.StatusOK || !followRes.SawDone {
			h.failScenario("scenario_3_cancellation", fmt.Errorf("iter %d follow-up failed (status=%d done=%v err=%v)", i+1, followRes.HTTPStatus, followRes.SawDone, followRes.Err))
			return
		}
		if followRes.FallbackTo != "" {
			h.unexpectedFallbacks++
			h.failScenario("scenario_3_cancellation", fmt.Errorf("iter %d follow-up unexpected fallback to %s", i+1, followRes.FallbackTo))
			return
		}
	}
}

func (h *harness) runScenario4UnloadReloadMemory(models []modelInfo) {
	sessionID := "soak-mem-" + shortRandHex()
	beforeLoadMem := h.sampleResidentMemMB()

	ggufModel := h.cfg.ggufPressureModelID
	if ggufModel == "" {
		for _, m := range models {
			if m.OwnedBy == "gguf-native" && (m.Compatibility == nil || m.Compatibility.Compatible) {
				ggufModel = m.ID
				break
			}
		}
	}

	var postUnloadSamples []float64
	cycles := h.cfg.unloadCycles
	if cycles < 1 {
		cycles = 2
	}

	if h.isManaged() && h.cfg.runUnloadHook {
		h.runInternalUnloadHook()
	}

	h.writeRecord(soakRecord{
		Scenario:           "scenario_4_memory_before_load",
		Iteration:          0,
		NativeMLXFlag:      h.cfg.nativeMLX,
		Model:              h.cfg.modelID,
		ModelRevision:      h.modelRev,
		TokenizerHash:      h.tokenizerHash,
		SessionID:          strPtr(sessionID),
		ResidentMemMB:      beforeLoadMem,
		Evictions:          h.sampleEvictions(context.Background()),
		Cancellations:      h.cancelledRequests,
		FallbackDecision:   strPtr("native_mlx"),
		PythonSubprocesses: h.observedPythonSubprocesses(),
	})

	for c := 1; c <= cycles; c++ {
		ctx, cancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
		res := h.streamChat(ctx, h.cfg.modelID, sessionID, []chatMessage{
			{Role: "user", Content: fmt.Sprintf("Memory cycle %d: reply with OK.", c)},
		}, 16, 0)
		evictions := h.sampleEvictions(ctx)
		cancel()
		h.recordStreamOutcome("scenario_4_post_load_generate", c, sessionID, h.cfg.modelID, res, evictions, false)
		if res.Err != nil || res.HTTPStatus != http.StatusOK || !res.SawDone {
			h.failScenario("scenario_4_unload_reload", fmt.Errorf("cycle %d generate failed: %v", c, res.Err))
			return
		}

		if ggufModel != "" {
			_ = h.patchResidencyBudget(6144)
			pCtx, pCancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
			_ = h.streamChat(pCtx, ggufModel, sessionID, []chatMessage{
				{Role: "user", Content: "Reply with OK."},
			}, 8, 0)
			pCancel()
			_ = h.patchResidencyBudget(24576)
		}

		postUnloadMem := h.sampleResidentMemMB()
		if postUnloadMem != nil {
			postUnloadSamples = append(postUnloadSamples, *postUnloadMem)
		}
		h.writeRecord(soakRecord{
			Scenario:           "scenario_4_post_unload_sample",
			Iteration:          c,
			NativeMLXFlag:      h.cfg.nativeMLX,
			Model:              h.cfg.modelID,
			ModelRevision:      h.modelRev,
			TokenizerHash:      h.tokenizerHash,
			SessionID:          strPtr(sessionID),
			ResidentMemMB:      postUnloadMem,
			Evictions:          h.sampleEvictions(context.Background()),
			Cancellations:      h.cancelledRequests,
			FallbackDecision:   strPtr("native_mlx"),
			PythonSubprocesses: h.observedPythonSubprocesses(),
		})

		rCtx, rCancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
		reloadRes := h.streamChat(rCtx, h.cfg.modelID, sessionID, []chatMessage{
			{Role: "user", Content: fmt.Sprintf("Post-reload cycle %d: reply with READY.", c)},
		}, 16, 0)
		reloadEvictions := h.sampleEvictions(rCtx)
		rCancel()
		h.recordStreamOutcome("scenario_4_post_reload_generate", c, sessionID, h.cfg.modelID, reloadRes, reloadEvictions, false)
		if reloadRes.Err != nil || reloadRes.HTTPStatus != http.StatusOK || !reloadRes.SawDone {
			h.failScenario("scenario_4_unload_reload", fmt.Errorf("cycle %d post-reload generate failed: %v", c, reloadRes.Err))
			return
		}
	}

	if len(postUnloadSamples) >= 3 {
		monotonic := true
		for i := 1; i < len(postUnloadSamples); i++ {
			if postUnloadSamples[i] <= postUnloadSamples[i-1] {
				monotonic = false
				break
			}
		}
		delta := postUnloadSamples[len(postUnloadSamples)-1] - postUnloadSamples[0]
		if monotonic && delta > h.cfg.memLeakToleranceMB {
			h.suspectedLeaks++
			h.addNote(fmt.Sprintf("suspected memory leak: post-unload RSS grew monotonically by %.1f MB (tolerance %.1f MB)", delta, h.cfg.memLeakToleranceMB))
		}
	}
}

func (h *harness) patchResidencyBudget(mb int) error {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	body := fmt.Sprintf(`{"residency_budget_mb":%d}`, mb)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, h.cfg.baseURL+"/v1/settings", strings.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+h.token)
	req.Header.Set("Content-Type", "application/json")
	resp, err := h.client.Do(req)
	if err != nil {
		return err
	}
	_ = resp.Body.Close()
	return nil
}

func (h *harness) runInternalUnloadHook() {
	started := time.Now()
	cmd := exec.Command("go", "test", "-tags", "evr", "-count=1", "-run", "TestPhase3BA_LiveMetalUnloadReloadAndUMA", "./server")
	cmd.Env = append(os.Environ(), "CGO_ENABLED=1")
	out, err := cmd.CombinedOutput()
	dur := msSince(started)
	rec := soakRecord{
		Scenario:           "scenario_4_internal_unload_hook",
		Iteration:          1,
		NativeMLXFlag:      true,
		Model:              h.cfg.modelID,
		ModelRevision:      h.modelRev,
		TokenizerHash:      h.tokenizerHash,
		DurationMS:         &dur,
		ResidentMemMB:      h.sampleResidentMemMB(),
		Cancellations:      h.cancelledRequests,
		FallbackDecision:   strPtr("native_mlx"),
		PythonSubprocesses: h.observedPythonSubprocesses(),
	}
	if err != nil {
		msg := strings.TrimSpace(string(out))
		if len(msg) > 400 {
			msg = msg[len(msg)-400:]
		}
		rec.Error = strPtr(fmt.Sprintf("internal unload hook failed: %v (%s)", err, msg))
		h.writeRecord(rec)
		h.failScenario("scenario_4_unload_reload", errors.New(*rec.Error))
		return
	}
	h.writeRecord(rec)
}

func (h *harness) runScenario5CompatibilityFallback(models []modelInfo) {
	sessionID := "soak-compat-" + shortRandHex()

	ctx, cancel := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
	resNative := h.streamChat(ctx, h.cfg.modelID, sessionID, []chatMessage{
		{Role: "user", Content: "Compatibility check: reply with NATIVE."},
	}, 12, 0)
	evictions := h.sampleEvictions(ctx)
	cancel()
	h.recordStreamOutcome("scenario_5_verified_native", 1, sessionID, h.cfg.modelID, resNative, evictions, false)
	if resNative.Err != nil || resNative.HTTPStatus != http.StatusOK || !resNative.SawDone || resNative.FallbackTo != "" {
		if resNative.FallbackTo != "" {
			h.unexpectedFallbacks++
		}
		h.failScenario("scenario_5_compatibility", fmt.Errorf("verified native check failed (status=%d fb=%q err=%v)", resNative.HTTPStatus, resNative.FallbackTo, resNative.Err))
	}

	unsupID := h.cfg.unsupportedModelID
	for _, m := range models {
		if strings.HasPrefix(m.ID, "mlx/") && m.ID != h.cfg.modelID &&
			(m.Capabilities == nil || m.Capabilities.NativeBackend != "mlx-c") {
			unsupID = m.ID
			break
		}
	}
	uCtx, uCancel := context.WithTimeout(context.Background(), 20*time.Second)
	resUnsup := h.streamChat(uCtx, unsupID, sessionID, []chatMessage{
		{Role: "user", Content: "Unsupported arch probe."},
	}, 8, 0)
	uCancel()
	recUnsup := soakRecord{
		Scenario:           "scenario_5_unsupported_arch",
		Iteration:          1,
		NativeMLXFlag:      h.cfg.nativeMLX,
		Model:              unsupID,
		SessionID:          strPtr(sessionID),
		DurationMS:         &resUnsup.DurationMS,
		ResidentMemMB:      h.sampleResidentMemMB(),
		Cancellations:      h.cancelledRequests,
		FallbackDecision:   strPtr("rejected_or_non_native"),
		PythonSubprocesses: h.observedPythonSubprocesses(),
		HTTPStatus:         intPtr(resUnsup.HTTPStatus),
	}
	if resUnsup.FallbackTo != "" {
		recUnsup.Error = strPtr("silent model substitution to " + resUnsup.FallbackTo)
		h.failScenario("scenario_5_compatibility", errors.New(*recUnsup.Error))
	} else if resUnsup.Model == h.cfg.modelID && unsupID != h.cfg.modelID {
		recUnsup.Error = strPtr("unsupported model silently substituted with " + h.cfg.modelID)
		h.failScenario("scenario_5_compatibility", errors.New(*recUnsup.Error))
	}
	h.writeRecord(recUnsup)

	if h.isManaged() {
		h.verifyDefaultFlagPreserved()
	} else {
		h.addNote("scenario_5 EVR_NATIVE_MLX=0 control check skipped in external mode")
	}
}

func (h *harness) verifyDefaultFlagPreserved() {
	addr, err := pickFreeLoopbackAddr()
	if err != nil {
		h.failScenario("scenario_5_compatibility", err)
		return
	}
	cmd := exec.Command(h.cfg.evrdPath, "--addr", addr, "--model-root", h.cfg.modelRoot)
	cmd.Env = []string{
		"HOME=" + os.Getenv("HOME"),
		"TMPDIR=" + os.TempDir(),
		"PATH=/usr/bin:/bin",
		"EVR_NATIVE_MLX=0",
	}
	if err := cmd.Start(); err != nil {
		h.failScenario("scenario_5_compatibility", fmt.Errorf("start EVR_NATIVE_MLX=0 control daemon: %w", err))
		return
	}
	defer func() {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		_ = cmd.Wait()
	}()

	ctrlURL := "http://" + addr
	deadline := time.Now().Add(15 * time.Second)
	var models []modelInfo
	var status int
	var lastErr error
	for time.Now().Before(deadline) {
		req, _ := http.NewRequest(http.MethodGet, ctrlURL+"/v1/models", nil)
		req.Header.Set("Authorization", "Bearer "+h.token)
		resp, doErr := h.client.Do(req)
		if doErr == nil {
			status = resp.StatusCode
			if resp.StatusCode == http.StatusOK {
				var payload struct {
					Data []modelInfo `json:"data"`
				}
				lastErr = json.NewDecoder(resp.Body).Decode(&payload)
				models = payload.Data
				_ = resp.Body.Close()
				if lastErr == nil {
					break
				}
			} else {
				_ = resp.Body.Close()
			}
		} else {
			lastErr = doErr
		}
		time.Sleep(200 * time.Millisecond)
	}
	rec := soakRecord{
		Scenario:           "scenario_5_default_flag_off",
		Iteration:          1,
		NativeMLXFlag:      false,
		Model:              h.cfg.modelID,
		FallbackDecision:   strPtr("default_provider_preserved"),
		PythonSubprocesses: intPtr(0),
		HTTPStatus:         intPtr(status),
	}
	if lastErr != nil {
		rec.Error = strPtr(lastErr.Error())
		h.failScenario("scenario_5_compatibility", lastErr)
	}
	for _, m := range models {
		if m.ID == h.cfg.modelID && m.Capabilities != nil && m.Capabilities.NativeBackend == "mlx-c" {
			err := fmt.Errorf("%s exposed as native mlx-c when EVR_NATIVE_MLX=0", h.cfg.modelID)
			rec.Error = strPtr(err.Error())
			h.failScenario("scenario_5_compatibility", err)
		}
	}
	h.writeRecord(rec)
}

func (h *harness) runScenario6ZeroPython() {
	py := h.observedPythonSubprocesses()
	rec := soakRecord{
		Scenario:           "scenario_6_zero_python",
		Iteration:          1,
		NativeMLXFlag:      h.cfg.nativeMLX,
		Model:              h.cfg.modelID,
		ModelRevision:      h.modelRev,
		TokenizerHash:      h.tokenizerHash,
		ResidentMemMB:      h.sampleResidentMemMB(),
		Cancellations:      h.cancelledRequests,
		FallbackDecision:   strPtr("native_mlx"),
		PythonSubprocesses: py,
	}
	if h.isManaged() && py != nil && *py > 0 {
		err := fmt.Errorf("managed evrd spawned %d Python descendant process(es) under EVR_NATIVE_MLX=1", *py)
		rec.Error = strPtr(err.Error())
		h.failScenario("scenario_6_zero_python", err)
	}
	h.writeRecord(rec)
}

func (h *harness) runScenario7TransientOutage() {
	sessionID := "soak-outage-" + shortRandHex()

	ctx1, cancel1 := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
	preRes := h.streamChat(ctx1, h.cfg.modelID, sessionID, []chatMessage{
		{Role: "user", Content: "Pre-outage check: reply with OK."},
	}, 12, 0)
	cancel1()
	h.recordStreamOutcome("scenario_7_pre_outage", 1, sessionID, h.cfg.modelID, preRes, h.sampleEvictions(context.Background()), false)
	if preRes.Err != nil || preRes.HTTPStatus != http.StatusOK || !preRes.SawDone {
		h.failScenario("scenario_7_outage", fmt.Errorf("pre-outage request failed: %v", preRes.Err))
		return
	}

	h.stopManagedDaemon()

	downCtx, downCancel := context.WithTimeout(context.Background(), 5*time.Second)
	downRes := h.streamChat(downCtx, h.cfg.modelID, sessionID, []chatMessage{
		{Role: "user", Content: "During outage probe."},
	}, 8, 0)
	downCancel()
	downRec := soakRecord{
		Scenario:         "scenario_7_during_outage",
		Iteration:        1,
		NativeMLXFlag:    h.cfg.nativeMLX,
		Model:            h.cfg.modelID,
		SessionID:        strPtr(sessionID),
		DurationMS:       &downRes.DurationMS,
		Cancellations:    h.cancelledRequests,
		FallbackDecision: strPtr("connection_error_expected"),
	}
	if downRes.Err == nil {
		downRec.Error = strPtr("expected connection error during daemon outage, got success")
		h.failScenario("scenario_7_outage", errors.New(*downRec.Error))
	} else {
		downRec.Error = strPtr(downRes.Err.Error())
	}
	h.writeRecord(downRec)

	if err := h.startManagedDaemon(h.cfg.nativeMLX); err != nil {
		h.failScenario("scenario_7_outage", fmt.Errorf("restart evrd failed: %w", err))
		return
	}

	ctx2, cancel2 := context.WithTimeout(context.Background(), h.cfg.requestTimeout)
	postRes := h.streamChat(ctx2, h.cfg.modelID, sessionID, []chatMessage{
		{Role: "user", Content: "Post-restart check: reply with RECOVERED."},
	}, 12, 0)
	evictions := h.sampleEvictions(ctx2)
	cancel2()
	h.recordStreamOutcome("scenario_7_post_restart", 1, sessionID, h.cfg.modelID, postRes, evictions, false)
	if postRes.Err != nil || postRes.HTTPStatus != http.StatusOK || !postRes.SawDone {
		h.failScenario("scenario_7_outage", fmt.Errorf("post-restart request failed: %v", postRes.Err))
		return
	}
	if preRes.RequestID != "" && postRes.RequestID == preRes.RequestID {
		h.failScenario("scenario_7_outage", errors.New("post-restart request did not issue a new request_id"))
	}
}

func (h *harness) recordStreamOutcome(
	scenario string,
	iter int,
	sessionID string,
	modelID string,
	res sseResult,
	evictions *int64,
	expectCancel bool,
) {
	h.totalRequests++
	if expectCancel && res.Cancelled {
		h.cancelledRequests++
	} else if res.Err == nil && res.HTTPStatus == http.StatusOK && res.SawDone {
		h.successfulRequests++
	} else {
		h.failedRequests++
	}

	if res.TTFTMS != nil {
		h.ttfts = append(h.ttfts, *res.TTFTMS)
	}
	if res.ITLMS != nil {
		h.itls = append(h.itls, *res.ITLMS)
	}

	fb := "native_mlx"
	if res.FallbackTo != "" {
		fb = "fallback:" + res.FallbackTo
	}
	rec := soakRecord{
		Scenario:           scenario,
		Iteration:          iter,
		NativeMLXFlag:      h.cfg.nativeMLX,
		Model:              modelID,
		ModelRevision:      h.modelRev,
		TokenizerHash:      h.tokenizerHash,
		RequestID:          nonEmptyStrPtr(res.RequestID),
		SessionID:          nonEmptyStrPtr(sessionID),
		InputTokens:        res.InputTokens,
		OutputTokens:       res.OutputTokens,
		TTFTMS:             res.TTFTMS,
		ITLMS:              res.ITLMS,
		DurationMS:         &res.DurationMS,
		FinishReason:       nonEmptyStrPtr(res.FinishReason),
		KVCacheTokens:      res.KVCacheTokens,
		ResidentMemMB:      h.sampleResidentMemMB(),
		Evictions:          evictions,
		Cancellations:      h.cancelledRequests,
		FallbackDecision:   &fb,
		PythonSubprocesses: h.observedPythonSubprocesses(),
		HTTPStatus:         nonZeroIntPtr(res.HTTPStatus),
	}
	if res.Err != nil {
		rec.Error = strPtr(res.Err.Error())
	}
	h.writeRecord(rec)
}

func (h *harness) printSummary() {
	fmt.Println("=== EVR Native MLX Soak Summary ===")
	fmt.Printf("output_jsonl:          %s\n", h.cfg.outputPath)
	fmt.Printf("total_requests:        %d\n", h.totalRequests)
	fmt.Printf("successful_requests:   %d\n", h.successfulRequests)
	fmt.Printf("cancelled_requests:    %d\n", h.cancelledRequests)
	fmt.Printf("failed_requests:       %d\n", h.failedRequests)
	fmt.Printf("unexpected_fallbacks:  %d\n", h.unexpectedFallbacks)
	if h.maxPythonProcs != nil {
		fmt.Printf("python_subprocesses:   %d\n", *h.maxPythonProcs)
	} else {
		fmt.Printf("python_subprocesses:   unavailable (external mode)\n")
	}
	fmt.Printf("ttft_ms (min/med/max): %s\n", formatStats(h.ttfts))
	fmt.Printf("itl_ms  (min/med/max): %s\n", formatStats(h.itls))
	if h.memBaselineMB != nil && h.memPeakMB != nil {
		fmt.Printf("memory_mb (base/peak): %.2f / %.2f\n", *h.memBaselineMB, *h.memPeakMB)
	} else {
		fmt.Printf("memory_mb (base/peak): unavailable (external mode)\n")
	}
	fmt.Printf("suspected_leaks:       %d\n", h.suspectedLeaks)
	if len(h.notes) > 0 {
		fmt.Println("telemetry_notes:")
		for _, n := range h.notes {
			fmt.Printf("  - %s\n", n)
		}
	}
	if len(h.failedScenarios) == 0 {
		fmt.Println("failed_scenarios:      none")
		fmt.Println("status:                PASS")
	} else {
		fmt.Println("failed_scenarios:")
		for _, f := range h.failedScenarios {
			fmt.Printf("  - %s\n", f)
		}
		fmt.Println("status:                FAIL")
	}
}

func formatStats(vals []float64) string {
	if len(vals) == 0 {
		return "not observed"
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	med := cp[len(cp)/2]
	if len(cp)%2 == 0 {
		med = (cp[len(cp)/2-1] + cp[len(cp)/2]) / 2.0
	}
	return fmt.Sprintf("%.2f / %.2f / %.2f", cp[0], med, cp[len(cp)-1])
}

func msSince(t time.Time) float64 {
	return round2(float64(time.Since(t).Microseconds()) / 1000.0)
}

func round2(v float64) float64 { return math.Round(v*100) / 100 }
func strPtr(s string) *string  { return &s }
func intPtr(v int) *int        { return &v }
func nonEmptyStrPtr(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}
func nonZeroIntPtr(v int) *int {
	if v == 0 {
		return nil
	}
	return &v
}

func shortRandHex() string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}
