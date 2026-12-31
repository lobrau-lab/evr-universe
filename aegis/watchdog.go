package aegis

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// StageRequest arms the independent watchdog with a rollback snapshot and dead-man deadline.
type StageRequest struct {
	StageID         string `json:"stage_id"`
	TargetPath      string `json:"target_path"`
	RollbackContent string `json:"rollback_content"`
	DeadlineMS      int64  `json:"deadline_ms"`
}

// StageStatus reports the current lifecycle state of a watchdog-armed R3+ change.
type StageStatus struct {
	StageID      string `json:"stage_id"`
	TargetPath   string `json:"target_path"`
	State        string `json:"state"` // "armed" | "committed" | "rolled_back"
	ArmedAt      string `json:"armed_at"`
	DeadlineAt   string `json:"deadline_at"`
	ResolvedAt   string `json:"resolved_at,omitempty"`
	RollbackErr  string `json:"rollback_error,omitempty"`
}

type armedEntry struct {
	status          StageStatus
	rollbackContent string
	timer           *time.Timer
}

// WatchdogServer runs in an independent failure domain (standalone binary or isolated listener)
// over a Unix domain socket (~/.evr/aegis.sock). If a staged R3+ change misses its commit ACK
// deadline — even if the primary AEGIS guard, coordinator, or network path dies — the watchdog
// automatically restores the checkpointed file from its local disk store.
type WatchdogServer struct {
	sockPath string
	stateDir string

	mu     sync.Mutex
	stages map[string]*armedEntry

	ln  net.Listener
	srv *http.Server
}

func NewWatchdogServer(sockPath, stateDir string) (*WatchdogServer, error) {
	if strings.TrimSpace(sockPath) == "" {
		return nil, errors.New("aegis-watchdog: sockPath is required")
	}
	if stateDir != "" {
		if err := os.MkdirAll(stateDir, 0o700); err != nil {
			return nil, err
		}
	}
	w := &WatchdogServer{
		sockPath: sockPath,
		stateDir: stateDir,
		stages:   make(map[string]*armedEntry),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", w.handleHealth)
	mux.HandleFunc("/stage", w.handleStage)
	mux.HandleFunc("/ack", w.handleAck)
	mux.HandleFunc("/status/", w.handleStatus)
	w.srv = &http.Server{Handler: mux}
	return w, nil
}

// Start binds the Unix domain socket (chmod 0600) and begins serving requests.
func (w *WatchdogServer) Start() error {
	if err := os.MkdirAll(filepath.Dir(w.sockPath), 0o700); err != nil {
		return err
	}
	_ = os.Remove(w.sockPath)
	ln, err := net.Listen("unix", w.sockPath)
	if err != nil {
		return err
	}
	_ = os.Chmod(w.sockPath, 0o600)
	w.ln = ln
	go func() {
		_ = w.srv.Serve(ln)
	}()
	return nil
}

// Close stops the watchdog HTTP listener and cancels any pending timers.
func (w *WatchdogServer) Close(ctx context.Context) error {
	w.mu.Lock()
	for _, entry := range w.stages {
		if entry.timer != nil {
			entry.timer.Stop()
		}
	}
	w.mu.Unlock()
	err := w.srv.Shutdown(ctx)
	_ = os.Remove(w.sockPath)
	return err
}

func (w *WatchdogServer) handleHealth(rw http.ResponseWriter, r *http.Request) {
	rw.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(rw).Encode(map[string]any{
		"status":  "ok",
		"service": "aegis-watchdog",
		"socket":  w.sockPath,
	})
}

func (w *WatchdogServer) handleStage(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req StageRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(rw, "invalid json", http.StatusBadRequest)
		return
	}
	if req.StageID == "" || req.TargetPath == "" || req.DeadlineMS <= 0 {
		http.Error(rw, "stage_id, target_path, and positive deadline_ms are required", http.StatusBadRequest)
		return
	}

	// Persist rollback snapshot in the watchdog's independent state directory.
	if w.stateDir != "" {
		snapPath := filepath.Join(w.stateDir, req.StageID+".rollback")
		if err := os.WriteFile(snapPath, []byte(req.RollbackContent), 0o600); err != nil {
			http.Error(rw, "failed to persist rollback snapshot", http.StatusInternalServerError)
			return
		}
	}

	now := time.Now().UTC()
	dl := time.Duration(req.DeadlineMS) * time.Millisecond
	entry := &armedEntry{
		status: StageStatus{
			StageID:    req.StageID,
			TargetPath: req.TargetPath,
			State:      "armed",
			ArmedAt:    now.Format(time.RFC3339Nano),
			DeadlineAt: now.Add(dl).Format(time.RFC3339Nano),
		},
		rollbackContent: req.RollbackContent,
	}

	w.mu.Lock()
	if prev, exists := w.stages[req.StageID]; exists && prev.timer != nil {
		prev.timer.Stop()
	}
	entry.timer = time.AfterFunc(dl, func() {
		w.executeDeadManRollback(req.StageID)
	})
	w.stages[req.StageID] = entry
	w.mu.Unlock()

	rw.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(rw).Encode(entry.status)
}

func (w *WatchdogServer) executeDeadManRollback(stageID string) {
	w.mu.Lock()
	entry, ok := w.stages[stageID]
	if !ok || entry.status.State != "armed" {
		w.mu.Unlock()
		return
	}
	target := entry.status.TargetPath
	content := entry.rollbackContent
	w.mu.Unlock()

	err := os.WriteFile(target, []byte(content), 0o600)

	w.mu.Lock()
	defer w.mu.Unlock()
	if entry.status.State != "armed" {
		return
	}
	entry.status.State = "rolled_back"
	entry.status.ResolvedAt = time.Now().UTC().Format(time.RFC3339Nano)
	if err != nil {
		entry.status.RollbackErr = err.Error()
	}
}

func (w *WatchdogServer) handleAck(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var body struct {
		StageID string `json:"stage_id"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.StageID == "" {
		http.Error(rw, "stage_id required", http.StatusBadRequest)
		return
	}

	w.mu.Lock()
	entry, ok := w.stages[body.StageID]
	if !ok {
		w.mu.Unlock()
		http.Error(rw, "stage not found", http.StatusNotFound)
		return
	}
	if entry.status.State != "armed" {
		st := entry.status
		w.mu.Unlock()
		rw.WriteHeader(http.StatusConflict)
		_ = json.NewEncoder(rw).Encode(st)
		return
	}
	if entry.timer != nil {
		entry.timer.Stop()
	}
	entry.status.State = "committed"
	entry.status.ResolvedAt = time.Now().UTC().Format(time.RFC3339Nano)
	st := entry.status
	w.mu.Unlock()

	rw.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(rw).Encode(st)
}

func (w *WatchdogServer) handleStatus(rw http.ResponseWriter, r *http.Request) {
	stageID := strings.TrimPrefix(r.URL.Path, "/status/")
	w.mu.Lock()
	entry, ok := w.stages[stageID]
	if !ok {
		w.mu.Unlock()
		http.Error(rw, "stage not found", http.StatusNotFound)
		return
	}
	st := entry.status
	w.mu.Unlock()

	rw.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(rw).Encode(st)
}

// WatchdogClient talks to a WatchdogServer over its Unix domain socket.
type WatchdogClient struct {
	sockPath string
	http     *http.Client
}

func NewWatchdogClient(sockPath string) *WatchdogClient {
	transport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", sockPath)
		},
	}
	return &WatchdogClient{
		sockPath: sockPath,
		http: &http.Client{
			Transport: transport,
			Timeout:   5 * time.Second,
		},
	}
}

func (c *WatchdogClient) Health(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://aegis-watchdog/health", nil)
	if err != nil {
		return err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("watchdog health returned HTTP %d", resp.StatusCode)
	}
	return nil
}

func (c *WatchdogClient) Stage(ctx context.Context, s StageRequest) error {
	raw, err := json.Marshal(s)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://aegis-watchdog/stage", bytes.NewReader(raw))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("watchdog stage returned HTTP %d", resp.StatusCode)
	}
	return nil
}

func (c *WatchdogClient) Ack(ctx context.Context, stageID string) error {
	raw, _ := json.Marshal(map[string]string{"stage_id": stageID})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://aegis-watchdog/ack", bytes.NewReader(raw))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("watchdog ack returned HTTP %d", resp.StatusCode)
	}
	return nil
}

func (c *WatchdogClient) Status(ctx context.Context, stageID string) (StageStatus, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://aegis-watchdog/status/"+stageID, nil)
	if err != nil {
		return StageStatus{}, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return StageStatus{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return StageStatus{}, fmt.Errorf("watchdog status returned HTTP %d", resp.StatusCode)
	}
	var st StageStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return StageStatus{}, err
	}
	return st, nil
}
