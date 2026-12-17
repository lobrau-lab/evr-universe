package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// UnifiedEvent mirrors the Phase 0 TelemetryEvent schema shared between EVR-Universe and Nova-Claw.
type UnifiedEvent struct {
	EventID      string         `json:"event_id"`
	Agent        string         `json:"agent"`
	SessionID    string         `json:"session_id,omitempty"`
	TaskID       string         `json:"task_id,omitempty"`
	RunID        string         `json:"run_id,omitempty"`
	TraceID      string         `json:"trace_id,omitempty"`
	Timestamp    string         `json:"timestamp"`
	EventType    string         `json:"event_type"`
	Operation    string         `json:"operation"`
	Status       string         `json:"status"`
	Model        string         `json:"model,omitempty"`
	Provider     string         `json:"provider,omitempty"`
	ToolName     string         `json:"tool_name,omitempty"`
	InputTokens  int            `json:"input_tokens"`
	OutputTokens int            `json:"output_tokens"`
	CachedTokens int            `json:"cached_tokens"`
	LatencyMS    float64        `json:"latency_ms"`
	Metadata     map[string]any `json:"metadata,omitempty"`
}

// EventCollector stores correlated inference and agent execution events in a bounded
// ring buffer with optional append-only JSONL persistence (metadata-only, secret-redacted).
type EventCollector struct {
	mu          sync.Mutex
	maxInMemory int
	filePath    string
	events      []UnifiedEvent
	seq         int64
}

func NewEventCollectorFromEnv() *EventCollector {
	path := strings.TrimSpace(os.Getenv("EVR_AGENT_EVENTS_FILE"))
	if path == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			path = filepath.Join(home, ".evr", "telemetry", "agent_events.jsonl")
		}
	}
	return &EventCollector{
		maxInMemory: 2048,
		filePath:    path,
		events:      make([]UnifiedEvent, 0, 256),
	}
}

func (ec *EventCollector) Record(ev UnifiedEvent) (UnifiedEvent, error) {
	if ec == nil {
		return ev, nil
	}
	ev.EventType = strings.TrimSpace(ev.EventType)
	ev.Operation = strings.TrimSpace(ev.Operation)
	ev.Status = strings.TrimSpace(ev.Status)
	if ev.EventType == "" || ev.Operation == "" {
		return ev, fmt.Errorf("event_type and operation are required")
	}
	if ev.Status == "" {
		ev.Status = "success"
	}
	if ev.Agent == "" {
		ev.Agent = "evrd"
	}
	if ev.Timestamp == "" {
		ev.Timestamp = time.Now().UTC().Format(time.RFC3339)
	}
	// Strip raw prompt/response content by default (metadata-only safety rule).
	if ev.Metadata != nil {
		delete(ev.Metadata, "prompt_content")
		delete(ev.Metadata, "response_content")
	}

	ec.mu.Lock()
	defer ec.mu.Unlock()
	ec.seq++
	if ev.EventID == "" {
		ev.EventID = fmt.Sprintf("evt_%06d", ec.seq)
	}
	if len(ec.events) >= ec.maxInMemory {
		copy(ec.events, ec.events[1:])
		ec.events[len(ec.events)-1] = ev
	} else {
		ec.events = append(ec.events, ev)
	}
	if ec.filePath != "" {
		if err := os.MkdirAll(filepath.Dir(ec.filePath), 0o700); err == nil {
			if f, err := os.OpenFile(ec.filePath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); err == nil {
				if line, err := json.Marshal(ev); err == nil {
					_, _ = f.Write(append(line, '\n'))
				}
				_ = f.Close()
			}
		}
	}
	return ev, nil
}

func (ec *EventCollector) Query(sessionID, taskID, traceID, eventType string, limit int) []UnifiedEvent {
	if ec == nil {
		return nil
	}
	if limit <= 0 || limit > 1000 {
		limit = 200
	}
	ec.mu.Lock()
	defer ec.mu.Unlock()
	out := make([]UnifiedEvent, 0, min(limit, len(ec.events)))
	for _, ev := range ec.events {
		if sessionID != "" && ev.SessionID != sessionID {
			continue
		}
		if taskID != "" && ev.TaskID != taskID {
			continue
		}
		if traceID != "" && ev.TraceID != traceID {
			continue
		}
		if eventType != "" && ev.EventType != eventType {
			continue
		}
		out = append(out, ev)
		if len(out) >= limit {
			break
		}
	}
	return out
}

func (ec *EventCollector) Summary() map[string]any {
	if ec == nil {
		return map[string]any{"total_events": 0}
	}
	ec.mu.Lock()
	defer ec.mu.Unlock()
	infEvents := 0
	toolEvents := 0
	errEvents := 0
	inTok := 0
	outTok := 0
	byModel := make(map[string]int)
	for _, ev := range ec.events {
		if strings.HasPrefix(ev.EventType, "inference.") {
			infEvents++
			if ev.Model != "" {
				byModel[ev.Model]++
			}
		}
		if ev.EventType == "tool.invoked" {
			toolEvents++
		}
		if ev.Status == "error" || ev.Status == "denied" || ev.Status == "timeout" {
			errEvents++
		}
		inTok += ev.InputTokens
		outTok += ev.OutputTokens
	}
	return map[string]any{
		"total_events":        len(ec.events),
		"inference_events":    infEvents,
		"tool_invocations":    toolEvents,
		"error_events":        errEvents,
		"total_input_tokens":  inTok,
		"total_output_tokens": outTok,
		"by_model":            byModel,
	}
}

func (r *Router) telemetryEvents(w http.ResponseWriter, req *http.Request) {
	if r.events == nil {
		writeError(w, http.StatusServiceUnavailable, "event collector disabled", "server_error")
		return
	}
	if req.Method == http.MethodPost {
		var ev UnifiedEvent
		if err := decodeBody(w, req, &ev); err != nil {
			writeError(w, http.StatusBadRequest, "invalid telemetry event JSON", "invalid_request_error")
			return
		}
		saved, err := r.events.Record(ev)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error(), "invalid_request_error")
			return
		}
		writeJSON(w, http.StatusAccepted, saved)
		return
	}
	q := req.URL.Query()
	limit, _ := strconv.Atoi(q.Get("limit"))
	items := r.events.Query(q.Get("session_id"), q.Get("task_id"), q.Get("trace_id"), q.Get("event_type"), limit)
	writeJSON(w, http.StatusOK, map[string]any{
		"summary": r.events.Summary(),
		"events":  items,
	})
}

func (r *Router) recordInferenceEvent(req *http.Request, modelID string, res ChatResult, latency time.Duration, status string, meta map[string]any) {
	if r == nil || r.events == nil {
		return
	}
	_, _ = r.events.Record(UnifiedEvent{
		Agent:        "evrd",
		SessionID:    strings.TrimSpace(req.Header.Get("X-EVR-Session")),
		TaskID:       strings.TrimSpace(req.Header.Get("X-EVR-Task")),
		RunID:        strings.TrimSpace(req.Header.Get("X-EVR-Run")),
		TraceID:      strings.TrimSpace(req.Header.Get("X-EVR-Trace")),
		EventType:    "inference.response",
		Operation:    "chat_completion",
		Status:       status,
		Model:        modelID,
		Provider:     "evr_universe",
		InputTokens:  res.PromptTokens,
		OutputTokens: res.CompletionTokens,
		CachedTokens: res.CachedTokens,
		LatencyMS:    float64(latency.Microseconds()) / 1000.0,
		Metadata:     meta,
	})
}
