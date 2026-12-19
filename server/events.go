package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// UnifiedEvent mirrors the UAI-1 / EVR-NO TelemetryEvent contract.
type UnifiedEvent struct {
	EventID       string         `json:"event_id"`
	SchemaVersion string         `json:"schema_version,omitempty"`
	OwnerScope    string         `json:"owner_scope,omitempty"`
	Agent         string         `json:"agent"`
	SessionID     string         `json:"session_id,omitempty"`
	TaskID        string         `json:"task_id,omitempty"`
	RunID         string         `json:"run_id,omitempty"`
	TraceID       string         `json:"trace_id,omitempty"`
	AttemptID     *int           `json:"attempt_id,omitempty"`
	SequenceID    *int64         `json:"sequence_id,omitempty"`
	Timestamp     string         `json:"timestamp"`
	EventType     string         `json:"event_type"`
	Operation     string         `json:"operation"`
	Status        string         `json:"status"`
	Model         string         `json:"model,omitempty"`
	Provider      string         `json:"provider,omitempty"`
	ToolName      string         `json:"tool_name,omitempty"`
	AgentState    string         `json:"agent_state,omitempty"`
	InputTokens   int            `json:"input_tokens"`
	OutputTokens  int            `json:"output_tokens"`
	CachedTokens  int            `json:"cached_tokens"`
	LatencyMS     float64        `json:"latency_ms"`
	TTFTMS        float64        `json:"ttft_ms,omitempty"`
	ITLMS         float64        `json:"itl_ms,omitempty"`
	Metadata      map[string]any `json:"metadata,omitempty"`
}

var disallowedToolCompletedFields = map[string]struct{}{
	"stdout":           {},
	"stderr":           {},
	"output":           {},
	"prefix":           {},
	"tail":             {},
	"body":             {},
	"content":          {},
	"prompt_content":   {},
	"response_content": {},
	"raw_output":       {},
}

func validateToolCompletedMetadata(meta map[string]any) error {
	for k := range meta {
		if _, banned := disallowedToolCompletedFields[strings.ToLower(strings.TrimSpace(k))]; banned {
			return fmt.Errorf("disallowed text field %q in metadata-only tool.completed event", k)
		}
	}
	return nil
}

func isHex32Lower(s string) bool {
	if len(s) != 32 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// EventCollector stores correlated inference and agent execution events in a bounded,
// idempotent ring buffer with append-only JSONL durability across evrd restarts.
type EventCollector struct {
	mu          sync.Mutex
	maxInMemory int
	filePath    string
	events      []UnifiedEvent
	seenIDs     map[string]struct{}
	seq         int64
}

func NewEventCollectorFromEnv() *EventCollector {
	path := strings.TrimSpace(os.Getenv("EVR_AGENT_EVENTS_FILE"))
	if path == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			path = filepath.Join(home, ".evr", "telemetry", "agent_events.jsonl")
		}
	}
	ec := &EventCollector{
		maxInMemory: 4096,
		filePath:    path,
		events:      make([]UnifiedEvent, 0, 256),
		seenIDs:     make(map[string]struct{}, 256),
	}
	ec.loadExisting()
	return ec
}

func (ec *EventCollector) loadExisting() {
	if ec == nil || ec.filePath == "" {
		return
	}
	f, err := os.Open(filepath.Clean(ec.filePath))
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var ev UnifiedEvent
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			continue
		}
		if ev.EventID != "" {
			if _, dup := ec.seenIDs[ev.EventID]; dup {
				continue
			}
			ec.seenIDs[ev.EventID] = struct{}{}
		}
		ec.seq++
		if len(ec.events) >= ec.maxInMemory {
			evicted := ec.events[0]
			if evicted.EventID != "" {
				delete(ec.seenIDs, evicted.EventID)
			}
			copy(ec.events, ec.events[1:])
			ec.events[len(ec.events)-1] = ev
		} else {
			ec.events = append(ec.events, ev)
		}
	}
	if err := sc.Err(); err != nil {
		log.Printf("event collector: error scanning %s: %v", ec.filePath, err)
	}
}

// Record ingests an event idempotently (returns deduplicated=true if event_id was already recorded).
func (ec *EventCollector) Record(ev UnifiedEvent) (UnifiedEvent, bool, error) {
	if ec == nil {
		return ev, false, nil
	}
	ev.EventType = strings.TrimSpace(ev.EventType)
	ev.Operation = strings.TrimSpace(ev.Operation)
	ev.Status = strings.TrimSpace(ev.Status)
	if ev.EventType == "" || ev.Operation == "" {
		return ev, false, fmt.Errorf("event_type and operation are required")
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
	if ev.EventType == "tool.completed" && ev.Metadata != nil {
		if err := validateToolCompletedMetadata(ev.Metadata); err != nil {
			return ev, false, err
		}
	}
	if ev.Metadata != nil {
		delete(ev.Metadata, "prompt_content")
		delete(ev.Metadata, "response_content")
	}

	ec.mu.Lock()
	defer ec.mu.Unlock()
	if ev.EventID != "" {
		if _, dup := ec.seenIDs[ev.EventID]; dup {
			return ev, true, nil
		}
	}
	ec.seq++
	if ev.EventID == "" {
		ev.EventID = fmt.Sprintf("evt_%d_%06d", time.Now().UnixNano(), ec.seq)
	}
	ec.seenIDs[ev.EventID] = struct{}{}
	if len(ec.events) >= ec.maxInMemory {
		evicted := ec.events[0]
		if evicted.EventID != "" {
			delete(ec.seenIDs, evicted.EventID)
		}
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
	return ev, false, nil
}

func (ec *EventCollector) SnapshotEvents() []UnifiedEvent {
	if ec == nil {
		return nil
	}
	ec.mu.Lock()
	defer ec.mu.Unlock()
	out := make([]UnifiedEvent, len(ec.events))
	copy(out, ec.events)
	return out
}

func (ec *EventCollector) Query(sessionID, taskID, traceID, eventType string, limit int) []UnifiedEvent {
	return ec.QueryWithAgent("", sessionID, taskID, traceID, eventType, limit)
}

func (ec *EventCollector) QueryWithAgent(agent, sessionID, taskID, traceID, eventType string, limit int) []UnifiedEvent {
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
		if agent != "" && ev.Agent != agent {
			continue
		}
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

// TraceEvents returns all events for traceID (checking disk JSONL for durability across restarts,
// with legacy fallback to metadata.trace_id) sorted by sequence_id then timestamp.
func (ec *EventCollector) TraceEvents(traceID string) []UnifiedEvent {
	if ec == nil || traceID == "" {
		return nil
	}
	seen := make(map[string]struct{})
	out := make([]UnifiedEvent, 0, 16)
	match := func(ev UnifiedEvent) bool {
		if ev.TraceID == traceID {
			return true
		}
		if ev.TraceID == "" && ev.Metadata != nil {
			if mt, ok := ev.Metadata["trace_id"].(string); ok && mt == traceID {
				return true
			}
		}
		return false
	}
	ec.mu.Lock()
	fp := ec.filePath
	mem := make([]UnifiedEvent, len(ec.events))
	copy(mem, ec.events)
	ec.mu.Unlock()

	if fp != "" {
		if f, err := os.Open(filepath.Clean(fp)); err == nil {
			sc := bufio.NewScanner(f)
			sc.Buffer(make([]byte, 64<<10), 1<<20)
			for sc.Scan() {
				line := strings.TrimSpace(sc.Text())
				if line == "" {
					continue
				}
				var ev UnifiedEvent
				if err := json.Unmarshal([]byte(line), &ev); err != nil {
					continue
				}
				if match(ev) {
					if ev.EventID != "" {
						if _, dup := seen[ev.EventID]; dup {
							continue
						}
						seen[ev.EventID] = struct{}{}
					}
					out = append(out, ev)
				}
			}
			if err := sc.Err(); err != nil {
				log.Printf("event collector: error scanning %s: %v", fp, err)
			}
			_ = f.Close()
		}
	}
	for _, ev := range mem {
		if match(ev) {
			if ev.EventID != "" {
				if _, dup := seen[ev.EventID]; dup {
					continue
				}
				seen[ev.EventID] = struct{}{}
			}
			out = append(out, ev)
		}
	}
	// Stable causal sort: sequence_id (when both present), else timestamp.
	for i := 1; i < len(out); i++ {
		for j := i; j > 0; j-- {
			a, b := out[j-1], out[j]
			less := false
			if a.SequenceID != nil && b.SequenceID != nil {
				less = *b.SequenceID < *a.SequenceID
			} else {
				less = b.Timestamp < a.Timestamp
			}
			if less {
				out[j-1], out[j] = out[j], out[j-1]
			} else {
				break
			}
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
	byAgent := make(map[string]int)
	for _, ev := range ec.events {
		if ev.Agent != "" {
			byAgent[ev.Agent]++
		}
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
		"by_agent":            byAgent,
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
		saved, dup, err := r.events.Record(ev)
		if err != nil {
			code := http.StatusBadRequest
			if strings.Contains(err.Error(), "disallowed text field") {
				code = http.StatusUnprocessableEntity
			}
			writeError(w, code, err.Error(), "invalid_request_error")
			return
		}
		if dup {
			writeJSON(w, http.StatusOK, map[string]any{"deduplicated": true, "event": saved})
			return
		}
		writeJSON(w, http.StatusAccepted, saved)
		return
	}
	q := req.URL.Query()
	limit, _ := strconv.Atoi(q.Get("limit"))
	items := r.events.QueryWithAgent(q.Get("agent"), q.Get("session_id"), q.Get("task_id"), q.Get("trace_id"), q.Get("event_type"), limit)
	writeJSON(w, http.StatusOK, map[string]any{
		"summary": r.events.Summary(),
		"events":  items,
	})
}

func resolveClientAgent(req *http.Request) string {
	for _, hdr := range []string{"X-EVR-Agent", "X-StarNet-Agent"} {
		if v := strings.TrimSpace(req.Header.Get(hdr)); v != "" {
			return v
		}
	}
	if ua := strings.TrimSpace(req.Header.Get("User-Agent")); ua != "" {
		if idx := strings.IndexAny(ua, "/ "); idx > 0 {
			return strings.ToLower(ua[:idx])
		}
		if len(ua) <= 32 {
			return strings.ToLower(ua)
		}
	}
	return "evrd"
}

func (r *Router) recordInferenceEvent(req *http.Request, modelID string, res ChatResult, latency time.Duration, status string, meta map[string]any) {
	if r == nil || r.events == nil {
		return
	}
	_, _, _ = r.events.Record(UnifiedEvent{
		Agent:        resolveClientAgent(req),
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
		TTFTMS:       res.TTFTMS,
		ITLMS:        res.ITLMS,
		Metadata:     meta,
	})
}
