package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const wilsonZ196 = 1.96

// OutcomeSubmission is the client payload for POST /v1/telemetry/outcomes.
type OutcomeSubmission struct {
	OutcomeID          string         `json:"outcome_id,omitempty"`
	SchemaVersion      string         `json:"schema_version,omitempty"`
	OwnerScope         string         `json:"owner_scope,omitempty"`
	Environment        string         `json:"environment,omitempty"`
	RecordOrigin       string         `json:"record_origin,omitempty"`
	ProductionEligible *bool          `json:"production_eligible,omitempty"`
	TraceID            string         `json:"trace_id"`
	TaskID             string         `json:"task_id"`
	AttemptID          *int           `json:"attempt_id"`
	Agent              string         `json:"agent,omitempty"`
	Model              string         `json:"model,omitempty"`
	ConfigVersion      string         `json:"config_version,omitempty"`
	ConfigSHA256       string         `json:"config_sha256,omitempty"`
	EngineVersion      string         `json:"engine_version,omitempty"`
	PolicyHash         string         `json:"policy_hash,omitempty"`
	Success            *bool          `json:"success"`
	Verified           *bool          `json:"verified"`
	Authorized         *bool          `json:"authorized,omitempty"`
	FilesTouched       []string       `json:"files_touched,omitempty"`
	Verifier           string         `json:"verifier,omitempty"`
	BugCategory        string         `json:"bug_category,omitempty"`
	Metadata           map[string]any `json:"metadata,omitempty"`
}

// OutcomeRecord is the durable, server-stamped record persisted to outcomes.jsonl.
type OutcomeRecord struct {
	OutcomeID          string         `json:"outcome_id"`
	PayloadHash        string         `json:"payload_hash"`
	IngestedAt         string         `json:"ingested_at"`
	SchemaVersion      string         `json:"schema_version,omitempty"`
	OwnerScope         string         `json:"owner_scope,omitempty"`
	Environment        string         `json:"environment,omitempty"`
	RecordOrigin       string         `json:"record_origin,omitempty"`
	ProductionEligible *bool          `json:"production_eligible,omitempty"`
	TraceID            string         `json:"trace_id"`
	TaskID             string         `json:"task_id"`
	AttemptID          int            `json:"attempt_id"`
	Agent              string         `json:"agent,omitempty"`
	Model              string         `json:"model,omitempty"`
	ConfigVersion      string         `json:"config_version,omitempty"`
	ConfigSHA256       string         `json:"config_sha256,omitempty"`
	EngineVersion      string         `json:"engine_version,omitempty"`
	PolicyHash         string         `json:"policy_hash,omitempty"`
	Success            *bool          `json:"success"`
	Verified           *bool          `json:"verified"`
	Authorized         *bool          `json:"authorized,omitempty"`
	FilesTouched       []string       `json:"files_touched,omitempty"`
	Verifier           string         `json:"verifier,omitempty"`
	BugCategory        string         `json:"bug_category,omitempty"`
	Metadata           map[string]any `json:"metadata,omitempty"`
}

// ReliabilityDecomposition splits task reliability via the probability chain rule:
// R_task = P(A) * P(E | A) * P(V | E, A) (authorization x execution x independent verification).
// Conditional probabilities stay nil (JSON null) whenever their denominator is 0.
// Unverified executions (verified == null) are excluded from the P(V | E, A) denominator
// and reported separately via VerificationCoverage and UnknownRate.
type ReliabilityDecomposition struct {
	NTotal               int      `json:"n_total"`
	NAuthorized          int      `json:"n_authorized"`
	NExecuted            int      `json:"n_executed"`
	NVerified            int      `json:"n_verified"`
	NVerifierFailed      int      `json:"n_verifier_failed"`
	NVerifierMissing     int      `json:"n_verifier_missing"`
	PAuthorize           *float64 `json:"p_authorize"`
	PExecuteGivenA       *float64 `json:"p_execute_given_auth"`
	PVerifyGivenEA       *float64 `json:"p_verify_given_exec_auth"`
	VerificationCoverage *float64 `json:"verification_coverage"`
	UnknownRate          *float64 `json:"unknown_rate"`
	RTask                *float64 `json:"r_task"`
}

type AggregateBucket struct {
	NTotal      int                       `json:"n_total"`
	NVerified   int                       `json:"n_verified"`
	NMissing    int                       `json:"n_missing"`
	Successes   int                       `json:"successes"`
	PassRate    *float64                  `json:"pass_rate"`
	WilsonLo    *float64                  `json:"wilson_lo"`
	WilsonHi    *float64                  `json:"wilson_hi"`
	Reliability *ReliabilityDecomposition `json:"reliability,omitempty"`
}

// DeriveOutcomeID computes SHA256(canonical_json([trace_id, task_id, attempt_id]))[:32] (lowercase hex).
func DeriveOutcomeID(traceID, taskID string, attemptID int) string {
	raw, _ := json.Marshal([]any{traceID, taskID, attemptID})
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])[:32]
}

// ComputeOutcomePayloadHash hashes normalized client fields (excluding server stamps).
func ComputeOutcomePayloadHash(sub OutcomeSubmission) string {
	norm := map[string]any{
		"schema_version": sub.SchemaVersion,
		"owner_scope":    sub.OwnerScope,
		"trace_id":       sub.TraceID,
		"task_id":        sub.TaskID,
		"attempt_id":     *sub.AttemptID,
		"agent":          sub.Agent,
		"model":          sub.Model,
		"config_version": sub.ConfigVersion,
		"config_sha256":  sub.ConfigSHA256,
		"engine_version": sub.EngineVersion,
		"policy_hash":    sub.PolicyHash,
		"success":        sub.Success,
		"verified":       sub.Verified,
		"files_touched":  sub.FilesTouched,
		"verifier":       sub.Verifier,
		"bug_category":   sub.BugCategory,
		"metadata":       sub.Metadata,
	}
	if sub.Authorized != nil {
		norm["authorized"] = *sub.Authorized
	}
	raw, _ := json.Marshal(norm) // Go encoding/json sorts map keys deterministically with no spaces.
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// WilsonInterval computes fixed z=1.96 Wilson bounds rounded to 3 dp (floor lo, ceil hi).
// Returns (nil, nil, nil) when n == 0 (missing evidence stays null).
func WilsonInterval(successes, n int) (*float64, *float64, *float64) {
	if n <= 0 {
		return nil, nil, nil
	}
	if successes < 0 {
		successes = 0
	}
	if successes > n {
		successes = n
	}
	nf := float64(n)
	p := float64(successes) / nf
	z2 := wilsonZ196 * wilsonZ196
	denom := 1.0 + z2/nf
	center := (p + z2/(2.0*nf)) / denom
	half := (wilsonZ196 / denom) * math.Sqrt((p*(1.0-p))/nf+z2/(4.0*nf*nf))
	lo := math.Max(0.0, math.Min(1.0, center-half))
	hi := math.Max(0.0, math.Min(1.0, center+half))

	pr := math.Round(p*1000.0) / 1000.0
	lo3 := math.Floor(lo*1000.0) / 1000.0
	hi3 := math.Ceil(hi*1000.0) / 1000.0
	if lo3 > pr {
		lo3 = pr
	}
	if hi3 < pr {
		hi3 = pr
	}
	return &pr, &lo3, &hi3
}

// OutcomeStore persists verified outcome records append-only with fsync() durability,
// crash-tolerant trailing-line recovery, and exact 201/200/409/422 semantics.
type OutcomeStore struct {
	mu       sync.Mutex
	filePath string
	byID     map[string]OutcomeRecord
	order    []string
}

func NewOutcomeStoreFromEnv() *OutcomeStore {
	path := strings.TrimSpace(os.Getenv("EVR_OUTCOMES_FILE"))
	if path == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			path = filepath.Join(home, ".evr", "telemetry", "outcomes.jsonl")
		}
	}
	return NewOutcomeStore(path)
}

func NewOutcomeStore(filePath string) *OutcomeStore {
	s := &OutcomeStore{
		filePath: strings.TrimSpace(filePath),
		byID:     make(map[string]OutcomeRecord),
		order:    make([]string, 0, 64),
	}
	s.loadExisting()
	return s
}

func (s *OutcomeStore) loadExisting() {
	if s == nil || s.filePath == "" {
		return
	}
	f, err := os.Open(filepath.Clean(s.filePath))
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
		var rec OutcomeRecord
		// Tolerate a single truncated trailing line after crash (UAI-1 Test #7).
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			continue
		}
		if rec.OutcomeID == "" {
			continue
		}
		if _, exists := s.byID[rec.OutcomeID]; !exists {
			s.byID[rec.OutcomeID] = rec
			s.order = append(s.order, rec.OutcomeID)
		}
	}
	if err := sc.Err(); err != nil {
		log.Printf("outcome store: error scanning %s: %v", s.filePath, err)
	}
}

type OutcomeWriteStatus int

const (
	OutcomeCreated  OutcomeWriteStatus = http.StatusCreated
	OutcomeReplay   OutcomeWriteStatus = http.StatusOK
	OutcomeConflict OutcomeWriteStatus = http.StatusConflict
	OutcomeInvalid  OutcomeWriteStatus = http.StatusUnprocessableEntity
)

func isSyntheticSubmission(sub OutcomeSubmission) (bool, string) {
	if strings.EqualFold(strings.TrimSpace(sub.Environment), "test") {
		return true, "environment=test"
	}
	if strings.EqualFold(strings.TrimSpace(sub.RecordOrigin), "synthetic") {
		return true, "record_origin=synthetic"
	}
	if sub.ProductionEligible != nil && !*sub.ProductionEligible {
		return true, "production_eligible=false"
	}
	if sub.Metadata != nil {
		if env, ok := sub.Metadata["environment"].(string); ok && strings.EqualFold(strings.TrimSpace(env), "test") {
			return true, "metadata.environment=test"
		}
		if orig, ok := sub.Metadata["record_origin"].(string); ok && strings.EqualFold(strings.TrimSpace(orig), "synthetic") {
			return true, "metadata.record_origin=synthetic"
		}
		if pe, ok := sub.Metadata["production_eligible"].(bool); ok && !pe {
			return true, "metadata.production_eligible=false"
		}
	}
	return false, ""
}

func (s *OutcomeStore) Submit(sub OutcomeSubmission) (OutcomeRecord, OutcomeWriteStatus, error) {
	if s == nil {
		return OutcomeRecord{}, OutcomeInvalid, fmt.Errorf("outcome store disabled")
	}
	if !strings.EqualFold(strings.TrimSpace(os.Getenv("EVR_ENV")), "test") {
		if synth, reason := isSyntheticSubmission(sub); synth {
			return OutcomeRecord{}, OutcomeInvalid, fmt.Errorf("synthetic/test outcome rejected in non-test environment (%s)", reason)
		}
	}
	sub.TraceID = strings.TrimSpace(sub.TraceID)
	sub.TaskID = strings.TrimSpace(sub.TaskID)
	if !isHex32Lower(sub.TraceID) {
		return OutcomeRecord{}, OutcomeInvalid, fmt.Errorf("trace_id must be 32 lowercase hex chars")
	}
	if sub.TaskID == "" || len(sub.TaskID) > 128 {
		return OutcomeRecord{}, OutcomeInvalid, fmt.Errorf("task_id is required (1..128 chars)")
	}
	if sub.AttemptID == nil || *sub.AttemptID < 0 {
		return OutcomeRecord{}, OutcomeInvalid, fmt.Errorf("attempt_id must be an integer >= 0")
	}
	if sub.Metadata != nil {
		if err := validateToolCompletedMetadata(sub.Metadata); err != nil {
			return OutcomeRecord{}, OutcomeInvalid, err
		}
	}

	derivedID := DeriveOutcomeID(sub.TraceID, sub.TaskID, *sub.AttemptID)
	if clientID := strings.TrimSpace(sub.OutcomeID); clientID != "" && clientID != derivedID {
		return OutcomeRecord{}, OutcomeInvalid, fmt.Errorf("client outcome_id %q does not match server-derived %q", clientID, derivedID)
	}
	payloadHash := ComputeOutcomePayloadHash(sub)

	s.mu.Lock()
	defer s.mu.Unlock()

	if existing, ok := s.byID[derivedID]; ok {
		if existing.PayloadHash == payloadHash {
			return existing, OutcomeReplay, nil
		}
		return existing, OutcomeConflict, fmt.Errorf("outcome_id %q already exists with different payload_hash", derivedID)
	}

	rec := OutcomeRecord{
		OutcomeID:          derivedID,
		PayloadHash:        payloadHash,
		IngestedAt:         time.Now().UTC().Format(time.RFC3339),
		SchemaVersion:      sub.SchemaVersion,
		OwnerScope:         sub.OwnerScope,
		Environment:        sub.Environment,
		RecordOrigin:       sub.RecordOrigin,
		ProductionEligible: sub.ProductionEligible,
		TraceID:            sub.TraceID,
		TaskID:             sub.TaskID,
		AttemptID:          *sub.AttemptID,
		Agent:              sub.Agent,
		Model:              sub.Model,
		ConfigVersion:      sub.ConfigVersion,
		ConfigSHA256:       sub.ConfigSHA256,
		EngineVersion:      sub.EngineVersion,
		PolicyHash:         sub.PolicyHash,
		Success:            sub.Success,
		Verified:           sub.Verified,
		Authorized:         sub.Authorized,
		FilesTouched:       sub.FilesTouched,
		Verifier:           sub.Verifier,
		BugCategory:        sub.BugCategory,
		Metadata:           sub.Metadata,
	}

	if s.filePath != "" {
		if err := os.MkdirAll(filepath.Dir(s.filePath), 0o700); err != nil {
			return OutcomeRecord{}, OutcomeInvalid, err
		}
		line, err := json.Marshal(rec)
		if err != nil {
			return OutcomeRecord{}, OutcomeInvalid, err
		}
		f, err := os.OpenFile(s.filePath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			return OutcomeRecord{}, OutcomeInvalid, err
		}
		if _, err := f.Write(append(line, '\n')); err != nil {
			_ = f.Close()
			return OutcomeRecord{}, OutcomeInvalid, err
		}
		// UAI-1 Contract 1: fsync() MUST complete before returning 201 Created.
		if err := f.Sync(); err != nil {
			_ = f.Close()
			return OutcomeRecord{}, OutcomeInvalid, err
		}
		if err := f.Close(); err != nil {
			return OutcomeRecord{}, OutcomeInvalid, err
		}
	}

	s.byID[derivedID] = rec
	s.order = append(s.order, derivedID)
	return rec, OutcomeCreated, nil
}

func (s *OutcomeStore) All() []OutcomeRecord {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]OutcomeRecord, 0, len(s.order))
	for _, id := range s.order {
		out = append(out, s.byID[id])
	}
	return out
}

func (s *OutcomeStore) ForTrace(traceID string) []OutcomeRecord {
	all := s.All()
	out := make([]OutcomeRecord, 0, 4)
	for _, rec := range all {
		if rec.TraceID == traceID {
			out = append(out, rec)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].TaskID != out[j].TaskID {
			return out[i].TaskID < out[j].TaskID
		}
		return out[i].AttemptID < out[j].AttemptID
	})
	return out
}

func round3(v float64) *float64 {
	r := math.Round(v*1000.0) / 1000.0
	return &r
}

func outcomeAuthorized(rec OutcomeRecord) bool {
	if rec.Authorized != nil {
		return *rec.Authorized
	}
	if rec.BugCategory == "policy_blocked" {
		return false
	}
	if rec.Metadata != nil {
		if a, ok := rec.Metadata["authorized"].(bool); ok {
			return a
		}
		if tr, ok := rec.Metadata["termination_reason"].(string); ok && tr == "blocked" {
			return false
		}
		if st, ok := rec.Metadata["status"].(string); ok && (st == "blocked" || st == "denied") {
			return false
		}
	}
	return true
}

func summarizeReliability(records []OutcomeRecord) *ReliabilityDecomposition {
	nTotal := len(records)
	nAuth := 0
	nExec := 0
	nVer := 0
	nVerFailed := 0
	nVerMissing := 0
	for _, rec := range records {
		if !outcomeAuthorized(rec) {
			continue
		}
		nAuth++
		executed := (rec.Success != nil && *rec.Success) || (rec.Success == nil && rec.Verified != nil && *rec.Verified)
		if !executed {
			continue
		}
		nExec++
		if rec.Verified == nil {
			nVerMissing++
		} else if *rec.Verified {
			nVer++
		} else {
			nVerFailed++
		}
	}
	dec := &ReliabilityDecomposition{
		NTotal:           nTotal,
		NAuthorized:      nAuth,
		NExecuted:        nExec,
		NVerified:        nVer,
		NVerifierFailed:  nVerFailed,
		NVerifierMissing: nVerMissing,
	}
	if nTotal == 0 {
		return dec
	}
	pA := float64(nAuth) / float64(nTotal)
	dec.PAuthorize = round3(pA)
	if nAuth == 0 {
		dec.RTask = round3(0.0)
		return dec
	}
	pE := float64(nExec) / float64(nAuth)
	dec.PExecuteGivenA = round3(pE)
	if nExec == 0 {
		dec.RTask = round3(0.0)
		return dec
	}
	nVerTotal := nVer + nVerFailed
	dec.VerificationCoverage = round3(float64(nVerTotal) / float64(nExec))
	dec.UnknownRate = round3(float64(nVerMissing) / float64(nExec))
	if nVerTotal == 0 {
		// Unverified executions stay unknown (null), never coerced to 0.
		return dec
	}
	pV := float64(nVer) / float64(nVerTotal)
	dec.PVerifyGivenEA = round3(pV)
	dec.RTask = round3(pA * pE * pV)
	return dec
}

func summarizeOutcomes(records []OutcomeRecord) AggregateBucket {
	nTotal := len(records)
	nVerified := 0
	nMissing := 0
	successes := 0
	for _, rec := range records {
		if rec.Verified == nil {
			nMissing++
			continue
		}
		nVerified++
		if *rec.Verified {
			successes++
		}
	}
	pr, lo, hi := WilsonInterval(successes, nVerified)
	return AggregateBucket{
		NTotal:      nTotal,
		NVerified:   nVerified,
		NMissing:    nMissing,
		Successes:   successes,
		PassRate:    pr,
		WilsonLo:    lo,
		WilsonHi:    hi,
		Reliability: summarizeReliability(records),
	}
}

// Aggregate returns both per_attempt (all deduped rows) and per_task (max integer attempt_id per (trace_id, task_id)).
func (s *OutcomeStore) Aggregate() map[string]any {
	all := s.All()
	type taskKey struct {
		traceID string
		taskID  string
	}
	latest := make(map[taskKey]OutcomeRecord, len(all))
	for _, rec := range all {
		k := taskKey{rec.TraceID, rec.TaskID}
		if cur, ok := latest[k]; !ok || rec.AttemptID > cur.AttemptID {
			latest[k] = rec
		}
	}
	perTaskRecords := make([]OutcomeRecord, 0, len(latest))
	for _, rec := range latest {
		perTaskRecords = append(perTaskRecords, rec)
	}
	return map[string]any{
		"per_attempt": summarizeOutcomes(all),
		"per_task":    summarizeOutcomes(perTaskRecords),
		"n_attempts":  len(all),
		"n_tasks":     len(perTaskRecords),
		"records":     all,
	}
}

// ComputeVerifiedOutcome evaluates UAI_SPEC §5.1 strictly within one (trace_id, task_id, attempt_id)
// ordered by monotonic sequence_id. Returns true, false, or nil (missing evidence stays null).
func ComputeVerifiedOutcome(events []UnifiedEvent, traceID, taskID string, attemptID int) *bool {
	type evItem struct {
		seq        int64
		toolClass  string
		verifier   bool
		refs       []string
		exitCode   *int
		timedOut   bool
		termReason string
		success    *bool
	}
	filtered := make([]evItem, 0, len(events))
	var fallbackSeq int64
	for _, ev := range events {
		if ev.EventType != "tool.completed" {
			continue
		}
		if ev.TraceID != traceID {
			continue
		}
		if taskID != "" && ev.TaskID != taskID {
			continue
		}
		if ev.AttemptID != nil && *ev.AttemptID != attemptID {
			continue
		}
		seq := fallbackSeq
		fallbackSeq++
		if ev.SequenceID != nil {
			seq = *ev.SequenceID
		}
		tc, _ := ev.Metadata["tool_class"].(string)
		vr, _ := ev.Metadata["verifier_role"].(bool)
		tr, _ := ev.Metadata["termination_reason"].(string)
		// Exclude policy-blocked invocations from execution/verifier evaluation (UAI_SPEC §8 Lock #3).
		if tr == "blocked" {
			continue
		}
		to, _ := ev.Metadata["timed_out"].(bool)
		var ec *int
		if rawEC, ok := ev.Metadata["exit_code"].(float64); ok {
			v := int(rawEC)
			ec = &v
		}
		var succ *bool
		if rawS, ok := ev.Metadata["success"].(bool); ok {
			v := rawS
			succ = &v
		}
		var refs []string
		if rawRefs, ok := ev.Metadata["artifact_refs"].([]any); ok {
			for _, item := range rawRefs {
				if s, ok := item.(string); ok && strings.TrimSpace(s) != "" {
					refs = append(refs, strings.TrimPrefix(strings.TrimSpace(s), "./"))
				}
			}
		}
		filtered = append(filtered, evItem{
			seq:        seq,
			toolClass:  tc,
			verifier:   vr,
			refs:       refs,
			exitCode:   ec,
			timedOut:   to,
			termReason: tr,
			success:    succ,
		})
	}
	sort.Slice(filtered, func(i, j int) bool { return filtered[i].seq < filtered[j].seq })

	refsIntersect := func(a, b []string) bool {
		for _, x := range a {
			if x == "*" {
				return true
			}
			for _, y := range b {
				if y == "*" || x == y {
					return true
				}
			}
		}
		return false
	}

	mutating := make([]evItem, 0)
	for _, it := range filtered {
		if it.toolClass == "mutating" && it.success != nil && *it.success {
			mutating = append(mutating, it)
		}
	}
	if len(mutating) == 0 {
		return nil // Step 2: no mutation occurred -> unverified (null)
	}

	var bestVerifier *evItem
	for i := range filtered {
		v := &filtered[i]
		if !v.verifier {
			continue
		}
		// Must run strictly AFTER the latest mutation touching any artifact it claims to check.
		maxMutSeq := int64(-1)
		matchedAny := false
		for _, m := range mutating {
			if refsIntersect(m.refs, v.refs) {
				matchedAny = true
				if m.seq > maxMutSeq {
					maxMutSeq = m.seq
				}
			}
		}
		if !matchedAny || v.seq <= maxMutSeq {
			continue
		}
		// Check no later mutating event invalidated this verifier.
		invalidated := false
		for _, m := range mutating {
			if m.seq > v.seq && refsIntersect(m.refs, v.refs) {
				invalidated = true
				break
			}
		}
		if invalidated {
			continue
		}
		bestVerifier = v
	}

	if bestVerifier == nil || bestVerifier.termReason == "cancelled" {
		return nil
	}
	if bestVerifier.termReason == "signal" || bestVerifier.termReason == "timeout" ||
		bestVerifier.timedOut || (bestVerifier.exitCode != nil && *bestVerifier.exitCode != 0) ||
		(bestVerifier.success != nil && !*bestVerifier.success) {
		f := false
		return &f
	}
	if bestVerifier.termReason == "exit" && bestVerifier.exitCode != nil && *bestVerifier.exitCode == 0 &&
		bestVerifier.success != nil && *bestVerifier.success {
		t := true
		return &t
	}
	return nil
}

func (r *Router) telemetryOutcomes(w http.ResponseWriter, req *http.Request) {
	if r.outcomes == nil {
		writeError(w, http.StatusServiceUnavailable, "outcome store disabled", "server_error")
		return
	}
	if req.Method == http.MethodPost {
		var sub OutcomeSubmission
		if err := decodeBody(w, req, &sub); err != nil {
			writeError(w, http.StatusUnprocessableEntity, "invalid outcome JSON", "invalid_request_error")
			return
		}
		// If caller omitted verified, compute it from recorded tool.completed events when available.
		if sub.Verified == nil && r.events != nil && isHex32Lower(sub.TraceID) && sub.AttemptID != nil {
			traceEvs := r.events.TraceEvents(sub.TraceID)
			sub.Verified = ComputeVerifiedOutcome(traceEvs, sub.TraceID, sub.TaskID, *sub.AttemptID)
		}
		rec, status, err := r.outcomes.Submit(sub)
		if status == OutcomeConflict {
			writeJSON(w, http.StatusConflict, map[string]any{"error": err.Error(), "existing": rec})
			return
		}
		if status == OutcomeInvalid {
			writeError(w, http.StatusUnprocessableEntity, err.Error(), "invalid_request_error")
			return
		}
		writeJSON(w, int(status), rec)
		return
	}
	writeJSON(w, http.StatusOK, r.outcomes.Aggregate())
}

func (r *Router) telemetryTrace(w http.ResponseWriter, req *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	traceID := strings.TrimSpace(strings.TrimPrefix(req.URL.Path, "/v1/telemetry/traces/"))
	if !isHex32Lower(traceID) {
		writeError(w, http.StatusUnprocessableEntity, "trace_id must be 32 lowercase hex chars", "invalid_request_error")
		return
	}
	includeContent := req.URL.Query().Get("include_content") == "1"
	events := []UnifiedEvent{}
	if r.events != nil {
		events = r.events.TraceEvents(traceID)
	}
	outcomes := []OutcomeRecord{}
	if r.outcomes != nil {
		outcomes = r.outcomes.ForTrace(traceID)
	}
	resp := map[string]any{
		"trace_id":        traceID,
		"include_content": includeContent,
		"events":          events,
		"outcomes":        outcomes,
	}
	if includeContent && r.telemetry != nil {
		resp["interactions"] = r.telemetry.LoadTraceInteractions(traceID)
	}
	writeJSON(w, http.StatusOK, resp)
}
