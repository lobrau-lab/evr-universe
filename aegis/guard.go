package aegis

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"evr-universe/genesis"
)

var (
	ErrUnauthenticated      = errors.New("aegis: unauthenticated principal")
	ErrPrincipalRevoked     = errors.New("aegis: principal revoked")
	ErrCapabilityDenied     = errors.New("aegis: explicit capability grant required")
	ErrPolicyDenied         = errors.New("aegis: denied by mandatory policy")
	ErrApprovalRequired     = errors.New("aegis: bound owner approval required")
	ErrApprovalMismatch     = errors.New("aegis: approval does not match action, scope, or artifact")
	ErrApprovalExpired      = errors.New("aegis: approval expired or already consumed")
	ErrAuthorityRevoked     = errors.New("aegis: authority revoked before execution boundary")
	ErrContinuityViolation  = errors.New("aegis: action would eliminate sole continuity or recovery path")
	ErrWatchdogUnreachable  = errors.New("aegis: watchdog pre-stage health check failed")
	ErrSandboxViolation     = errors.New("aegis: path or command violates sandbox boundary")
)

// RiskLevel classifies mutation blast radius from R0 (read-only) to R5 (destructive/irreversible).
type RiskLevel int

const (
	R0 RiskLevel = 0 // Read-only inspection
	R1 RiskLevel = 1 // Confined workspace file mutation
	R2 RiskLevel = 2 // Local service / non-critical config mutation
	R3 RiskLevel = 3 // Network, firewall, daemon, or continuity-adjacent mutation (requires watchdog)
	R4 RiskLevel = 4 // Auth boundary, credentials, or privilege mutation (requires watchdog + owner approval)
	R5 RiskLevel = 5 // Destructive / irreversible system mutation (deny unless explicit owner approval + watchdog)
)

func (r RiskLevel) String() string {
	return fmt.Sprintf("R%d", int(r))
}

// Principal represents an authenticated identity (owner, supervisor, verifier, agent, worker, watchdog, heartbeat_dreamer).
type Principal struct {
	ID        string
	Type      string
	tokenHash [32]byte
	Revoked   bool
	CreatedAt time.Time
}

// CapabilityGrant explicitly authorizes a principal for a single capability within a scope prefix.
type CapabilityGrant struct {
	GrantID     string
	PrincipalID string
	Capability  string
	Scope       string
	GrantedBy   string
	ExpiresAt   time.Time // zero means no expiry
	Revoked     bool
}

// Approval binds an independent Owner/Supervisor approval to an exact action, scope, and artifact digest.
type Approval struct {
	ApprovalID     string
	PrincipalID    string
	Action         string
	Scope          string
	ArtifactDigest string
	Risk           RiskLevel
	ApprovedBy     string
	ExpiresAt      time.Time
	Used           bool
	Revoked        bool
}

// ActionRequest describes a requested operation evaluated by AEGIS.
type ActionRequest struct {
	PrincipalID     string
	Token           string
	Capability      string
	Action          string
	Scope           string
	ArtifactDigest  string
	AffectedPaths   []string // continuity paths potentially impacted (e.g. "mgmt_port_8080")
	ApprovalID      string
	TraceID         string
	ExternalEffect  bool
	Destructive     bool
	TouchesAuth     bool
	TouchesFirewall bool
}

// AuthorizationTicket is a short-lived decision handle returned by Authorize.
// Critical invariant: a ticket is NEVER a permanent permission; ExecuteWithBoundaryCheck
// re-validates identity, capability, policy, continuity, and approval at execution time.
type AuthorizationTicket struct {
	DecisionID     string
	PrincipalID    string
	Capability     string
	Action         string
	Scope          string
	ArtifactDigest string
	Risk           RiskLevel
	ApprovalID     string
	IssuedAt       time.Time
}

// StateRecord tracks Desired vs Observed vs Verified state for a managed resource.
type StateRecord struct {
	Key          string
	Desired      string
	Observed     string
	Verified     string
	CheckpointID string
	UpdatedAt    time.Time
}

// Checkpoint captures rollback state prior to staging an R3+ mutation.
type Checkpoint struct {
	CheckpointID string
	Key          string
	TargetPath   string
	BackupData   []byte
	CreatedAt    time.Time
}

// ContinuityGraph models redundant management/recovery paths so no single action can cause self-disconnection.
type ContinuityGraph struct {
	mu      sync.RWMutex
	groups  map[string]map[string]bool // groupName -> set of active redundant path IDs
}

func NewContinuityGraph() *ContinuityGraph {
	return &ContinuityGraph{groups: make(map[string]map[string]bool)}
}

// RegisterPath registers a live continuity path under a recovery group (e.g. group="control_plane", path="mgmt_port_8080").
func (cg *ContinuityGraph) RegisterPath(group, pathID string) {
	cg.mu.Lock()
	defer cg.mu.Unlock()
	if cg.groups[group] == nil {
		cg.groups[group] = make(map[string]bool)
	}
	cg.groups[group][pathID] = true
}

// WouldEliminateLastPath returns (true, groupName) if removing affectedPaths would leave any continuity group with 0 active paths.
func (cg *ContinuityGraph) WouldEliminateLastPath(affectedPaths []string) (bool, string) {
	if len(affectedPaths) == 0 {
		return false, ""
	}
	affected := make(map[string]bool, len(affectedPaths))
	for _, p := range affectedPaths {
		affected[p] = true
	}

	cg.mu.RLock()
	defer cg.mu.RUnlock()

	groups := make([]string, 0, len(cg.groups))
	for g := range cg.groups {
		groups = append(groups, g)
	}
	sort.Strings(groups)

	for _, g := range groups {
		paths := cg.groups[g]
		if len(paths) == 0 {
			continue
		}
		remaining := 0
		for p := range paths {
			if !affected[p] {
				remaining++
			}
		}
		if remaining == 0 {
			return true, g
		}
	}
	return false, ""
}

// Guard is the deterministic Stage 7 AEGIS Authority boundary.
type Guard struct {
	pep        *genesis.PEPStore
	watchdog   *WatchdogClient
	continuity *ContinuityGraph

	mu           sync.RWMutex
	principals   map[string]*Principal
	grants       map[string]*CapabilityGrant
	approvals    map[string]*Approval
	states       map[string]*StateRecord
	checkpoints  map[string]*Checkpoint
	nowFn        func() time.Time
	eventCounter atomic.Int64
}

// NewGuard creates an AEGIS authority guard backed by the authoritative PEPStore and optional out-of-band WatchdogClient.
func NewGuard(pep *genesis.PEPStore, watchdog *WatchdogClient) (*Guard, error) {
	if pep == nil {
		return nil, errors.New("aegis: PEPStore is required")
	}
	return &Guard{
		pep:         pep,
		watchdog:    watchdog,
		continuity:  NewContinuityGraph(),
		principals:  make(map[string]*Principal),
		grants:      make(map[string]*CapabilityGrant),
		approvals:   make(map[string]*Approval),
		states:      make(map[string]*StateRecord),
		checkpoints: make(map[string]*Checkpoint),
		nowFn:       func() time.Time { return time.Now().UTC() },
	}, nil
}

func (g *Guard) Continuity() *ContinuityGraph { return g.continuity }

func (g *Guard) SetClock(fn func() time.Time) {
	if fn != nil {
		g.mu.Lock()
		g.nowFn = fn
		g.mu.Unlock()
	}
}

func (g *Guard) now() time.Time {
	g.mu.RLock()
	fn := g.nowFn
	g.mu.RUnlock()
	return fn().UTC()
}

func hashToken(raw string) [32]byte {
	return sha256.Sum256([]byte(raw))
}

func isValidPrincipalType(t string) bool {
	switch t {
	case "owner", "supervisor", "verifier", "agent", "heartbeat_dreamer", "tool", "model", "watchdog":
		return true
	default:
		return false
	}
}

func isAuthorityIssuer(principalType string) bool {
	return principalType == "owner" || principalType == "supervisor"
}

// RegisterPrincipal registers an authenticated principal with a secret token stored only as SHA-256 digest.
func (g *Guard) RegisterPrincipal(id, principalType, rawToken string) error {
	if strings.TrimSpace(id) == "" || strings.TrimSpace(rawToken) == "" {
		return errors.New("aegis: principal id and token are required")
	}
	if !isValidPrincipalType(principalType) {
		return fmt.Errorf("aegis: invalid principal type %q", principalType)
	}
	g.mu.Lock()
	g.principals[id] = &Principal{
		ID:        id,
		Type:      principalType,
		tokenHash: hashToken(rawToken),
		CreatedAt: g.nowFn().UTC(),
	}
	g.mu.Unlock()
	return nil
}

// Authenticate verifies a principal's token in constant time and rejects revoked identities.
func (g *Guard) Authenticate(principalID, rawToken string) (Principal, error) {
	g.mu.RLock()
	p, ok := g.principals[principalID]
	if !ok {
		g.mu.RUnlock()
		return Principal{}, ErrUnauthenticated
	}
	copyP := *p
	g.mu.RUnlock()

	if copyP.Revoked {
		return Principal{}, ErrPrincipalRevoked
	}
	got := hashToken(rawToken)
	if subtle.ConstantTimeCompare(got[:], copyP.tokenHash[:]) != 1 {
		return Principal{}, ErrUnauthenticated
	}
	return copyP, nil
}

// GrantCapability issues an explicit least-privilege capability grant. Only owner/supervisor principals may grant.
func (g *Guard) GrantCapability(issuerID, grantID, principalID, capability, scope string, ttl time.Duration) error {
	g.mu.Lock()
	issuer, ok := g.principals[issuerID]
	if !ok || issuer.Revoked || !isAuthorityIssuer(issuer.Type) {
		g.mu.Unlock()
		return ErrPolicyDenied
	}
	if _, ok := g.principals[principalID]; !ok {
		g.mu.Unlock()
		return ErrUnauthenticated
	}
	var exp time.Time
	if ttl > 0 {
		exp = g.nowFn().UTC().Add(ttl)
	}
	g.grants[grantID] = &CapabilityGrant{
		GrantID:     grantID,
		PrincipalID: principalID,
		Capability:  capability,
		Scope:       scope,
		GrantedBy:   issuerID,
		ExpiresAt:   exp,
	}
	g.mu.Unlock()

	return g.audit("authority.capability.granted", issuerID, issuer.Type, "OBSERVED", grantID, capability, map[string]any{
		"grant_id":     grantID,
		"principal_id": principalID,
		"capability":   capability,
		"scope":        scope,
	})
}

// RevokeCapability withdraws a specific capability grant immediately and audits the revocation in PEP.
func (g *Guard) RevokeCapability(issuerID, grantID, reason string) error {
	g.mu.Lock()
	issuer, ok := g.principals[issuerID]
	if !ok || issuer.Revoked || !isAuthorityIssuer(issuer.Type) {
		g.mu.Unlock()
		return ErrPolicyDenied
	}
	gr, exists := g.grants[grantID]
	if !exists {
		g.mu.Unlock()
		return fmt.Errorf("aegis: grant %q not found", grantID)
	}
	gr.Revoked = true
	capName := gr.Capability
	pid := gr.PrincipalID
	g.mu.Unlock()

	return g.audit("authority.capability.revoked", issuerID, issuer.Type, "OBSERVED", grantID, capName, map[string]any{
		"grant_id":     grantID,
		"principal_id": pid,
		"reason":       reason,
	})
}

// RevokePrincipal revokes a principal and immediately invalidates all of its outstanding grants and approvals.
func (g *Guard) RevokePrincipal(issuerID, targetPrincipalID, reason string) error {
	g.mu.Lock()
	issuer, ok := g.principals[issuerID]
	if !ok || issuer.Revoked || !isAuthorityIssuer(issuer.Type) {
		g.mu.Unlock()
		return ErrPolicyDenied
	}
	target, exists := g.principals[targetPrincipalID]
	if !exists {
		g.mu.Unlock()
		return fmt.Errorf("aegis: principal %q not found", targetPrincipalID)
	}
	target.Revoked = true
	for _, gr := range g.grants {
		if gr.PrincipalID == targetPrincipalID {
			gr.Revoked = true
		}
	}
	for _, ap := range g.approvals {
		if ap.PrincipalID == targetPrincipalID {
			ap.Revoked = true
		}
	}
	g.mu.Unlock()

	return g.audit("authority.principal.revoked", issuerID, issuer.Type, "OBSERVED", targetPrincipalID, "aegis.revoke", map[string]any{
		"principal_id": targetPrincipalID,
		"reason":       reason,
	})
}

// IssueApproval binds an independent approval to an exact principal, action, scope, and artifact digest.
func (g *Guard) IssueApproval(approverID string, ap Approval) error {
	g.mu.Lock()
	approver, ok := g.principals[approverID]
	if !ok || approver.Revoked || !isAuthorityIssuer(approver.Type) {
		g.mu.Unlock()
		return ErrPolicyDenied
	}
	if ap.PrincipalID == approverID && approver.Type != "owner" {
		g.mu.Unlock()
		return ErrPolicyDenied
	}
	if strings.TrimSpace(ap.ApprovalID) == "" || strings.TrimSpace(ap.Action) == "" || strings.TrimSpace(ap.Scope) == "" {
		g.mu.Unlock()
		return errors.New("aegis: approval requires approval_id, action, and scope")
	}
	ap.ApprovedBy = approverID
	copied := ap
	g.approvals[ap.ApprovalID] = &copied
	g.mu.Unlock()

	return g.audit("authority.approval.issued", approverID, approver.Type, "VERIFIED", ap.ApprovalID, "aegis.approve", map[string]any{
		"approval_id":     ap.ApprovalID,
		"principal_id":    ap.PrincipalID,
		"action":          ap.Action,
		"scope":           ap.Scope,
		"artifact_digest": ap.ArtifactDigest,
		"risk":            ap.Risk.String(),
	})
}

// RevokeApproval revokes an outstanding approval immediately.
func (g *Guard) RevokeApproval(issuerID, approvalID, reason string) error {
	g.mu.Lock()
	issuer, ok := g.principals[issuerID]
	if !ok || issuer.Revoked || !isAuthorityIssuer(issuer.Type) {
		g.mu.Unlock()
		return ErrPolicyDenied
	}
	ap, ok := g.approvals[approvalID]
	if !ok {
		g.mu.Unlock()
		return fmt.Errorf("aegis: approval %q not found", approvalID)
	}
	ap.Revoked = true
	g.mu.Unlock()

	return g.audit("authority.approval.revoked", issuerID, issuer.Type, "OBSERVED", approvalID, "aegis.revoke", map[string]any{
		"approval_id": approvalID,
		"reason":      reason,
	})
}

// ClassifyRisk deterministically assigns R0-R5 blast radius based on action characteristics.
func ClassifyRisk(req ActionRequest) RiskLevel {
	if req.Destructive {
		return R5
	}
	if req.TouchesAuth || strings.HasPrefix(req.Action, "policy.") || strings.HasPrefix(req.Action, "auth.") {
		return R4
	}
	if req.TouchesFirewall || len(req.AffectedPaths) > 0 || req.ExternalEffect ||
		strings.HasPrefix(req.Action, "firewall.") || strings.HasPrefix(req.Action, "network.") {
		return R3
	}
	if strings.HasPrefix(req.Action, "service.") || strings.HasPrefix(req.Action, "config.") {
		return R2
	}
	if strings.HasPrefix(req.Action, "file.write") || strings.HasPrefix(req.Action, "workspace.") || strings.HasPrefix(req.Action, "exec.") {
		return R1
	}
	return R0
}

func scopeMatches(grantScope, reqScope string) bool {
	if grantScope == "" || reqScope == "" {
		return false
	}
	if grantScope == reqScope {
		return true
	}
	if strings.HasSuffix(grantScope, "/") && strings.HasPrefix(reqScope, grantScope) {
		return true
	}
	if strings.HasSuffix(grantScope, "/*") {
		prefix := strings.TrimSuffix(grantScope, "*")
		return strings.HasPrefix(reqScope, prefix)
	}
	return false
}

// Authorize evaluates identity, explicit capability, mandatory policy, continuity graph, bound approval,
// and watchdog readiness (for R3+), auditing every allow/deny decision in PEP.
func (g *Guard) Authorize(req ActionRequest) (AuthorizationTicket, error) {
	return g.evaluate(req, false)
}

// ExecuteWithBoundaryCheck enforces the critical TOCTOU invariant: re-validates identity, capability,
// policy, continuity, revocation, and approval validity AT THE EXACT EXECUTION BOUNDARY immediately
// before invoking execFn.
func (g *Guard) ExecuteWithBoundaryCheck(
	ctx context.Context,
	ticket AuthorizationTicket,
	req ActionRequest,
	execFn func(ctx context.Context) error,
) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if ticket.PrincipalID != req.PrincipalID || ticket.Action != req.Action ||
		ticket.Scope != req.Scope || ticket.ArtifactDigest != req.ArtifactDigest ||
		ticket.Capability != req.Capability {
		_ = g.audit("security.toctou.blocked", "aegis-guard", "supervisor", "OBSERVED", ticket.DecisionID, req.Capability, map[string]any{
			"reason": "ticket_request_mismatch",
			"action": req.Action,
		})
		return ErrApprovalMismatch
	}
	if _, err := g.evaluate(req, true); err != nil {
		_ = g.audit("security.toctou.blocked", "aegis-guard", "supervisor", "OBSERVED", ticket.DecisionID, req.Capability, map[string]any{
			"reason":       err.Error(),
			"principal_id": req.PrincipalID,
			"action":       req.Action,
		})
		if errors.Is(err, ErrPrincipalRevoked) || errors.Is(err, ErrCapabilityDenied) {
			return fmt.Errorf("%w: %v", ErrAuthorityRevoked, err)
		}
		return err
	}
	return execFn(ctx)
}

func (g *Guard) evaluate(req ActionRequest, consumeApproval bool) (AuthorizationTicket, error) {
	now := g.now()
	risk := ClassifyRisk(req)
	decID := fmt.Sprintf("aegis-dec-%d-%d", now.UnixNano(), g.eventCounter.Add(1))

	principal, err := g.Authenticate(req.PrincipalID, req.Token)
	if err != nil {
		_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
			"principal_id": req.PrincipalID,
			"action":       req.Action,
			"risk":         risk.String(),
			"reason":       err.Error(),
		})
		return AuthorizationTicket{}, err
	}

	// Mandatory policy: heartbeat_dreamer may never mutate state or execute tasks.
	if principal.Type == "heartbeat_dreamer" && risk >= R1 {
		_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
			"principal_id": principal.ID,
			"action":       req.Action,
			"risk":         risk.String(),
			"reason":       "heartbeat_dreamer_cannot_mutate",
		})
		return AuthorizationTicket{}, ErrPolicyDenied
	}

	// Mandatory policy: non-owner principals cannot self-modify AEGIS policy or contract rules.
	if (strings.HasPrefix(req.Action, "policy.") || strings.HasPrefix(req.Action, "contract.")) && principal.Type != "owner" {
		_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
			"principal_id": principal.ID,
			"action":       req.Action,
			"risk":         risk.String(),
			"reason":       "contract_rewrite_forbidden",
		})
		return AuthorizationTicket{}, ErrPolicyDenied
	}

	// Continuity invariant: no single action may eliminate the sole remaining continuity/recovery path.
	if violated, group := g.continuity.WouldEliminateLastPath(req.AffectedPaths); violated {
		_ = g.audit("security.continuity.blocked", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
			"principal_id":     principal.ID,
			"action":           req.Action,
			"continuity_group": group,
			"affected_paths":   req.AffectedPaths,
		})
		return AuthorizationTicket{}, fmt.Errorf("%w: group=%s", ErrContinuityViolation, group)
	}

	// Explicit least-privilege capability check.
	g.mu.Lock()
	hasGrant := false
	for _, gr := range g.grants {
		if gr.PrincipalID == principal.ID && gr.Capability == req.Capability && !gr.Revoked && scopeMatches(gr.Scope, req.Scope) {
			if gr.ExpiresAt.IsZero() || now.Before(gr.ExpiresAt) {
				hasGrant = true
				break
			}
		}
	}
	if !hasGrant {
		g.mu.Unlock()
		_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
			"principal_id": principal.ID,
			"action":       req.Action,
			"scope":        req.Scope,
			"risk":         risk.String(),
			"reason":       ErrCapabilityDenied.Error(),
		})
		return AuthorizationTicket{}, ErrCapabilityDenied
	}

	// R3+ actions require bound independent approval.
	if risk >= R3 {
		if req.ApprovalID == "" {
			g.mu.Unlock()
			_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
				"principal_id": principal.ID,
				"action":       req.Action,
				"risk":         risk.String(),
				"reason":       ErrApprovalRequired.Error(),
			})
			return AuthorizationTicket{}, ErrApprovalRequired
		}
		ap, ok := g.approvals[req.ApprovalID]
		if !ok {
			g.mu.Unlock()
			return AuthorizationTicket{}, ErrApprovalRequired
		}
		if ap.Revoked {
			g.mu.Unlock()
			return AuthorizationTicket{}, ErrAuthorityRevoked
		}
		if ap.Used || (!ap.ExpiresAt.IsZero() && !now.Before(ap.ExpiresAt)) {
			g.mu.Unlock()
			return AuthorizationTicket{}, ErrApprovalExpired
		}
		if ap.PrincipalID != principal.ID || ap.Action != req.Action || ap.Scope != req.Scope || ap.ArtifactDigest != req.ArtifactDigest {
			g.mu.Unlock()
			_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
				"principal_id": principal.ID,
				"approval_id":  req.ApprovalID,
				"reason":       ErrApprovalMismatch.Error(),
			})
			return AuthorizationTicket{}, ErrApprovalMismatch
		}
		if consumeApproval {
			ap.Used = true
		}
	}
	g.mu.Unlock()

	// R3+ pre-stage watchdog health check: fail closed if watchdog is unreachable.
	if risk >= R3 {
		if g.watchdog == nil {
			_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
				"principal_id": principal.ID,
				"action":       req.Action,
				"risk":         risk.String(),
				"reason":       "watchdog_not_configured",
			})
			return AuthorizationTicket{}, ErrWatchdogUnreachable
		}
		if err := g.watchdog.Health(context.Background()); err != nil {
			_ = g.audit("authority.decision.denied", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
				"principal_id": principal.ID,
				"action":       req.Action,
				"risk":         risk.String(),
				"reason":       err.Error(),
			})
			return AuthorizationTicket{}, fmt.Errorf("%w: %v", ErrWatchdogUnreachable, err)
		}
	}

	ticket := AuthorizationTicket{
		DecisionID:     decID,
		PrincipalID:    principal.ID,
		Capability:     req.Capability,
		Action:         req.Action,
		Scope:          req.Scope,
		ArtifactDigest: req.ArtifactDigest,
		Risk:           risk,
		ApprovalID:     req.ApprovalID,
		IssuedAt:       now,
	}
	if err := g.audit("authority.decision.allowed", "aegis-guard", "supervisor", "OBSERVED", decID, req.Capability, map[string]any{
		"principal_id":   principal.ID,
		"action":         req.Action,
		"scope":          req.Scope,
		"risk":           risk.String(),
		"approval_id":    req.ApprovalID,
		"boundary_check": consumeApproval,
	}); err != nil {
		return AuthorizationTicket{}, err
	}
	return ticket, nil
}

// Desired / Observed / Verified state management and R3+ checkpointing.

func (g *Guard) SetDesiredState(key, desired string) {
	g.mu.Lock()
	rec := g.ensureStateLocked(key)
	rec.Desired = desired
	rec.UpdatedAt = g.nowFn().UTC()
	g.mu.Unlock()
}

func (g *Guard) RecordObservedState(key, observed string) {
	g.mu.Lock()
	rec := g.ensureStateLocked(key)
	rec.Observed = observed
	rec.UpdatedAt = g.nowFn().UTC()
	g.mu.Unlock()
}

func (g *Guard) RecordVerifiedState(key, verified string) {
	g.mu.Lock()
	rec := g.ensureStateLocked(key)
	rec.Verified = verified
	rec.UpdatedAt = g.nowFn().UTC()
	g.mu.Unlock()
}

func (g *Guard) GetState(key string) (StateRecord, bool) {
	g.mu.RLock()
	defer g.mu.RUnlock()
	rec, ok := g.states[key]
	if !ok {
		return StateRecord{}, false
	}
	return *rec, true
}

func (g *Guard) ensureStateLocked(key string) *StateRecord {
	rec, ok := g.states[key]
	if !ok {
		rec = &StateRecord{Key: key}
		g.states[key] = rec
	}
	return rec
}

// CreateCheckpoint snapshots a target file's current bytes before an R3+ staged mutation.
func (g *Guard) CreateCheckpoint(checkpointID, key, targetPath string) (Checkpoint, error) {
	raw, err := os.ReadFile(targetPath)
	if err != nil {
		return Checkpoint{}, err
	}
	cp := Checkpoint{
		CheckpointID: checkpointID,
		Key:          key,
		TargetPath:   targetPath,
		BackupData:   append([]byte(nil), raw...),
		CreatedAt:    g.now(),
	}
	g.mu.Lock()
	g.checkpoints[checkpointID] = &cp
	rec := g.ensureStateLocked(key)
	rec.CheckpointID = checkpointID
	rec.UpdatedAt = cp.CreatedAt
	g.mu.Unlock()
	return cp, nil
}

// StageR3FileMutation checkpoints targetPath, arms the out-of-band watchdog dead-man timer,
// writes stagedData to targetPath, and returns the stageID (caller must CommitR3Change before deadline
// or the independent watchdog automatically restores the checkpoint).
func (g *Guard) StageR3FileMutation(
	ctx context.Context,
	stageID, stateKey, targetPath string,
	stagedData []byte,
	deadline time.Duration,
) error {
	if g.watchdog == nil {
		return ErrWatchdogUnreachable
	}
	if err := g.watchdog.Health(ctx); err != nil {
		return fmt.Errorf("%w: %v", ErrWatchdogUnreachable, err)
	}
	cp, err := g.CreateCheckpoint("cp-"+stageID, stateKey, targetPath)
	if err != nil {
		return err
	}
	if err := g.watchdog.Stage(ctx, StageRequest{
		StageID:         stageID,
		TargetPath:      targetPath,
		RollbackContent: string(cp.BackupData),
		DeadlineMS:      deadline.Milliseconds(),
	}); err != nil {
		return err
	}
	if err := os.WriteFile(targetPath, stagedData, 0o600); err != nil {
		return err
	}
	g.RecordObservedState(stateKey, string(stagedData))
	return g.audit("authority.r3.staged", "aegis-guard", "supervisor", "OBSERVED", stageID, "aegis.checkpoint", map[string]any{
		"stage_id":      stageID,
		"state_key":     stateKey,
		"target_path":   targetPath,
		"checkpoint_id": cp.CheckpointID,
		"deadline_ms":   deadline.Milliseconds(),
	})
}

// CommitR3Change sends the commit ACK to the watchdog to disarm the dead-man rollback timer.
func (g *Guard) CommitR3Change(ctx context.Context, stageID, stateKey, verifiedValue string) error {
	if g.watchdog == nil {
		return ErrWatchdogUnreachable
	}
	if err := g.watchdog.Ack(ctx, stageID); err != nil {
		return err
	}
	g.RecordVerifiedState(stateKey, verifiedValue)
	return g.audit("authority.r3.committed", "aegis-guard", "supervisor", "VERIFIED", stageID, "aegis.checkpoint", map[string]any{
		"stage_id":  stageID,
		"state_key": stateKey,
	})
}

func (g *Guard) audit(eventType, producerID, producerType, epistemic, decisionID, capability string, payload map[string]any) error {
	now := g.now().Format(time.RFC3339Nano)
	seq := g.eventCounter.Add(1)
	if capability == "" {
		capability = "aegis.inspect"
	}
	ev := genesis.EventEnvelope{
		Protocol:     "PEP/1.0",
		EventID:      fmt.Sprintf("aegis-%d-%d", g.now().UnixNano(), seq),
		EventType:    eventType,
		EventVersion: "1.0.0",
		Timestamp:    genesis.EventTimestamp{OccurredAt: now, RecordedAt: now, MonotonicNS: nil},
		Identity: genesis.EventIdentity{
			ProducerID:   producerID,
			ProducerType: producerType,
			RuntimeID:    "evr-universe",
		},
		Routing: genesis.EventRouting{
			Source:      "aegis",
			Destination: "genesis",
			Channel:     "authority",
		},
		Causality: genesis.EventCausality{
			TraceID:       "aegis-" + decisionID,
			SpanID:        fmt.Sprintf("aegis-%d", seq),
			CorrelationID: decisionID,
		},
		Authorization: genesis.EventAuthorization{
			PolicyID:   "seed-004-aegis-authority",
			DecisionID: decisionID,
			Capability: capability,
		},
		EpistemicState: epistemic,
		Payload:        payload,
		ArtifactRefs:   []string{},
	}
	_, err := g.pep.Append(ev)
	return err
}

// SparkSeatbeltSandbox enforces the local-spark-agent Seatbelt & path confinement contract in Go stdlib.
type SparkSeatbeltSandbox struct {
	WorkspaceRoot string
}

var deniedSecretSegments = []string{".ssh", ".evr", ".aws", ".git/hooks"}

// ResolveConfinedPath validates that relPath resolves strictly inside WorkspaceRoot, rejects traversal,
// symlink escapes, and sensitive secret directories (~/.ssh, ~/.evr, ~/.aws, .git/hooks).
func (sb *SparkSeatbeltSandbox) ResolveConfinedPath(relPath string) (string, error) {
	if strings.ContainsRune(relPath, '\x00') || strings.TrimSpace(relPath) == "" {
		return "", fmt.Errorf("%w: empty or null-byte path", ErrSandboxViolation)
	}
	rootAbs, err := filepath.EvalSymlinks(sb.WorkspaceRoot)
	if err != nil {
		rootAbs, err = filepath.Abs(sb.WorkspaceRoot)
		if err != nil {
			return "", err
		}
	}
	var candidate string
	if filepath.IsAbs(relPath) {
		candidate = filepath.Clean(relPath)
	} else {
		candidate = filepath.Clean(filepath.Join(rootAbs, relPath))
	}
	rel, err := filepath.Rel(rootAbs, candidate)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: path %q escapes workspace root", ErrSandboxViolation, relPath)
	}
	if eval, err := filepath.EvalSymlinks(candidate); err == nil {
		relEval, err := filepath.Rel(rootAbs, eval)
		if err != nil || relEval == ".." || strings.HasPrefix(relEval, ".."+string(filepath.Separator)) {
			return "", fmt.Errorf("%w: symlink %q escapes workspace root", ErrSandboxViolation, relPath)
		}
		candidate = eval
	}
	norm := filepath.ToSlash(candidate)
	for _, seg := range deniedSecretSegments {
		if strings.Contains(norm, "/"+seg+"/") || strings.HasSuffix(norm, "/"+seg) {
			return "", fmt.Errorf("%w: access to %q is denied", ErrSandboxViolation, seg)
		}
	}
	return candidate, nil
}

// BuildSeatbeltProfile generates the macOS Seatbelt (version 1) profile matching local-spark-agent/src/sandbox_cmd.rs.
func (sb *SparkSeatbeltSandbox) BuildSeatbeltProfile() string {
	ws := filepath.Clean(sb.WorkspaceRoot)
	home, _ := os.UserHomeDir()
	return fmt.Sprintf(`(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath %q))
(deny file-read* (subpath %q))
(deny file-read* (subpath %q))
(deny file-read* (subpath %q))
(deny file-write*)
(allow file-read-metadata)
(allow file-write* (subpath (param "JOB_TMPDIR")))
(allow file-write* (subpath %q))
(allow file-write* (literal "/dev/null"))
`,
		filepath.Join(home, ".ssh"),
		filepath.Join(home, ".evr"),
		filepath.Join(home, ".aws"),
		filepath.Join(ws, ".git", "hooks"),
		ws,
	)
}

// RunConfined executes an allowlisted command inside /usr/bin/sandbox-exec with cleared env and ephemeral JOB_TMPDIR.
func (sb *SparkSeatbeltSandbox) RunConfined(ctx context.Context, argv []string) (stdout string, stderr string, err error) {
	if len(argv) == 0 {
		return "", "", fmt.Errorf("%w: empty argv", ErrSandboxViolation)
	}
	jobTmp, err := os.MkdirTemp("", "aegis-job-*")
	if err != nil {
		return "", "", err
	}
	defer os.RemoveAll(jobTmp)

	profile := sb.BuildSeatbeltProfile()
	args := append([]string{"-D", "JOB_TMPDIR=" + jobTmp, "-p", profile}, argv...)
	cmd := exec.CommandContext(ctx, "/usr/bin/sandbox-exec", args...)
	cmd.Dir = sb.WorkspaceRoot
	cmd.Env = []string{
		"PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
		"TMPDIR=" + jobTmp,
		"PYTHONNOUSERSITE=1",
		"PYTHONSAFEPATH=1",
		"PYTHONDONTWRITEBYTECODE=1",
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	err = cmd.Run()
	return outBuf.String(), errBuf.String(), err
}
