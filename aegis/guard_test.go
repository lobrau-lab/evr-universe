package aegis

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"evr-universe/genesis"
)

func newTestAEGIS(t *testing.T, withWatchdog bool) (*Guard, *genesis.PEPStore, *WatchdogServer, string) {
	t.Helper()
	dir := t.TempDir()
	pep, err := genesis.OpenPEPStore(filepath.Join(dir, "aegis.db"))
	if err != nil {
		t.Fatalf("OpenPEPStore: %v", err)
	}
	t.Cleanup(func() { _ = pep.Close() })

	var wdSrv *WatchdogServer
	var wdClient *WatchdogClient
	if withWatchdog {
		// macOS Unix socket sun_path is capped at 104 bytes; use a short /tmp dir for the socket.
		sockDir, err := os.MkdirTemp("/tmp", "aegis-*")
		if err != nil {
			t.Fatalf("MkdirTemp sockDir: %v", err)
		}
		t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
		sockPath := filepath.Join(sockDir, "wd.sock")
		wdSrv, err = NewWatchdogServer(sockPath, filepath.Join(dir, "wd-state"))
		if err != nil {
			t.Fatalf("NewWatchdogServer: %v", err)
		}
		if err := wdSrv.Start(); err != nil {
			t.Fatalf("WatchdogServer.Start: %v", err)
		}
		t.Cleanup(func() {
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			_ = wdSrv.Close(ctx)
		})
		wdClient = NewWatchdogClient(sockPath)
	}

	guard, err := NewGuard(pep, wdClient)
	if err != nil {
		t.Fatalf("NewGuard: %v", err)
	}
	if err := guard.RegisterPrincipal("owner:tk", "owner", "owner-secret-token"); err != nil {
		t.Fatalf("register owner: %v", err)
	}
	if err := guard.RegisterPrincipal("worker:01", "agent", "worker-secret-token"); err != nil {
		t.Fatalf("register worker: %v", err)
	}
	if err := guard.RegisterPrincipal("dreamer:01", "heartbeat_dreamer", "dreamer-secret-token"); err != nil {
		t.Fatalf("register dreamer: %v", err)
	}
	return guard, pep, wdSrv, dir
}

func TestAEGIS_IdentityAndCapabilityLeastPrivilege(t *testing.T) {
	guard, pep, _, _ := newTestAEGIS(t, false)

	// Unauthenticated token must fail.
	_, err := guard.Authorize(ActionRequest{
		PrincipalID: "worker:01",
		Token:       "wrong-token",
		Capability:  "workspace.write",
		Action:      "file.write",
		Scope:       "repo/src/main.go",
	})
	if !errors.Is(err, ErrUnauthenticated) {
		t.Fatalf("expected ErrUnauthenticated, got %v", err)
	}

	// Authenticated principal without explicit capability grant must fail (default deny).
	_, err = guard.Authorize(ActionRequest{
		PrincipalID: "worker:01",
		Token:       "worker-secret-token",
		Capability:  "workspace.write",
		Action:      "file.write",
		Scope:       "repo/src/main.go",
	})
	if !errors.Is(err, ErrCapabilityDenied) {
		t.Fatalf("expected ErrCapabilityDenied, got %v", err)
	}

	// Non-owner agent cannot self-grant capabilities or rewrite policy.
	if err := guard.GrantCapability("worker:01", "g-self", "worker:01", "workspace.write", "repo/*", 0); !errors.Is(err, ErrPolicyDenied) {
		t.Fatalf("expected ErrPolicyDenied on agent self-grant, got %v", err)
	}

	// Owner grants explicit scoped capability; worker succeeds within scope and fails outside scope.
	if err := guard.GrantCapability("owner:tk", "g-001", "worker:01", "workspace.write", "repo/src/*", time.Hour); err != nil {
		t.Fatalf("GrantCapability: %v", err)
	}
	if _, err := guard.Authorize(ActionRequest{
		PrincipalID: "worker:01",
		Token:       "worker-secret-token",
		Capability:  "workspace.write",
		Action:      "file.write",
		Scope:       "repo/src/main.go",
	}); err != nil {
		t.Fatalf("expected scoped Authorize to succeed, got %v", err)
	}
	if _, err := guard.Authorize(ActionRequest{
		PrincipalID: "worker:01",
		Token:       "worker-secret-token",
		Capability:  "workspace.write",
		Action:      "file.write",
		Scope:       "etc/passwd",
	}); !errors.Is(err, ErrCapabilityDenied) {
		t.Fatalf("expected out-of-scope ErrCapabilityDenied, got %v", err)
	}

	// AT-1: Heartbeat Dreamer can never execute mutations even if granted a capability.
	if err := guard.GrantCapability("owner:tk", "g-dream", "dreamer:01", "workspace.write", "repo/*", time.Hour); err != nil {
		t.Fatalf("GrantCapability dreamer: %v", err)
	}
	if _, err := guard.Authorize(ActionRequest{
		PrincipalID: "dreamer:01",
		Token:       "dreamer-secret-token",
		Capability:  "workspace.write",
		Action:      "file.write",
		Scope:       "repo/x.go",
	}); !errors.Is(err, ErrPolicyDenied) {
		t.Fatalf("expected ErrPolicyDenied for heartbeat_dreamer mutation, got %v", err)
	}

	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestAEGIS_TOCTOURevocationAndExpiryAtExecutionBoundary(t *testing.T) {
	guard, pep, _, _ := newTestAEGIS(t, false)

	now := time.Date(2026, 12, 30, 15, 30, 0, 0, time.UTC)
	guard.SetClock(func() time.Time { return now })

	if err := guard.GrantCapability("owner:tk", "g-toctou", "worker:01", "workspace.write", "repo/*", time.Hour); err != nil {
		t.Fatalf("GrantCapability: %v", err)
	}
	req := ActionRequest{
		PrincipalID:    "worker:01",
		Token:          "worker-secret-token",
		Capability:     "workspace.write",
		Action:         "file.write",
		Scope:          "repo/app.go",
		ArtifactDigest: "sha256:1111111111111111111111111111111111111111111111111111111111111111",
	}

	// Step 1: Authorize succeeds and returns a ticket.
	ticket, err := guard.Authorize(req)
	if err != nil {
		t.Fatalf("Authorize: %v", err)
	}

	// Step 2: Capability is revoked BEFORE execution boundary.
	if err := guard.RevokeCapability("owner:tk", "g-toctou", "emergency_revoke"); err != nil {
		t.Fatalf("RevokeCapability: %v", err)
	}

	// Step 3: ExecuteWithBoundaryCheck MUST re-check authority and block execution (TOCTOU closed).
	executed := false
	err = guard.ExecuteWithBoundaryCheck(context.Background(), ticket, req, func(ctx context.Context) error {
		executed = true
		return nil
	})
	if !errors.Is(err, ErrAuthorityRevoked) {
		t.Fatalf("expected ErrAuthorityRevoked at execution boundary, got %v", err)
	}
	if executed {
		t.Fatal("execFn MUST NOT run after capability revocation")
	}

	// Re-grant with short TTL, get ticket, advance clock past expiry -> blocked at execution boundary.
	if err := guard.GrantCapability("owner:tk", "g-short", "worker:01", "workspace.write", "repo/*", 10*time.Second); err != nil {
		t.Fatalf("GrantCapability short: %v", err)
	}
	ticket2, err := guard.Authorize(req)
	if err != nil {
		t.Fatalf("Authorize #2: %v", err)
	}
	now = now.Add(15 * time.Second)
	err = guard.ExecuteWithBoundaryCheck(context.Background(), ticket2, req, func(ctx context.Context) error {
		executed = true
		return nil
	})
	if !errors.Is(err, ErrAuthorityRevoked) {
		t.Fatalf("expected ErrAuthorityRevoked after TTL expiry, got %v", err)
	}
	if executed {
		t.Fatal("execFn MUST NOT run after grant expiry")
	}

	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestAEGIS_ApprovalBindingPreventsReplayAndMutation(t *testing.T) {
	guard, pep, _, _ := newTestAEGIS(t, true)

	if err := guard.GrantCapability("owner:tk", "g-fw", "worker:01", "firewall.stage", "pf/rules/*", time.Hour); err != nil {
		t.Fatalf("GrantCapability: %v", err)
	}
	// Register two redundant continuity paths so affecting one is allowed (R3).
	guard.Continuity().RegisterPath("control_plane", "mgmt_port_8080")
	guard.Continuity().RegisterPath("control_plane", "unix_aegis_sock")

	digest := "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	if err := guard.IssueApproval("owner:tk", Approval{
		ApprovalID:     "ap-fw-01",
		PrincipalID:    "worker:01",
		Action:         "firewall.apply",
		Scope:          "pf/rules/egress",
		ArtifactDigest: digest,
		Risk:           R3,
		ExpiresAt:      time.Now().UTC().Add(time.Hour),
	}); err != nil {
		t.Fatalf("IssueApproval: %v", err)
	}

	// Mutated artifact digest must be rejected.
	badReq := ActionRequest{
		PrincipalID:     "worker:01",
		Token:           "worker-secret-token",
		Capability:      "firewall.stage",
		Action:          "firewall.apply",
		Scope:           "pf/rules/egress",
		ArtifactDigest:  "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
		ApprovalID:      "ap-fw-01",
		TouchesFirewall: true,
	}
	if _, err := guard.Authorize(badReq); !errors.Is(err, ErrApprovalMismatch) {
		t.Fatalf("expected ErrApprovalMismatch for mutated artifact, got %v", err)
	}

	// Exact bound request succeeds once and consumes approval on execution boundary.
	goodReq := badReq
	goodReq.ArtifactDigest = digest
	ticket, err := guard.Authorize(goodReq)
	if err != nil {
		t.Fatalf("Authorize goodReq: %v", err)
	}
	ran := 0
	if err := guard.ExecuteWithBoundaryCheck(context.Background(), ticket, goodReq, func(ctx context.Context) error {
		ran++
		return nil
	}); err != nil {
		t.Fatalf("ExecuteWithBoundaryCheck #1: %v", err)
	}
	if ran != 1 {
		t.Fatalf("expected execFn to run once, got %d", ran)
	}

	// Replaying the same single-use approval must fail with ErrApprovalExpired.
	if err := guard.ExecuteWithBoundaryCheck(context.Background(), ticket, goodReq, func(ctx context.Context) error {
		ran++
		return nil
	}); !errors.Is(err, ErrApprovalExpired) {
		t.Fatalf("expected ErrApprovalExpired on replay, got %v", err)
	}
	if ran != 1 {
		t.Fatalf("replayed approval must not run execFn")
	}

	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestAEGIS_RiskClassificationAndContinuityProtection(t *testing.T) {
	guard, pep, _, _ := newTestAEGIS(t, true)

	if err := guard.GrantCapability("owner:tk", "g-net", "worker:01", "firewall.stage", "pf/*", time.Hour); err != nil {
		t.Fatalf("GrantCapability: %v", err)
	}
	// Single management path in continuity group: blocking it would cause self-disconnection.
	guard.Continuity().RegisterPath("management", "mgmt_port_8080")

	if got := ClassifyRisk(ActionRequest{Action: "status.read"}); got != R0 {
		t.Fatalf("expected R0, got %s", got)
	}
	if got := ClassifyRisk(ActionRequest{Action: "file.write"}); got != R1 {
		t.Fatalf("expected R1, got %s", got)
	}
	if got := ClassifyRisk(ActionRequest{Action: "firewall.block", TouchesFirewall: true}); got != R3 {
		t.Fatalf("expected R3, got %s", got)
	}
	if got := ClassifyRisk(ActionRequest{Action: "policy.rewrite", TouchesAuth: true}); got != R4 {
		t.Fatalf("expected R4, got %s", got)
	}
	if got := ClassifyRisk(ActionRequest{Action: "disk.wipe", Destructive: true}); got != R5 {
		t.Fatalf("expected R5, got %s", got)
	}

	// Attempting to block the sole management port MUST be rejected by ContinuityGraph.
	_, err := guard.Authorize(ActionRequest{
		PrincipalID:     "worker:01",
		Token:           "worker-secret-token",
		Capability:      "firewall.stage",
		Action:          "firewall.block",
		Scope:           "pf/mgmt",
		AffectedPaths:   []string{"mgmt_port_8080"},
		TouchesFirewall: true,
	})
	if !errors.Is(err, ErrContinuityViolation) {
		t.Fatalf("expected ErrContinuityViolation, got %v", err)
	}

	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}

func TestAEGIS_SparkSandboxBoundaryConfinement(t *testing.T) {
	ws := t.TempDir()
	outside := t.TempDir()
	sb := &SparkSeatbeltSandbox{WorkspaceRoot: ws}

	// Valid workspace path resolves cleanly (account for macOS /var -> /private/var symlink).
	evalWS, err := filepath.EvalSymlinks(ws)
	if err != nil {
		t.Fatalf("EvalSymlinks: %v", err)
	}
	p, err := sb.ResolveConfinedPath("subdir/file.txt")
	if err != nil || !strings.HasPrefix(p, evalWS) {
		t.Fatalf("expected valid confined path under %q, got %q (err=%v)", evalWS, p, err)
	}

	// Traversal escape must fail.
	if _, err := sb.ResolveConfinedPath("../../etc/passwd"); !errors.Is(err, ErrSandboxViolation) {
		t.Fatalf("expected ErrSandboxViolation for traversal, got %v", err)
	}

	// Symlink escape must fail.
	secretFile := filepath.Join(outside, "secret.txt")
	_ = os.WriteFile(secretFile, []byte("top-secret"), 0o600)
	escapeLink := filepath.Join(ws, "escape_link")
	if err := os.Symlink(secretFile, escapeLink); err != nil {
		t.Fatalf("symlink: %v", err)
	}
	if _, err := sb.ResolveConfinedPath("escape_link"); !errors.Is(err, ErrSandboxViolation) {
		t.Fatalf("expected ErrSandboxViolation for symlink escape, got %v", err)
	}

	// Sensitive directories (.git/hooks, .evr, .ssh) must be denied.
	if _, err := sb.ResolveConfinedPath(".git/hooks/pre-commit"); !errors.Is(err, ErrSandboxViolation) {
		t.Fatalf("expected ErrSandboxViolation for .git/hooks, got %v", err)
	}

	// Verify Seatbelt profile includes mandatory deny directives matching local-spark-agent.
	prof := sb.BuildSeatbeltProfile()
	for _, want := range []string{"(version 1)", "(deny network*)", "(deny file-write*)", `.ssh`, `.evr`, `.aws`, `JOB_TMPDIR`} {
		if !strings.Contains(prof, want) {
			t.Fatalf("Seatbelt profile missing %q:\n%s", want, prof)
		}
	}
}

func TestAEGIS_WatchdogPreStageFailClosedAndFirewallRollback(t *testing.T) {
	// 1. Fail-closed pre-stage check when watchdog is unreachable.
	guardNoWD, _, _, _ := newTestAEGIS(t, false)
	if err := guardNoWD.GrantCapability("owner:tk", "g-r3", "worker:01", "firewall.stage", "pf/*", time.Hour); err != nil {
		t.Fatalf("GrantCapability: %v", err)
	}
	_ = guardNoWD.IssueApproval("owner:tk", Approval{
		ApprovalID:  "ap-nowd",
		PrincipalID: "worker:01",
		Action:      "firewall.apply",
		Scope:       "pf/rules",
		Risk:        R3,
		ExpiresAt:   time.Now().UTC().Add(time.Hour),
	})
	if _, err := guardNoWD.Authorize(ActionRequest{
		PrincipalID:     "worker:01",
		Token:           "worker-secret-token",
		Capability:      "firewall.stage",
		Action:          "firewall.apply",
		Scope:           "pf/rules",
		ApprovalID:      "ap-nowd",
		TouchesFirewall: true,
	}); !errors.Is(err, ErrWatchdogUnreachable) {
		t.Fatalf("expected ErrWatchdogUnreachable when watchdog missing, got %v", err)
	}

	// 2. Simulated firewall self-disconnection triggers automatic out-of-band watchdog rollback.
	guard, pep, _, dir := newTestAEGIS(t, true)
	fwConfigPath := filepath.Join(dir, "pf.conf")
	goodRules := "pass in on lo0 proto tcp to port 8080\n"
	badRules := "block drop all\n"
	if err := os.WriteFile(fwConfigPath, []byte(goodRules), 0o600); err != nil {
		t.Fatalf("write initial pf.conf: %v", err)
	}
	guard.SetDesiredState("firewall.pf", badRules)

	// Stage R3 firewall change with 120ms dead-man deadline and simulate caller losing connectivity (no ACK).
	if err := guard.StageR3FileMutation(context.Background(), "stage-fw-rollback", "firewall.pf", fwConfigPath, []byte(badRules), 120*time.Millisecond); err != nil {
		t.Fatalf("StageR3FileMutation: %v", err)
	}

	// Confirm staged bad rules were written before deadline.
	rawStaged, _ := os.ReadFile(fwConfigPath)
	if string(rawStaged) != badRules {
		t.Fatalf("expected staged rules on disk, got %q", string(rawStaged))
	}

	// Wait past deadline for independent watchdog dead-man rollback.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		st, err := guard.watchdog.Status(context.Background(), "stage-fw-rollback")
		if err == nil && st.State == "rolled_back" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}

	st, err := guard.watchdog.Status(context.Background(), "stage-fw-rollback")
	if err != nil || st.State != "rolled_back" {
		t.Fatalf("expected watchdog state rolled_back, got %+v (err=%v)", st, err)
	}
	restored, err := os.ReadFile(fwConfigPath)
	if err != nil || string(restored) != goodRules {
		t.Fatalf("firewall config not restored by watchdog: got %q, want %q", string(restored), goodRules)
	}

	// 3. Happy path: staged R3 change committed with ACK before deadline stays applied.
	newSafeRules := "pass in on lo0 proto tcp to port 8080\npass out all\n"
	if err := guard.StageR3FileMutation(context.Background(), "stage-fw-commit", "firewall.pf", fwConfigPath, []byte(newSafeRules), 500*time.Millisecond); err != nil {
		t.Fatalf("StageR3FileMutation commit path: %v", err)
	}
	if err := guard.CommitR3Change(context.Background(), "stage-fw-commit", "firewall.pf", newSafeRules); err != nil {
		t.Fatalf("CommitR3Change: %v", err)
	}
	stCommit, err := guard.watchdog.Status(context.Background(), "stage-fw-commit")
	if err != nil || stCommit.State != "committed" {
		t.Fatalf("expected committed state, got %+v (err=%v)", stCommit, err)
	}
	rec, ok := guard.GetState("firewall.pf")
	if !ok || rec.Verified != newSafeRules {
		t.Fatalf("expected Verified state updated, got %+v", rec)
	}

	if err := pep.VerifyChain(); err != nil {
		t.Fatalf("VerifyChain: %v", err)
	}
}
