package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
)

// FastPathResult describes a zero-compute deterministic response that bypasses
// LLM inference completely.
type FastPathResult struct {
	Pathway string
	Rule    string
	Content string
}

type FastPathProposal struct {
	Key        string `json:"key"`
	Prompt     string `json:"prompt"`
	Reply      string `json:"reply"`
	Hits       int    `json:"hits"`
	ProposedAt string `json:"proposed_at"`
}

type FastPathStats struct {
	Enabled          bool             `json:"enabled"`
	AutoPromote      bool             `json:"auto_promote"`
	Hits             int64            `json:"hits"`
	PromotedRules    int              `json:"promoted_rules"`
	PendingProposals int              `json:"pending_proposals"`
	ByRule           map[string]int64 `json:"by_rule,omitempty"`
	ByPathway        map[string]int64 `json:"by_pathway,omitempty"`
}

// FastPathRouter evaluates a flat, ordered set of deterministic zero-compute
// short-circuits before waking any model worker.
type FastPathRouter struct {
	enabled       bool
	autoPromote   bool
	lockedFacts   map[string]string
	promotedFacts map[string]string
	proposals     map[string]FastPathProposal
	promotedPath  string

	mu        sync.Mutex
	hits      int64
	byRule    map[string]int64
	byPathway map[string]int64
}

func NewFastPathRouterFromEnv(defaultEnabled bool) *FastPathRouter {
	enabled := defaultEnabled
	if v := strings.TrimSpace(os.Getenv("EVR_FASTPATH")); v != "" {
		enabled = v != "0" && !strings.EqualFold(v, "false")
	}
	facts := map[string]string{
		"evr default port":   "The EVR Universal Server defaults to loopback 127.0.0.1:8080 (override with EVR_ADDR).",
		"evr server port":    "The EVR Universal Server defaults to loopback 127.0.0.1:8080 (override with EVR_ADDR).",
		"evr default model":  "The default high-capability local model is mlx-community/Qwen3.5-35B-A3B-4bit; override with EVR_DEFAULT_MODEL.",
		"evr telemetry path": "Telemetry interactions are logged to ~/.evr/telemetry/interactions.jsonl (override with EVR_TELEMETRY_FILE).",
		"evr memory budget":  "Default resident worker memory budget is 24576 MB (24 GB) to keep 32 GB Apple Silicon systems out of swap (override with EVR_RESIDENCY_BUDGET_MB).",
	}
	if path := strings.TrimSpace(os.Getenv("EVR_LOCKED_FACTS_FILE")); path != "" {
		if data, err := os.ReadFile(path); err == nil {
			var extra map[string]string
			if json.Unmarshal(data, &extra) == nil {
				for k, v := range extra {
					k = normalizeFastPathKey(k)
					if k != "" && strings.TrimSpace(v) != "" {
						facts[k] = strings.TrimSpace(v)
					}
				}
			}
		}
	}
	promotedPath := strings.TrimSpace(os.Getenv("EVR_PROMOTED_RULES_FILE"))
	if promotedPath == "" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			promotedPath = filepath.Join(home, ".evr", "cache", "promoted_rules.json")
		}
	}
	promoted := make(map[string]string)
	if promotedPath != "" {
		if data, err := os.ReadFile(filepath.Clean(promotedPath)); err == nil {
			var extra map[string]string
			if json.Unmarshal(data, &extra) == nil {
				for k, v := range extra {
					k = normalizeFastPathKey(k)
					if k != "" && strings.TrimSpace(v) != "" {
						promoted[k] = strings.TrimSpace(v)
						if _, exists := facts[k]; !exists {
							facts[k] = strings.TrimSpace(v)
						}
					}
				}
			}
		}
	}
	autoPromote := false
	if v := strings.TrimSpace(os.Getenv("EVR_FASTPATH_AUTO_PROMOTE")); v != "" {
		autoPromote = v == "1" || strings.EqualFold(v, "true")
	}
	return &FastPathRouter{
		enabled:       enabled,
		autoPromote:   autoPromote,
		lockedFacts:   facts,
		promotedFacts: promoted,
		proposals:     make(map[string]FastPathProposal),
		promotedPath:  promotedPath,
		byRule:        make(map[string]int64),
		byPathway:     make(map[string]int64),
	}
}

func (f *FastPathRouter) AutoPromote() bool {
	if f == nil {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.autoPromote
}

func (f *FastPathRouter) SetAutoPromote(enabled bool) {
	if f == nil {
		return
	}
	f.mu.Lock()
	f.autoPromote = enabled
	f.mu.Unlock()
}

func (f *FastPathRouter) Enabled() bool {
	if f == nil {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.enabled
}

func (f *FastPathRouter) SetEnabled(enabled bool) {
	if f == nil {
		return
	}
	f.mu.Lock()
	f.enabled = enabled
	f.mu.Unlock()
}

func (f *FastPathRouter) SetPromotedPath(path string) {
	if f == nil {
		return
	}
	f.mu.Lock()
	f.promotedPath = strings.TrimSpace(path)
	f.mu.Unlock()
}

// PromoteRule promotes a settled, verified cache Q&A pair into FastPathRouter's
// 0-token rule table and persists it atomically to disk.
func (f *FastPathRouter) PromoteRule(prompt, reply string) bool {
	if f == nil {
		return false
	}
	raw := strings.TrimSpace(prompt)
	ans := strings.TrimSpace(reply)
	if raw == "" || ans == "" || len(raw) > 160 || len(ans) > 2048 || strings.Contains(raw, "\n") || strings.Contains(raw, "```") {
		return false
	}
	norm := normalizeFastPathKey(raw)
	if len(norm) < 4 {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.lockedFacts == nil {
		f.lockedFacts = make(map[string]string)
	}
	if f.promotedFacts == nil {
		f.promotedFacts = make(map[string]string)
	}
	if existing, ok := f.lockedFacts[norm]; ok && existing == ans {
		return false
	}
	f.lockedFacts[norm] = ans
	f.promotedFacts[norm] = ans
	if f.promotedPath != "" {
		_ = os.MkdirAll(filepath.Dir(f.promotedPath), 0o700)
		if data, err := json.MarshalIndent(f.promotedFacts, "", "  "); err == nil {
			tmp := f.promotedPath + ".tmp"
			if os.WriteFile(tmp, data, 0o600) == nil {
				_ = os.Rename(tmp, f.promotedPath)
			}
		}
	}
	return true
}

// ProposeRule records a candidate 0-token rule in the approval queue without
// mutating active FastPath rules (Law 1 Anti-Self-Modification Corollary).
func (f *FastPathRouter) ProposeRule(prompt, reply string, hits int) bool {
	if f == nil {
		return false
	}
	raw := strings.TrimSpace(prompt)
	ans := strings.TrimSpace(reply)
	if raw == "" || ans == "" || len(raw) > 160 || len(ans) > 2048 || strings.Contains(raw, "\n") || strings.Contains(raw, "```") {
		return false
	}
	norm := normalizeFastPathKey(raw)
	if len(norm) < 4 {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if existing, ok := f.lockedFacts[norm]; ok && existing == ans {
		return false
	}
	if f.proposals == nil {
		f.proposals = make(map[string]FastPathProposal)
	}
	f.proposals[norm] = FastPathProposal{
		Key:        norm,
		Prompt:     raw,
		Reply:      ans,
		Hits:       hits,
		ProposedAt: time.Now().UTC().Format(time.RFC3339),
	}
	return true
}

func (f *FastPathRouter) ListProposals() []FastPathProposal {
	if f == nil {
		return nil
	}
	f.mu.Lock()
	out := make([]FastPathProposal, 0, len(f.proposals))
	for _, p := range f.proposals {
		out = append(out, p)
	}
	f.mu.Unlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Key < out[j].Key })
	return out
}

func (f *FastPathRouter) ApproveProposal(keyOrPrompt string) bool {
	if f == nil {
		return false
	}
	norm := normalizeFastPathKey(strings.TrimSpace(keyOrPrompt))
	if norm == "" {
		return false
	}
	f.mu.Lock()
	prop, ok := f.proposals[norm]
	if ok {
		delete(f.proposals, norm)
	}
	f.mu.Unlock()
	if !ok {
		return false
	}
	return f.PromoteRule(prop.Prompt, prop.Reply)
}

func (f *FastPathRouter) RejectProposal(keyOrPrompt string) bool {
	if f == nil {
		return false
	}
	norm := normalizeFastPathKey(strings.TrimSpace(keyOrPrompt))
	if norm == "" {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.proposals[norm]; !ok {
		return false
	}
	delete(f.proposals, norm)
	return true
}

func (f *FastPathRouter) Stats() FastPathStats {
	if f == nil {
		return FastPathStats{}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	byRule := make(map[string]int64, len(f.byRule))
	for k, v := range f.byRule {
		byRule[k] = v
	}
	byPathway := make(map[string]int64, len(f.byPathway))
	for k, v := range f.byPathway {
		byPathway[k] = v
	}
	return FastPathStats{
		Enabled:          f.enabled,
		AutoPromote:      f.autoPromote,
		Hits:             f.hits,
		PromotedRules:    len(f.promotedFacts),
		PendingProposals: len(f.proposals),
		ByRule:           byRule,
		ByPathway:        byPathway,
	}
}

func (f *FastPathRouter) recordHit(pathway, rule string) {
	f.mu.Lock()
	f.hits++
	f.byRule[rule]++
	if f.byPathway == nil {
		f.byPathway = make(map[string]int64)
	}
	if pathway != "" {
		f.byPathway[pathway]++
	}
	f.mu.Unlock()
}

// Match returns a zero-compute response if the request cleanly matches a
// deterministic rule without risking false-positive hijacks on real LLM tasks.
func (f *FastPathRouter) Match(r *Router, messages []Message) (FastPathResult, bool) {
	if f == nil || !f.enabled || len(messages) == 0 {
		return FastPathResult{}, false
	}
	// Never intercept mid-tool-loop turns.
	for _, m := range messages {
		if m.Role == "tool" || hasToolCalls(m.ToolCalls) {
			return FastPathResult{}, false
		}
	}
	raw := strings.TrimSpace(lastUserContent(messages))
	if raw == "" || len(raw) > 160 || strings.Contains(raw, "\n") || strings.Contains(raw, "```") {
		return FastPathResult{}, false
	}

	// 1. Explicit slash commands.
	if strings.HasPrefix(raw, "/") {
		if res, ok := f.matchSlash(r, raw); ok {
			if res.Pathway == "" {
				res.Pathway = "L1_deterministic"
			}
			f.recordHit(res.Pathway, res.Rule)
			return res, true
		}
		return FastPathResult{}, false
	}

	norm := normalizeFastPathKey(raw)
	if norm == "" {
		return FastPathResult{}, false
	}

	// 2. Server status / stats / model list intents.
	switch norm {
	case "status", "server status", "evr status", "cache stats", "telemetry stats", "residency status":
		f.recordHit("L1_deterministic", "status")
		return FastPathResult{Pathway: "L1_deterministic", Rule: "status", Content: formatServerStatus(r)}, true
	case "models", "list models", "show models", "what models are available", "available models", "which models do you have":
		f.recordHit("L1_deterministic", "models")
		return FastPathResult{Pathway: "L1_deterministic", Rule: "models", Content: formatModelList(r)}, true
	}

	// 3. Local time / date queries.
	switch norm {
	case "time", "what time is it", "whats the time", "what is the time", "current time", "local time":
		now := time.Now()
		f.recordHit("L1_deterministic", "time")
		return FastPathResult{
			Pathway: "L1_deterministic",
			Rule:    "time",
			Content: fmt.Sprintf("It is %s (%s).", now.Format("3:04 PM MST"), now.Format("Monday, January 2, 2006")),
		}, true
	case "date", "what is today", "whats today", "what is todays date", "whats todays date", "todays date", "current date", "what day is it", "what day is today":
		now := time.Now()
		f.recordHit("L1_deterministic", "date")
		return FastPathResult{
			Pathway: "L1_deterministic",
			Rule:    "date",
			Content: fmt.Sprintf("Today is %s.", now.Format("Monday, January 2, 2006")),
		}, true
	}

	// 4. Locked & promoted project facts (exact normalized key match).
	f.mu.Lock()
	fact, ok := f.lockedFacts[norm]
	_, isPromoted := f.promotedFacts[norm]
	f.mu.Unlock()
	if ok {
		ruleName := "locked_fact"
		if isPromoted {
			ruleName = "promoted_rule"
		}
		f.recordHit("L0_rule", ruleName)
		return FastPathResult{Pathway: "L0_rule", Rule: ruleName, Content: fact}, true
	}

	// 5. Pure arithmetic expressions (e.g., "2 + 2", "what is (15 * 4) + 7?", "2^10").
	if expr, ok := extractArithmeticExpr(raw); ok {
		if val, err := evalArithmetic(expr); err == nil && !math.IsNaN(val) && !math.IsInf(val, 0) {
			f.recordHit("L1_deterministic", "math")
			return FastPathResult{
				Pathway: "L1_deterministic",
				Rule:    "math",
				Content: formatNumber(val),
			}, true
		}
	}

	return FastPathResult{}, false
}

func (f *FastPathRouter) matchSlash(r *Router, raw string) (FastPathResult, bool) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return FastPathResult{}, false
	}
	cmd := strings.ToLower(fields[0])
	switch cmd {
	case "/status", "/stats":
		return FastPathResult{Rule: "slash_stats", Content: formatServerStatus(r)}, true
	case "/models":
		return FastPathResult{Rule: "slash_models", Content: formatModelList(r)}, true
	case "/model":
		if len(fields) >= 2 && r != nil && r.registry != nil {
			target := strings.TrimSpace(fields[1])
			if err := r.registry.SetDefault(target); err != nil {
				return FastPathResult{Rule: "slash_model", Content: fmt.Sprintf("Cannot switch default model: %v", err)}, true
			}
			return FastPathResult{Rule: "slash_model", Content: fmt.Sprintf("Default model switched to %s.", target)}, true
		}
		def := ""
		if r != nil && r.registry != nil {
			def = r.registry.DefaultID()
		}
		return FastPathResult{Rule: "slash_model", Content: fmt.Sprintf("Current default model: %s. Use `/model <id>` to switch.", def)}, true
	case "/time", "/date":
		now := time.Now()
		return FastPathResult{
			Rule:    "slash_time",
			Content: fmt.Sprintf("%s (%s)", now.Format("3:04:05 PM MST"), now.Format("Monday, January 2, 2006")),
		}, true
	case "/help":
		return FastPathResult{
			Rule:    "slash_help",
			Content: "Fast-path commands: `/status` (server/cache/residency stats), `/models` (list models), `/model [id]` (show or switch default model), `/time` (local time/date). Send header `X-EVR-FastPath: bypass` to force LLM inference.",
		}, true
	default:
		return FastPathResult{}, false
	}
}

func formatServerStatus(r *Router) string {
	if r == nil {
		return "EVR server status unavailable."
	}
	var b strings.Builder
	if r.registry != nil {
		res := r.registry.ResidencyStats()
		fmt.Fprintf(&b, "Default model: %s\n", r.registry.DefaultID())
		fmt.Fprintf(&b, "Residency: %d / %d MB across %d resident worker(s) (evictions=%d, fallbacks=%d)",
			res.UsedMB, res.BudgetMB, len(res.ActiveWorkers), res.Evictions, res.Fallbacks)
		if len(res.ActiveWorkers) > 0 {
			fmt.Fprintf(&b, " [%s]", strings.Join(res.ActiveWorkers, ", "))
		}
		b.WriteByte('\n')
	}
	if r.cache != nil {
		cs := r.cache.Stats()
		fmt.Fprintf(&b, "Cache: enabled=%v entries=%d hits=%d misses=%d\n", cs.Enabled, cs.Entries, cs.Hits, cs.Misses)
	}
	if r.telemetry != nil {
		ts := r.telemetry.Stats()
		fmt.Fprintf(&b, "Telemetry: enabled=%v recorded=%d skipped=%d\n", ts.Enabled, ts.Recorded, ts.SkippedSecret+ts.SkippedQuality)
	}
	if r.fastPath != nil {
		fs := r.fastPath.Stats()
		fmt.Fprintf(&b, "FastPath: enabled=%v hits=%d", fs.Enabled, fs.Hits)
	}
	return strings.TrimSpace(b.String())
}

func formatModelList(r *Router) string {
	if r == nil || r.registry == nil {
		return "No model registry available."
	}
	models := r.registry.Models()
	def := r.registry.DefaultID()
	lines := make([]string, 0, len(models)+1)
	lines = append(lines, fmt.Sprintf("Registered models (%d):", len(models)))
	for _, m := range models {
		marker := ""
		if m.ID == def {
			marker = " (default)"
		}
		lines = append(lines, "- "+m.ID+marker)
	}
	return strings.Join(lines, "\n")
}

func normalizeFastPathKey(s string) string {
	var b strings.Builder
	lastSpace := true
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '/' || r == '-' || r == '_' {
			b.WriteRune(r)
			lastSpace = false
		} else if unicode.IsSpace(r) && !lastSpace {
			b.WriteByte(' ')
			lastSpace = true
		}
	}
	return strings.TrimSpace(b.String())
}

var mathPrefixRe = regexp.MustCompile(`^(?i)(?:what(?:'s| is)\s+|calculate\s+|compute\s+|eval(?:uate)?\s+|solve\s+)?([0-9.\s+\-*/%^()]+?)[\s?=]*$`)

func extractArithmeticExpr(raw string) (string, bool) {
	m := mathPrefixRe.FindStringSubmatch(strings.TrimSpace(raw))
	if len(m) != 2 {
		return "", false
	}
	expr := strings.TrimSpace(m[1])
	// Must contain at least one operator and at least one digit (avoid plain numbers like "42").
	hasOp := strings.ContainsAny(expr, "+-*/%^")
	hasDigit := strings.ContainsAny(expr, "0123456789")
	if !hasOp || !hasDigit {
		return "", false
	}
	return expr, true
}

func formatNumber(v float64) string {
	if math.Abs(v-math.Round(v)) < 1e-9 && math.Abs(v) < 1e15 {
		return strconv.FormatInt(int64(math.Round(v)), 10)
	}
	return strconv.FormatFloat(v, 'f', -1, 64)
}

// Tiny recursive-descent arithmetic evaluator (+, -, *, /, %, ^, parentheses).
type mathParser struct {
	src string
	pos int
}

func evalArithmetic(expr string) (float64, error) {
	p := &mathParser{src: expr}
	val, err := p.parseExpr()
	if err != nil {
		return 0, err
	}
	p.skipSpaces()
	if p.pos != len(p.src) {
		return 0, fmt.Errorf("unexpected trailing token at %d", p.pos)
	}
	return val, nil
}

func (p *mathParser) skipSpaces() {
	for p.pos < len(p.src) && unicode.IsSpace(rune(p.src[p.pos])) {
		p.pos++
	}
}

func (p *mathParser) parseExpr() (float64, error) {
	left, err := p.parseTerm()
	if err != nil {
		return 0, err
	}
	for {
		p.skipSpaces()
		if p.pos >= len(p.src) {
			return left, nil
		}
		op := p.src[p.pos]
		if op != '+' && op != '-' {
			return left, nil
		}
		p.pos++
		right, err := p.parseTerm()
		if err != nil {
			return 0, err
		}
		if op == '+' {
			left += right
		} else {
			left -= right
		}
	}
}

func (p *mathParser) parseTerm() (float64, error) {
	left, err := p.parsePower()
	if err != nil {
		return 0, err
	}
	for {
		p.skipSpaces()
		if p.pos >= len(p.src) {
			return left, nil
		}
		op := p.src[p.pos]
		if op != '*' && op != '/' && op != '%' {
			return left, nil
		}
		p.pos++
		right, err := p.parsePower()
		if err != nil {
			return 0, err
		}
		switch op {
		case '*':
			left *= right
		case '/':
			if right == 0 {
				return 0, fmt.Errorf("division by zero")
			}
			left /= right
		case '%':
			if right == 0 {
				return 0, fmt.Errorf("modulo by zero")
			}
			left = math.Mod(left, right)
		}
	}
}

func (p *mathParser) parsePower() (float64, error) {
	base, err := p.parseUnary()
	if err != nil {
		return 0, err
	}
	p.skipSpaces()
	if p.pos < len(p.src) && p.src[p.pos] == '^' {
		p.pos++
		exp, err := p.parsePower()
		if err != nil {
			return 0, err
		}
		return math.Pow(base, exp), nil
	}
	return base, nil
}

func (p *mathParser) parseUnary() (float64, error) {
	p.skipSpaces()
	if p.pos < len(p.src) {
		if p.src[p.pos] == '+' {
			p.pos++
			return p.parseUnary()
		}
		if p.src[p.pos] == '-' {
			p.pos++
			v, err := p.parseUnary()
			return -v, err
		}
	}
	return p.parsePrimary()
}

func (p *mathParser) parsePrimary() (float64, error) {
	p.skipSpaces()
	if p.pos >= len(p.src) {
		return 0, fmt.Errorf("unexpected end of expression")
	}
	if p.src[p.pos] == '(' {
		p.pos++
		v, err := p.parseExpr()
		if err != nil {
			return 0, err
		}
		p.skipSpaces()
		if p.pos >= len(p.src) || p.src[p.pos] != ')' {
			return 0, fmt.Errorf("missing closing parenthesis")
		}
		p.pos++
		return v, nil
	}
	start := p.pos
	dotSeen := false
	for p.pos < len(p.src) {
		c := p.src[p.pos]
		if c >= '0' && c <= '9' {
			p.pos++
		} else if c == '.' && !dotSeen {
			dotSeen = true
			p.pos++
		} else {
			break
		}
	}
	if start == p.pos {
		return 0, fmt.Errorf("expected number at %d", p.pos)
	}
	return strconv.ParseFloat(p.src[start:p.pos], 64)
}
