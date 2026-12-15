package main

import (
	"encoding/json"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"
)

const defaultMaxPrunedTools = 6

type ToolPruneStats struct {
	Enabled         bool  `json:"enabled"`
	RequestsPruned  int64 `json:"requests_pruned"`
	ToolsDropped    int64 `json:"tools_dropped"`
	EstTokensSaved  int64 `json:"est_tokens_saved"`
}

type ToolPruner struct {
	enabled  bool
	maxTools int

	mu             sync.Mutex
	requestsPruned int64
	toolsDropped   int64
	estTokensSaved int64
}

func NewToolPrunerFromEnv(defaultEnabled bool) *ToolPruner {
	enabled := defaultEnabled
	if v := strings.TrimSpace(os.Getenv("EVR_TOOL_PRUNING")); v != "" {
		enabled = v != "0" && !strings.EqualFold(v, "false")
	}
	maxTools := defaultMaxPrunedTools
	if v := strings.TrimSpace(os.Getenv("EVR_MAX_PRUNED_TOOLS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			maxTools = n
		}
	}
	return &ToolPruner{enabled: enabled, maxTools: maxTools}
}

func (p *ToolPruner) Stats() ToolPruneStats {
	if p == nil {
		return ToolPruneStats{}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return ToolPruneStats{
		Enabled:        p.enabled,
		RequestsPruned: p.requestsPruned,
		ToolsDropped:   p.toolsDropped,
		EstTokensSaved: p.estTokensSaved,
	}
}

type openAITool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string `json:"name"`
		Description string `json:"description"`
	} `json:"function"`
}

// Domain keyword groups map user intent words to tool-name/description tokens.
var toolDomainGroups = []struct {
	userKeywords []string
	toolKeywords []string
}{
	{
		userKeywords: []string{"file", "files", "read", "write", "edit", "create", "save", "patch", "dir", "directory", "folder", "path", "open", "code", "script", "refactor", "fix", "grep", "search", "find", "list"},
		toolKeywords: []string{"file", "read", "write", "edit", "create", "dir", "list", "grep", "glob", "find", "path", "patch", "fs", "workspace"},
	},
	{
		userKeywords: []string{"run", "exec", "execute", "shell", "bash", "zsh", "terminal", "command", "cmd", "build", "compile", "test", "pytest", "go", "make", "npm", "pip", "install"},
		toolKeywords: []string{"bash", "shell", "command", "cmd", "exec", "run", "terminal", "process"},
	},
	{
		userKeywords: []string{"git", "commit", "push", "pull", "branch", "diff", "status", "log", "repo", "repository", "merge"},
		toolKeywords: []string{"git", "repo", "commit", "diff", "shell", "bash", "command"},
	},
	{
		userKeywords: []string{"system", "cpu", "ram", "memory", "disk", "uptime", "battery", "gpu", "process", "processes", "port", "ports", "stats", "monitor", "health"},
		toolKeywords: []string{"system", "stats", "cpu", "memory", "disk", "uptime", "health", "monitor", "status", "process"},
	},
	{
		userKeywords: []string{"web", "internet", "search", "google", "url", "http", "https", "fetch", "browse", "website", "news", "weather", "latest", "online"},
		toolKeywords: []string{"web", "search", "fetch", "browse", "http", "url", "internet", "weather", "news"},
	},
	{
		userKeywords: []string{"remember", "memory", "recall", "forget", "note", "notes", "todo", "task", "tasks", "checklist", "remind", "reminder"},
		toolKeywords: []string{"memory", "remember", "recall", "note", "todo", "task", "remind", "knowledge", "rag"},
	},
	{
		userKeywords: []string{"email", "mail", "gmail", "calendar", "event", "meeting", "schedule", "message", "send", "slack", "chat"},
		toolKeywords: []string{"email", "mail", "gmail", "calendar", "event", "schedule", "message", "send", "chat"},
	},
	{
		userKeywords: []string{"osc", "vrchat", "avatar", "voice", "speak", "tts", "audio", "music", "play", "sound", "volume"},
		toolKeywords: []string{"osc", "vrchat", "avatar", "voice", "tts", "speak", "audio", "music", "play", "sound"},
	},
}

var pureChatSignals = map[string]bool{
	"explain": true, "define": true, "meaning": true, "concept": true,
	"theory": true, "difference": true, "compare": true, "summarize": true,
	"poem": true, "story": true, "joke": true, "hello": true, "hi": true,
	"hey": true, "thanks": true, "thank": true, "why": true, "how": true,
}

// Prune filters an OpenAI tools JSON array down to only the tools relevant to
// the conversation, returning (prunedJSON, keptCount, totalCount).
func (p *ToolPruner) Prune(messages []Message, rawTools json.RawMessage) (json.RawMessage, int, int) {
	if p == nil || !p.enabled || len(rawTools) == 0 || string(rawTools) == "null" {
		return rawTools, 0, 0
	}
	var rawItems []json.RawMessage
	if err := json.Unmarshal(rawTools, &rawItems); err != nil || len(rawItems) == 0 {
		return rawTools, 0, 0
	}
	total := len(rawItems)
	// Small tool lists don't benefit enough to risk pruning.
	if total <= 3 {
		return rawTools, total, total
	}

	// Collect any tool names already invoked in this conversation so an active
	// tool loop never loses a tool mid-workflow.
	activeTools := collectActiveToolNames(messages)
	promptText := recentUserPromptText(messages)
	userTokens := tokenizeWordSet(promptText)
	if len(userTokens) == 0 {
		return rawTools, total, total
	}

	// Determine which domain groups are triggered by the user prompt.
	boostedToolKeywords := make(map[string]bool)
	for _, g := range toolDomainGroups {
		for _, kw := range g.userKeywords {
			if userTokens[kw] {
				for _, tk := range g.toolKeywords {
					boostedToolKeywords[tk] = true
				}
				break
			}
		}
	}

	type scored struct {
		idx   int
		score int
	}
	scoredTools := make([]scored, 0, total)
	for i, raw := range rawItems {
		var t openAITool
		if json.Unmarshal(raw, &t) != nil {
			scoredTools = append(scoredTools, scored{idx: i, score: 1})
			continue
		}
		name := strings.TrimSpace(t.Function.Name)
		score := 0
		if activeTools[name] {
			score += 100
		}
		nameTokens := tokenizeWordSet(splitIdentifier(name))
		descTokens := tokenizeWordSet(t.Function.Description)

		for tok := range nameTokens {
			if len(tok) < 2 {
				continue
			}
			if userTokens[tok] {
				score += 10
			}
			if boostedToolKeywords[tok] {
				score += 4
			}
		}
		for tok := range descTokens {
			if len(tok) < 3 {
				continue
			}
			if userTokens[tok] {
				score += 3
			}
			if boostedToolKeywords[tok] {
				score += 1
			}
		}
		if score > 0 {
			scoredTools = append(scoredTools, scored{idx: i, score: score})
		}
	}

	// Zero matches + no active tool loop: if it looks like pure chat/Q&A,
	// drop all tools to save massive prefill tokens.
	if len(scoredTools) == 0 {
		if len(activeTools) == 0 && len(boostedToolKeywords) == 0 && looksLikePureChat(userTokens) {
			p.record(total, 0, len(rawTools), 0)
			return nil, 0, total
		}
		// Ambiguous prompt: keep original tools rather than breaking tool use.
		return rawTools, total, total
	}

	// Sort by descending score, then original index for determinism.
	sort.Slice(scoredTools, func(i, j int) bool {
		if scoredTools[i].score != scoredTools[j].score {
			return scoredTools[i].score > scoredTools[j].score
		}
		return scoredTools[i].idx < scoredTools[j].idx
	})
	limit := p.maxTools
	if limit > len(scoredTools) {
		limit = len(scoredTools)
	}
	selected := scoredTools[:limit]
	// Re-sort selected indices into original order so prompt prefixes stay stable
	// for KV cache reuse across turns.
	sort.Slice(selected, func(i, j int) bool {
		return selected[i].idx < selected[j].idx
	})

	if len(selected) == total {
		return rawTools, total, total
	}
	kept := make([]json.RawMessage, 0, len(selected))
	for _, s := range selected {
		kept = append(kept, rawItems[s.idx])
	}
	out, err := json.Marshal(kept)
	if err != nil {
		return rawTools, total, total
	}
	p.record(total, len(kept), len(rawTools), len(out))
	return out, len(kept), total
}

func (p *ToolPruner) record(total, kept, oldBytes, newBytes int) {
	dropped := total - kept
	if dropped <= 0 {
		return
	}
	savedTokens := int64(0)
	if oldBytes > newBytes {
		savedTokens = int64((oldBytes - newBytes + 3) / 4)
	}
	p.mu.Lock()
	p.requestsPruned++
	p.toolsDropped += int64(dropped)
	p.estTokensSaved += savedTokens
	p.mu.Unlock()
}

func collectActiveToolNames(messages []Message) map[string]bool {
	names := make(map[string]bool)
	for _, m := range messages {
		if m.Role == "tool" && m.Name != "" {
			names[m.Name] = true
		}
		if hasToolCalls(m.ToolCalls) {
			var calls []struct {
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			}
			if json.Unmarshal(m.ToolCalls, &calls) == nil {
				for _, c := range calls {
					if c.Function.Name != "" {
						names[c.Function.Name] = true
					}
				}
			}
		}
	}
	return names
}

func recentUserPromptText(messages []Message) string {
	var parts []string
	for i := len(messages) - 1; i >= 0 && len(parts) < 2; i-- {
		if messages[i].Role == "user" && strings.TrimSpace(messages[i].Content) != "" {
			parts = append(parts, messages[i].Content)
			if len(messages[i].Content) >= 24 {
				break
			}
		}
	}
	return strings.Join(parts, " ")
}

func looksLikePureChat(tokens map[string]bool) bool {
	if len(tokens) <= 3 {
		return true
	}
	for tok := range tokens {
		if pureChatSignals[tok] {
			return true
		}
	}
	return false
}

func splitIdentifier(name string) string {
	var b strings.Builder
	for i, r := range name {
		if r == '_' || r == '-' || r == '.' || r == '/' {
			b.WriteByte(' ')
			continue
		}
		if i > 0 && unicode.IsUpper(r) {
			b.WriteByte(' ')
		}
		b.WriteRune(unicode.ToLower(r))
	}
	return b.String()
}

func tokenizeWordSet(s string) map[string]bool {
	out := make(map[string]bool)
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			out[cur.String()] = true
			cur.Reset()
		}
	}
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return out
}
