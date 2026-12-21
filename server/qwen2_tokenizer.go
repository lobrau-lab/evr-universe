package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

const (
	qwen2TokenizerBackendName = "pure-go-qwen2-bpe"
	qwen2TokenizerVersion     = "0.1.0"
	qwen2DefaultSystemPrompt  = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)

type qwen2AddedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type qwen2MergePair struct {
	a string
	b string
}

// Qwen2Tokenizer is a pure-Go byte-level BPE tokenizer implementing the exact
// Qwen2 tokenizer.json pipeline (NFC normalizer, explicit Qwen2 pre-tokenizer
// supporting the \s+(?!\S) negative lookahead without RE2, byte-level BPE,
// added/special tokens, ByteLevel decode, and Qwen2 ChatML template).
type Qwen2Tokenizer struct {
	modelDir            string
	vocab               map[string]int
	idToToken           map[int]string
	merges              map[qwen2MergePair]int
	addedTokens         []qwen2AddedToken // sorted longest-first for greedy literal match
	addedByID           map[int]qwen2AddedToken
	specialByContent    map[string]int
	specialIDs          map[int]bool
	vocabSize           int
	modelVocabSize      int
	eosToken            string
	eosTokenID          int
	padToken            string
	padTokenID          int
	chatTemplateRaw     string
	tokenizerJSONSHA256 string
	tokenizerCfgSHA256  string
	chatTemplateSHA256  string
	combinedHash        string

	byteToRune [256]rune
	runeToByte map[rune]byte

	cacheMu sync.RWMutex
	bpeMem  map[string][]int
}

// Qwen2ChatToolCall mirrors the assistant tool_calls shape in chat_template.jinja.
type Qwen2ChatToolCall struct {
	Function *Qwen2ChatFunction `json:"function,omitempty"`
	Name     string             `json:"name,omitempty"`
	Args     any                `json:"arguments,omitempty"`
}

// Qwen2ChatFunction holds a tool function name and arguments.
type Qwen2ChatFunction struct {
	Name string `json:"name"`
	Args any    `json:"arguments"`
}

// Qwen2ChatMessage mirrors the chat_template.jinja message structure.
type Qwen2ChatMessage struct {
	Role      string              `json:"role"`
	Content   string              `json:"content"`
	ToolCalls []Qwen2ChatToolCall `json:"tool_calls,omitempty"`
}

func buildByteLevelTables() ([256]rune, map[rune]byte) {
	var b2r [256]rune
	r2b := make(map[rune]byte, 256)
	var direct [256]bool
	for b := int('!'); b <= int('~'); b++ {
		direct[b] = true
	}
	for b := 0xA1; b <= 0xAC; b++ {
		direct[b] = true
	}
	for b := 0xAE; b <= 0xFF; b++ {
		direct[b] = true
	}
	extra := rune(256)
	for b := 0; b < 256; b++ {
		var r rune
		if direct[b] {
			r = rune(b)
		} else {
			r = extra
			extra++
		}
		b2r[b] = r
		r2b[r] = byte(b)
	}
	return b2r, r2b
}

func sha256HexBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func readRegularFileNoSymlink(path string) ([]byte, error) {
	st, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if st.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%s is a symlink", path)
	}
	if !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", path)
	}
	return os.ReadFile(path)
}

// LoadQwen2Tokenizer loads and validates a Qwen2 tokenizer from modelDir
// (requiring tokenizer.json, tokenizer_config.json, and config.json).
func LoadQwen2Tokenizer(modelDir string) (*Qwen2Tokenizer, error) {
	cleanDir := filepath.Clean(modelDir)
	tokJSONBytes, err := readRegularFileNoSymlink(filepath.Join(cleanDir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("read tokenizer.json: %w", err)
	}
	tokCfgBytes, err := readRegularFileNoSymlink(filepath.Join(cleanDir, "tokenizer_config.json"))
	if err != nil {
		return nil, fmt.Errorf("read tokenizer_config.json: %w", err)
	}
	modelCfgBytes, err := readRegularFileNoSymlink(filepath.Join(cleanDir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("read config.json: %w", err)
	}

	var rawTok struct {
		AddedTokens []qwen2AddedToken `json:"added_tokens"`
		Normalizer  struct {
			Type string `json:"type"`
		} `json:"normalizer"`
		Model struct {
			Type   string            `json:"type"`
			Vocab  map[string]int    `json:"vocab"`
			Merges []json.RawMessage `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(tokJSONBytes, &rawTok); err != nil {
		return nil, fmt.Errorf("parse tokenizer.json: %w", err)
	}
	if !strings.EqualFold(rawTok.Model.Type, "BPE") {
		return nil, fmt.Errorf("unsupported tokenizer model type %q (expected BPE)", rawTok.Model.Type)
	}
	if rawTok.Normalizer.Type != "" && rawTok.Normalizer.Type != "NFC" {
		return nil, fmt.Errorf("unsupported normalizer type %q (expected NFC)", rawTok.Normalizer.Type)
	}
	if len(rawTok.Model.Vocab) == 0 {
		return nil, errors.New("tokenizer.json contains empty vocab")
	}

	var tokCfg map[string]any
	if err := json.Unmarshal(tokCfgBytes, &tokCfg); err != nil {
		return nil, fmt.Errorf("parse tokenizer_config.json: %w", err)
	}

	var modelCfg struct {
		VocabSize int `json:"vocab_size"`
	}
	if err := json.Unmarshal(modelCfgBytes, &modelCfg); err != nil {
		return nil, fmt.Errorf("parse config.json: %w", err)
	}

	chatTmplBytes, chatErr := readRegularFileNoSymlink(filepath.Join(cleanDir, "chat_template.jinja"))
	chatTmplRaw := ""
	chatTmplSHA := ""
	if chatErr == nil {
		chatTmplRaw = string(chatTmplBytes)
		chatTmplSHA = sha256HexBytes(chatTmplBytes)
	} else if ct, ok := tokCfg["chat_template"].(string); ok && strings.TrimSpace(ct) != "" {
		chatTmplRaw = ct
		chatTmplSHA = sha256HexBytes([]byte(ct))
	}

	merges := make(map[qwen2MergePair]int, len(rawTok.Model.Merges))
	for rank, rawEntry := range rawTok.Model.Merges {
		var s string
		if err := json.Unmarshal(rawEntry, &s); err == nil {
			idx := strings.IndexByte(s, ' ')
			if idx <= 0 || idx >= len(s)-1 {
				return nil, fmt.Errorf("invalid merge rule at rank %d: %q", rank, s)
			}
			merges[qwen2MergePair{a: s[:idx], b: s[idx+1:]}] = rank
			continue
		}
		var pair []string
		if err := json.Unmarshal(rawEntry, &pair); err == nil && len(pair) == 2 {
			merges[qwen2MergePair{a: pair[0], b: pair[1]}] = rank
			continue
		}
		return nil, fmt.Errorf("invalid merge rule format at rank %d", rank)
	}

	idToToken := make(map[int]string, len(rawTok.Model.Vocab)+len(rawTok.AddedTokens))
	for tokStr, id := range rawTok.Model.Vocab {
		idToToken[id] = tokStr
	}

	added := make([]qwen2AddedToken, 0, len(rawTok.AddedTokens))
	addedByID := make(map[int]qwen2AddedToken, len(rawTok.AddedTokens))
	specialByContent := make(map[string]int, len(rawTok.AddedTokens))
	specialIDs := make(map[int]bool, len(rawTok.AddedTokens))
	for _, at := range rawTok.AddedTokens {
		if at.Content == "" {
			continue
		}
		if at.SingleWord || at.LStrip || at.RStrip || at.Normalized {
			return nil, fmt.Errorf("unsupported added_token flags on %q", at.Content)
		}
		added = append(added, at)
		addedByID[at.ID] = at
		idToToken[at.ID] = at.Content
		specialByContent[at.Content] = at.ID
		if at.Special {
			specialIDs[at.ID] = true
		}
	}
	// Longest-first ordering ensures deterministic greedy matching of added tokens.
	sort.Slice(added, func(i, j int) bool {
		if len(added[i].Content) != len(added[j].Content) {
			return len(added[i].Content) > len(added[j].Content)
		}
		return added[i].ID < added[j].ID
	})

	eosTok := extractTokenString(tokCfg["eos_token"])
	padTok := extractTokenString(tokCfg["pad_token"])
	eosID := -1
	if id, ok := specialByContent[eosTok]; ok {
		eosID = id
	} else if id, ok := rawTok.Model.Vocab[eosTok]; ok {
		eosID = id
	}
	padID := -1
	if id, ok := specialByContent[padTok]; ok {
		padID = id
	} else if id, ok := rawTok.Model.Vocab[padTok]; ok {
		padID = id
	}

	cfgInfo, _ := ValidateMLXConfig(cleanDir)
	tokInfo := InspectMLXTokenizer(cleanDir, cfgInfo)
	b2r, r2b := buildByteLevelTables()

	return &Qwen2Tokenizer{
		modelDir:            cleanDir,
		vocab:               rawTok.Model.Vocab,
		idToToken:           idToToken,
		merges:              merges,
		addedTokens:         added,
		addedByID:           addedByID,
		specialByContent:    specialByContent,
		specialIDs:          specialIDs,
		vocabSize:           len(idToToken),
		modelVocabSize:      modelCfg.VocabSize,
		eosToken:            eosTok,
		eosTokenID:          eosID,
		padToken:            padTok,
		padTokenID:          padID,
		chatTemplateRaw:     chatTmplRaw,
		tokenizerJSONSHA256: sha256HexBytes(tokJSONBytes),
		tokenizerCfgSHA256:  sha256HexBytes(tokCfgBytes),
		chatTemplateSHA256:  chatTmplSHA,
		combinedHash:        tokInfo.TokenizerHash,
		byteToRune:          b2r,
		runeToByte:          r2b,
		bpeMem:              make(map[string][]int, 4096),
	}, nil
}

// TokenID returns the ID for an added or base vocab token.
func (t *Qwen2Tokenizer) TokenID(content string) (int, bool) {
	if id, ok := t.specialByContent[content]; ok {
		return id, true
	}
	id, ok := t.vocab[content]
	return id, ok
}

// Encode encodes text to token IDs using exact Qwen2 behavior:
// 1. Split non-normalized added tokens verbatim
// 2. NFC-normalize each ordinary text span
// 3. Apply explicit Qwen2 pre-tokenizer (with \s+(?!\S) lookahead)
// 4. ByteLevel encode each piece and run BPE merges
func (t *Qwen2Tokenizer) Encode(text string) []int {
	if text == "" {
		return []int{}
	}
	out := make([]int, 0, len(text)/3+8)
	pos := 0
	spanStart := 0

	for pos < len(text) {
		matched := false
		for _, at := range t.addedTokens {
			if strings.HasPrefix(text[pos:], at.Content) {
				if pos > spanStart {
					t.encodeOrdinarySpan(text[spanStart:pos], &out)
				}
				out = append(out, at.ID)
				pos += len(at.Content)
				spanStart = pos
				matched = true
				break
			}
		}
		if !matched {
			_, sz := utf8.DecodeRuneInString(text[pos:])
			if sz <= 0 {
				sz = 1
			}
			pos += sz
		}
	}
	if spanStart < len(text) {
		t.encodeOrdinarySpan(text[spanStart:], &out)
	}
	return out
}

func (t *Qwen2Tokenizer) encodeOrdinarySpan(span string, out *[]int) {
	if span == "" {
		return
	}
	normalized := normalizeNFC(span)
	pieces := qwen2PreTokenize(normalized)
	for _, piece := range pieces {
		ids := t.bpeEncodePiece(piece)
		*out = append(*out, ids...)
	}
}

// qwen2PreTokenize implements the exact Qwen2 Split regex without Go RE2:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
func qwen2PreTokenize(s string) []string {
	runes := []rune(s)
	n := len(runes)
	out := make([]string, 0, n/4+4)

	i := 0
	for i < n {
		// 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
		if end := matchQwen2Contraction(runes, i); end > i {
			out = append(out, string(runes[i:end]))
			i = end
			continue
		}

		r := runes[i]

		// 2. [^\r\n\p{L}\p{N}]?\p{L}+
		if unicode.IsLetter(r) {
			j := i + 1
			for j < n && unicode.IsLetter(runes[j]) {
				j++
			}
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}
		if r != '\r' && r != '\n' && !unicode.IsNumber(r) && i+1 < n && unicode.IsLetter(runes[i+1]) {
			j := i + 2
			for j < n && unicode.IsLetter(runes[j]) {
				j++
			}
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}

		// 3. \p{N}
		if unicode.IsNumber(r) {
			out = append(out, string(runes[i:i+1]))
			i++
			continue
		}

		// 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
		if r == ' ' && i+1 < n && isQwen2Other(runes[i+1]) {
			j := i + 2
			for j < n && isQwen2Other(runes[j]) {
				j++
			}
			for j < n && (runes[j] == '\r' || runes[j] == '\n') {
				j++
			}
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}
		if isQwen2Other(r) {
			j := i + 1
			for j < n && isQwen2Other(runes[j]) {
				j++
			}
			for j < n && (runes[j] == '\r' || runes[j] == '\n') {
				j++
			}
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}

		// 5. \s*[\r\n]+
		if unicode.IsSpace(r) {
			j := i
			lastNewline := -1
			for j < n && unicode.IsSpace(runes[j]) {
				if runes[j] == '\r' || runes[j] == '\n' {
					lastNewline = j
				}
				j++
			}
			if lastNewline >= i {
				end := lastNewline + 1
				out = append(out, string(runes[i:end]))
				i = end
				continue
			}

			// 6. \s+(?!\S)
			if j == n {
				// All remaining runes are whitespace (no \S follows).
				out = append(out, string(runes[i:j]))
				i = j
				continue
			}
			if j-i > 1 {
				// Multiple spaces before a non-space: consume all except the last one.
				end := j - 1
				out = append(out, string(runes[i:end]))
				i = end
				continue
			}

			// 7. \s+ (single space before \S)
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}

		// Fallback safety: advance by one rune.
		out = append(out, string(runes[i:i+1]))
		i++
	}
	return out
}

func isQwen2Other(r rune) bool {
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

func matchQwen2Contraction(runes []rune, i int) int {
	n := len(runes)
	if runes[i] != '\'' || i+1 >= n {
		return i
	}
	c1 := unicode.ToLower(runes[i+1])
	if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
		return i + 2
	}
	if i+2 < n {
		c2 := unicode.ToLower(runes[i+2])
		if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
			return i + 3
		}
	}
	return i
}

func (t *Qwen2Tokenizer) bpeEncodePiece(piece string) []int {
	t.cacheMu.RLock()
	if cached, ok := t.bpeMem[piece]; ok {
		t.cacheMu.RUnlock()
		return cached
	}
	t.cacheMu.RUnlock()

	raw := []byte(piece)
	word := make([]string, len(raw))
	for i, b := range raw {
		word[i] = string(t.byteToRune[b])
	}

	for len(word) > 1 {
		bestRank := -1
		bestIdx := -1
		for i := 0; i < len(word)-1; i++ {
			if rank, ok := t.merges[qwen2MergePair{a: word[i], b: word[i+1]}]; ok {
				if bestRank == -1 || rank < bestRank {
					bestRank = rank
					bestIdx = i
				}
			}
		}
		if bestIdx == -1 {
			break
		}
		merged := word[bestIdx] + word[bestIdx+1]
		next := make([]string, 0, len(word)-1)
		i := 0
		for i < len(word) {
			if i < len(word)-1 && word[i] == word[bestIdx] && word[i+1] == word[bestIdx+1] {
				next = append(next, merged)
				i += 2
			} else {
				next = append(next, word[i])
				i++
			}
		}
		word = next
	}

	ids := make([]int, 0, len(word))
	for _, sym := range word {
		if id, ok := t.vocab[sym]; ok {
			ids = append(ids, id)
		}
	}

	if len(piece) <= 64 {
		t.cacheMu.Lock()
		if len(t.bpeMem) < 65536 {
			t.bpeMem[piece] = ids
		}
		t.cacheMu.Unlock()
	}
	return ids
}

// Decode decodes token IDs back to UTF-8 text matching ByteLevel decoder behavior.
func (t *Qwen2Tokenizer) Decode(ids []int, skipSpecialTokens bool) string {
	var out strings.Builder
	var byteBuf []byte

	flushBytes := func() {
		if len(byteBuf) == 0 {
			return
		}
		out.WriteString(bytesToValidUTF8Replace(byteBuf))
		byteBuf = byteBuf[:0]
	}

	for _, id := range ids {
		if at, isAdded := t.addedByID[id]; isAdded {
			if skipSpecialTokens && at.Special {
				continue
			}
			flushBytes()
			out.WriteString(at.Content)
			continue
		}
		tok, ok := t.idToToken[id]
		if !ok {
			continue
		}
		for _, r := range tok {
			if b, ok := t.runeToByte[r]; ok {
				byteBuf = append(byteBuf, b)
			} else {
				flushBytes()
				out.WriteRune(r)
			}
		}
	}
	flushBytes()
	return out.String()
}

func bytesToValidUTF8Replace(raw []byte) string {
	if utf8.Valid(raw) {
		return string(raw)
	}
	var b strings.Builder
	for i := 0; i < len(raw); {
		r, sz := utf8.DecodeRune(raw[i:])
		if r == utf8.RuneError && sz == 1 {
			b.WriteRune(utf8.RuneError)
			i++
		} else {
			b.WriteRune(r)
			i += sz
		}
	}
	return b.String()
}

// ApplyChatTemplate formats messages and optional tools using the exact
// evr-qwen/chat_template.jinja specification.
func (t *Qwen2Tokenizer) ApplyChatTemplate(messages []Qwen2ChatMessage, tools []json.RawMessage, addGenerationPrompt bool) (string, error) {
	if strings.TrimSpace(t.chatTemplateRaw) == "" {
		return "", errors.New("chat template is missing")
	}
	if len(messages) == 0 {
		return "", nil
	}

	var b strings.Builder
	firstIsSystem := messages[0].Role == "system"
	sysContent := qwen2DefaultSystemPrompt
	if firstIsSystem {
		sysContent = messages[0].Content
	}

	b.WriteString("<|im_start|>system\n")
	b.WriteString(sysContent)
	if len(tools) > 0 {
		b.WriteString("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		for _, tool := range tools {
			js, err := formatRawPythonToJSON(tool)
			if err != nil {
				return "", fmt.Errorf("marshal tool schema: %w", err)
			}
			b.WriteString("\n")
			b.WriteString(js)
		}
		b.WriteString("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
	}
	b.WriteString("<|im_end|>\n")

	for i, msg := range messages {
		role := msg.Role
		content := msg.Content
		hasToolCalls := len(msg.ToolCalls) > 0

		if i == 0 && role == "system" {
			continue
		}
		if role == "user" || role == "system" || (role == "assistant" && !hasToolCalls) {
			b.WriteString("<|im_start|>")
			b.WriteString(role)
			b.WriteString("\n")
			b.WriteString(content)
			b.WriteString("<|im_end|>\n")
		} else if role == "assistant" {
			b.WriteString("<|im_start|>")
			b.WriteString(role)
			if content != "" {
				b.WriteString("\n")
				b.WriteString(content)
			}
			for _, tc := range msg.ToolCalls {
				name := tc.Name
				args := tc.Args
				if tc.Function != nil {
					name = tc.Function.Name
					args = tc.Function.Args
				}
				b.WriteString("\n<tool_call>\n{\"name\": \"")
				b.WriteString(name)
				b.WriteString("\", \"arguments\": ")
				if argStr, ok := args.(string); ok {
					b.WriteString(argStr)
				} else {
					js, err := marshalPythonToJSON(args)
					if err != nil {
						return "", fmt.Errorf("marshal tool_call arguments: %w", err)
					}
					b.WriteString(js)
				}
				b.WriteString("}\n</tool_call>")
			}
			b.WriteString("<|im_end|>\n")
		} else if role == "tool" {
			if i == 0 || messages[i-1].Role != "tool" {
				b.WriteString("<|im_start|>user")
			}
			b.WriteString("\n<tool_response>\n")
			b.WriteString(content)
			b.WriteString("\n</tool_response>")
			if i == len(messages)-1 || messages[i+1].Role != "tool" {
				b.WriteString("<|im_end|>\n")
			}
		}
	}

	if addGenerationPrompt {
		b.WriteString("<|im_start|>assistant\n")
	}
	return b.String(), nil
}

// formatRawPythonToJSON preserves exact JSON key insertion order from raw JSON
// bytes while reproducing Jinja2/Python `tojson` spacing (", " and ": ").
func formatRawPythonToJSON(raw json.RawMessage) (string, error) {
	var compactBuf bytes.Buffer
	if err := json.Compact(&compactBuf, raw); err != nil {
		return "", err
	}
	return addPythonJSONSpacing(compactBuf.Bytes()), nil
}

// marshalPythonToJSON reproduces Jinja2/Python `tojson` spacing (", " and ": ")
// without HTML escaping (<, >, &).
func marshalPythonToJSON(v any) (string, error) {
	if raw, ok := v.(json.RawMessage); ok {
		return formatRawPythonToJSON(raw)
	}
	var rawBuf bytes.Buffer
	enc := json.NewEncoder(&rawBuf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", err
	}
	return addPythonJSONSpacing(bytes.TrimSpace(rawBuf.Bytes())), nil
}

func addPythonJSONSpacing(compact []byte) string {
	var out strings.Builder
	inString := false
	escaped := false
	for _, c := range compact {
		if inString {
			out.WriteByte(c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inString = false
			}
			continue
		}
		switch c {
		case '"':
			inString = true
			out.WriteByte(c)
		case ':':
			out.WriteString(": ")
		case ',':
			out.WriteString(", ")
		default:
			out.WriteByte(c)
		}
	}
	return out.String()
}
