package main

import (
	"strings"
	"unicode/utf8"
)

// Qwen2StopConfig defines EOS, special stop tokens, and caller-supplied stop
// sequences for incremental Qwen2 streaming decode.
type Qwen2StopConfig struct {
	StopTokenIDs       []int
	StopStrings        []string
	SkipSpecialTokens  bool
	EmitStopSpecialDbg bool
}

// DefaultQwen2StopConfig returns the standard Qwen2 stop configuration
// including EOS, <|im_end|>, and <|endoftext|>.
func DefaultQwen2StopConfig(tok *Qwen2Tokenizer) Qwen2StopConfig {
	ids := make([]int, 0, 4)
	seen := make(map[int]bool)
	addID := func(id int) {
		if id >= 0 && !seen[id] {
			seen[id] = true
			ids = append(ids, id)
		}
	}
	if tok != nil {
		for _, lit := range []string{"<|im_end|>", "<|endoftext|>"} {
			if id, ok := tok.TokenID(lit); ok {
				addID(id)
			}
		}
		if tok.eosToken != "" {
			if id, ok := tok.TokenID(tok.eosToken); ok {
				addID(id)
			}
		}
	}
	return Qwen2StopConfig{
		StopTokenIDs:      ids,
		StopStrings:       []string{"<|im_end|>", "<|endoftext|>"},
		SkipSpecialTokens: true,
	}
}

// Qwen2IncrementalDecoder performs UTF-8-safe byte-level BPE incremental
// detokenization with a minimal bounded holdback buffer so stop strings split
// across multiple tokens are detected without leaking partial stop prefixes.
type Qwen2IncrementalDecoder struct {
	tok               *Qwen2Tokenizer
	stopTokenSet      map[int]bool
	stopStrings       []string
	maxStopLen        int
	skipSpecialTokens bool

	pendingBytes []byte
	pendingText  string
	stopped      bool
	matchedStop  string
}

// NewQwen2IncrementalDecoder constructs a stateful incremental decoder for one
// generation stream.
func NewQwen2IncrementalDecoder(tok *Qwen2Tokenizer, cfg Qwen2StopConfig) *Qwen2IncrementalDecoder {
	stopIDs := make(map[int]bool, len(cfg.StopTokenIDs))
	for _, id := range cfg.StopTokenIDs {
		if id >= 0 {
			stopIDs[id] = true
		}
	}
	var stops []string
	seenStr := make(map[string]bool)
	maxLen := 0
	for _, s := range cfg.StopStrings {
		if s == "" || seenStr[s] {
			continue
		}
		seenStr[s] = true
		stops = append(stops, s)
		if len(s) > maxLen {
			maxLen = len(s)
		}
	}
	return &Qwen2IncrementalDecoder{
		tok:               tok,
		stopTokenSet:      stopIDs,
		stopStrings:       stops,
		maxStopLen:        maxLen,
		skipSpecialTokens: cfg.SkipSpecialTokens,
	}
}

// PushToken ingests a single generated token ID and returns:
//   - emit:    valid UTF-8 text safe to emit immediately to the caller
//   - stopped: true if an EOS/stop token or stop string was matched
//   - matched: the matched stop string or token reason (for diagnostics)
func (d *Qwen2IncrementalDecoder) PushToken(tokenID int) (emit string, stopped bool, matched string) {
	if d.stopped {
		return "", true, d.matchedStop
	}
	if d.stopTokenSet[tokenID] {
		d.stopped = true
		d.matchedStop = "stop_token"
		// Flush any valid non-stop pending text held back before this stop token.
		safe := d.flushFinalPendingText()
		return safe, true, d.matchedStop
	}

	if d.tok != nil {
		if at, isAdded := d.tok.addedByID[tokenID]; isAdded {
			if d.skipSpecialTokens && at.Special {
				return "", false, ""
			}
			// Flush complete bytes before appending special/added literal text.
			d.drainCompleteUTF8()
			d.pendingText += at.Content
		} else if piece, ok := d.tok.idToToken[tokenID]; ok {
			for _, r := range piece {
				if b, ok := d.tok.runeToByte[r]; ok {
					d.pendingBytes = append(d.pendingBytes, b)
				} else {
					d.drainCompleteUTF8()
					d.pendingText += string(r)
				}
			}
			d.drainCompleteUTF8()
		}
	}

	return d.evaluateHoldback()
}

// PushRawBytes feeds raw bytes directly (useful for unit testing UTF-8 split
// boundaries and stop-string holdback independently of a full vocab file).
func (d *Qwen2IncrementalDecoder) PushRawBytes(raw []byte) (emit string, stopped bool, matched string) {
	if d.stopped {
		return "", true, d.matchedStop
	}
	d.pendingBytes = append(d.pendingBytes, raw...)
	d.drainCompleteUTF8()
	return d.evaluateHoldback()
}

// Flush drains any remaining valid pending text at generation completion
// (e.g., max_tokens or cancellation). Incomplete trailing UTF-8 bytes at EOF
// are replaced with U+FFFD rather than emitting invalid UTF-8.
func (d *Qwen2IncrementalDecoder) Flush() string {
	if d.stopped {
		return ""
	}
	return d.flushFinalPendingText()
}

func (d *Qwen2IncrementalDecoder) flushFinalPendingText() string {
	if len(d.pendingBytes) > 0 {
		d.pendingText += bytesToValidUTF8Replace(d.pendingBytes)
		d.pendingBytes = d.pendingBytes[:0]
	}
	out := d.pendingText
	d.pendingText = ""
	return out
}

// drainCompleteUTF8 moves all complete UTF-8 runes (and definitively invalid
// non-prefix bytes) from pendingBytes into pendingText, holding back ONLY a
// valid incomplete trailing UTF-8 sequence (1..3 bytes) until more bytes arrive.
func (d *Qwen2IncrementalDecoder) drainCompleteUTF8() {
	if len(d.pendingBytes) == 0 {
		return
	}
	var out strings.Builder
	i := 0
	n := len(d.pendingBytes)
	for i < n {
		b := d.pendingBytes[i]
		if b < 0x80 {
			out.WriteByte(b)
			i++
			continue
		}
		if utf8.FullRune(d.pendingBytes[i:]) {
			r, sz := utf8.DecodeRune(d.pendingBytes[i:])
			if r == utf8.RuneError && sz == 1 {
				out.WriteRune(utf8.RuneError)
				i++
			} else {
				out.WriteRune(r)
				i += sz
			}
			continue
		}
		// Check whether remaining bytes could still be a valid UTF-8 prefix.
		if isValidIncompleteUTF8Prefix(d.pendingBytes[i:]) {
			break
		}
		// Definitively invalid lead/continuation byte: replace immediately so
		// we never stall on corrupted streams.
		out.WriteRune(utf8.RuneError)
		i++
	}
	if out.Len() > 0 {
		d.pendingText += out.String()
	}
	if i > 0 {
		remaining := n - i
		copy(d.pendingBytes, d.pendingBytes[i:])
		d.pendingBytes = d.pendingBytes[:remaining]
	}
}

// isValidIncompleteUTF8Prefix reports whether b (len 1..3) is the valid start
// of a multi-byte UTF-8 sequence that is merely waiting for trailing bytes.
func isValidIncompleteUTF8Prefix(b []byte) bool {
	n := len(b)
	if n == 0 || n >= 4 {
		return false
	}
	b0 := b[0]
	var expected int
	switch {
	case b0 >= 0xC2 && b0 <= 0xDF:
		expected = 2
	case b0 >= 0xE0 && b0 <= 0xEF:
		expected = 3
	case b0 >= 0xF0 && b0 <= 0xF4:
		expected = 4
	default:
		return false
	}
	if n >= expected {
		return false
	}
	for i := 1; i < n; i++ {
		if b[i]&0xC0 != 0x80 {
			return false
		}
	}
	// Reject overlong / surrogate prefixes early.
	if n >= 2 {
		b1 := b[1]
		if b0 == 0xE0 && b1 < 0xA0 {
			return false
		}
		if b0 == 0xED && b1 >= 0xA0 {
			return false
		}
		if b0 == 0xF0 && b1 < 0x90 {
			return false
		}
		if b0 == 0xF4 && b1 >= 0x90 {
			return false
		}
	}
	return true
}

// evaluateHoldback checks pendingText for full stop-string matches and flushes
// the longest safe prefix that cannot be part of any configured stop string.
func (d *Qwen2IncrementalDecoder) evaluateHoldback() (string, bool, string) {
	if len(d.stopStrings) == 0 {
		out := d.pendingText
		d.pendingText = ""
		return out, false, ""
	}

	// 1. Check for earliest complete stop-string match.
	bestIdx := -1
	bestStop := ""
	for _, stop := range d.stopStrings {
		if idx := strings.Index(d.pendingText, stop); idx >= 0 {
			if bestIdx == -1 || idx < bestIdx {
				bestIdx = idx
				bestStop = stop
			}
		}
	}
	if bestIdx >= 0 {
		emit := d.pendingText[:bestIdx]
		d.pendingText = ""
		d.pendingBytes = d.pendingBytes[:0]
		d.stopped = true
		d.matchedStop = bestStop
		return emit, true, bestStop
	}

	// 2. Compute minimal holdback: longest suffix of pendingText that is a
	// proper prefix of any configured stop string (bounded by maxStopLen-1).
	hold := longestStopPrefixSuffix(d.pendingText, d.stopStrings, d.maxStopLen-1)
	if hold == 0 {
		out := d.pendingText
		d.pendingText = ""
		return out, false, ""
	}
	cut := len(d.pendingText) - hold
	// Ensure cut never splits a UTF-8 rune.
	for cut > 0 && !utf8.RuneStart(d.pendingText[cut]) {
		cut--
	}
	if cut == 0 {
		return "", false, ""
	}
	emit := d.pendingText[:cut]
	d.pendingText = d.pendingText[cut:]
	return emit, false, ""
}

func longestStopPrefixSuffix(text string, stops []string, maxHold int) int {
	if text == "" || maxHold <= 0 {
		return 0
	}
	limit := len(text)
	if limit > maxHold {
		limit = maxHold
	}
	for l := limit; l > 0; l-- {
		suffix := text[len(text)-l:]
		for _, stop := range stops {
			if len(stop) > l && strings.HasPrefix(stop, suffix) {
				return l
			}
		}
	}
	return 0
}
