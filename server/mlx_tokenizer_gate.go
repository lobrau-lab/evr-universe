package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
)

const (
	TokenizerStatusVerified         = "verified"
	TokenizerStatusMismatch         = "mismatch"
	TokenizerStatusUnsupported      = "unsupported"
	TokenizerStatusMissingReference = "missing_reference"
)

// MLXTokenizerCompatResult records golden-vector verification and compatibility
// state for a native MLX tokenizer candidate.
type MLXTokenizerCompatResult struct {
	TokenizerHash           string `json:"tokenizer_hash"`
	TokenizerBackend        string `json:"tokenizer_backend"`
	TokenizerVersion        string `json:"tokenizer_version"`
	ReferenceVectorsVersion string `json:"reference_vectors_version"`
	EncodeParity            bool   `json:"encode_parity"`
	DecodeParity            bool   `json:"decode_parity"`
	ChatTemplateParity      bool   `json:"chat_template_parity"`
	Status                  string `json:"status"`
	FailureReason           string `json:"failure_reason,omitempty"`
}

// Qwen2GoldenTextVector is one encode/decode reference vector from the Python oracle.
type Qwen2GoldenTextVector struct {
	ID                 string `json:"id"`
	Category           string `json:"category"`
	Input              string `json:"input"`
	NormalizedNFC      string `json:"normalized_nfc"`
	TokenIDs           []int  `json:"token_ids"`
	AttentionMask      []int  `json:"attention_mask"`
	DecodedKeepSpecial string `json:"decoded_keep_special"`
	DecodedSkipSpecial string `json:"decoded_skip_special"`
}

// Qwen2GoldenChatVector is one chat-template reference vector from the Python oracle.
type Qwen2GoldenChatVector struct {
	ID                  string             `json:"id"`
	AddGenerationPrompt bool               `json:"add_generation_prompt"`
	Messages            []Qwen2ChatMessage `json:"messages"`
	Tools               []json.RawMessage  `json:"tools"`
	Rendered            string             `json:"rendered"`
	TokenIDs            []int              `json:"token_ids"`
	AttentionMask       []int              `json:"attention_mask"`
}

// Qwen2GoldenVectorFile is the versioned golden-vector file produced by
// scripts/generate_qwen2_tokenizer_vectors.py.
type Qwen2GoldenVectorFile struct {
	ReferenceVectorsVersion string `json:"reference_vectors_version"`
	ModelID                 string `json:"model_id"`
	Architecture            string `json:"architecture"`
	VocabSize               int    `json:"vocab_size"`
	TokenizerVocabLen       int    `json:"tokenizer_vocab_len"`
	TokenizerJSONSHA256     string `json:"tokenizer_json_sha256"`
	TokenizerConfigSHA256   string `json:"tokenizer_config_sha256"`
	ChatTemplateSHA256      string `json:"chat_template_sha256"`
	CombinedTokenizerHash   string `json:"combined_tokenizer_hash"`
	SpecialTokens           struct {
		EOSToken    string `json:"eos_token"`
		EOSTokenID  int    `json:"eos_token_id"`
		PadToken    string `json:"pad_token"`
		PadTokenID  int    `json:"pad_token_id"`
		ImStartID   int    `json:"im_start_id"`
		ImEndID     int    `json:"im_end_id"`
		EndoftextID int    `json:"endoftext_id"`
	} `json:"special_tokens"`
	TextVectors []Qwen2GoldenTextVector `json:"text_vectors"`
	ChatVectors []Qwen2GoldenChatVector `json:"chat_vectors"`
}

// Qwen2TokenizerContract defines the hard model contract invariants required
// before native MLX generation is allowed to start.
type Qwen2TokenizerContract struct {
	ExpectedTokenizerHash string
	ExpectedVocabSize     int
	ExpectedImStartID     int
	ExpectedImEndID       int
	ExpectedEndoftextID   int
	ExpectedEOSTokenID    int
	ExpectedPadTokenID    int
}

// DefaultEvrQwenTokenizerContract returns the locked Phase 3B-A contract for
// /Users/tk/projects/models/evr-qwen.
func DefaultEvrQwenTokenizerContract() Qwen2TokenizerContract {
	return Qwen2TokenizerContract{
		ExpectedTokenizerHash: "sha256:db50313ab5ff54648fe77fcb53d08dfdc3cc538d350c571222d6c53bab58fd63",
		ExpectedVocabSize:     152064,
		ExpectedImStartID:     151644,
		ExpectedImEndID:       151645,
		ExpectedEndoftextID:   151643,
		ExpectedEOSTokenID:    151645,
		ExpectedPadTokenID:    151643,
	}
}

// LoadQwen2GoldenVectors reads and parses a versioned golden-vector file.
func LoadQwen2GoldenVectors(path string) (*Qwen2GoldenVectorFile, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc Qwen2GoldenVectorFile
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("parse golden vectors: %w", err)
	}
	if strings.TrimSpace(doc.ReferenceVectorsVersion) == "" || len(doc.TextVectors) == 0 {
		return nil, errors.New("golden vector file is incomplete")
	}
	return &doc, nil
}

// VerifyQwen2Tokenizer evaluates a loaded Qwen2Tokenizer against the versioned
// golden vectors and returns a structured MLXTokenizerCompatResult.
func VerifyQwen2Tokenizer(tok *Qwen2Tokenizer, vectorsPath string) MLXTokenizerCompatResult {
	res := MLXTokenizerCompatResult{
		TokenizerBackend: qwen2TokenizerBackendName,
		TokenizerVersion: qwen2TokenizerVersion,
	}
	if tok == nil {
		res.Status = TokenizerStatusUnsupported
		res.FailureReason = "tokenizer is nil"
		return res
	}
	res.TokenizerHash = tok.combinedHash

	ref, err := LoadQwen2GoldenVectors(vectorsPath)
	if err != nil {
		res.Status = TokenizerStatusMissingReference
		res.FailureReason = fmt.Sprintf("reference vectors unavailable: %v", err)
		return res
	}
	res.ReferenceVectorsVersion = ref.ReferenceVectorsVersion

	if ref.CombinedTokenizerHash != "" && tok.combinedHash != ref.CombinedTokenizerHash {
		res.Status = TokenizerStatusMismatch
		res.FailureReason = fmt.Sprintf("tokenizer hash mismatch: got %s, reference %s", tok.combinedHash, ref.CombinedTokenizerHash)
		return res
	}
	if ref.VocabSize > 0 && tok.modelVocabSize != ref.VocabSize {
		res.Status = TokenizerStatusMismatch
		res.FailureReason = fmt.Sprintf("vocab_size mismatch: model=%d, reference=%d", tok.modelVocabSize, ref.VocabSize)
		return res
	}

	// Verify special token IDs against reference.
	if err := verifySpecialTokenID(tok, "<|im_start|>", ref.SpecialTokens.ImStartID); err != nil {
		res.Status = TokenizerStatusMismatch
		res.FailureReason = err.Error()
		return res
	}
	if err := verifySpecialTokenID(tok, "<|im_end|>", ref.SpecialTokens.ImEndID); err != nil {
		res.Status = TokenizerStatusMismatch
		res.FailureReason = err.Error()
		return res
	}
	if err := verifySpecialTokenID(tok, "<|endoftext|>", ref.SpecialTokens.EndoftextID); err != nil {
		res.Status = TokenizerStatusMismatch
		res.FailureReason = err.Error()
		return res
	}

	// 1. Verify encode & decode parity across every text vector.
	encodeOK := true
	decodeOK := true
	var firstMismatch string
	for _, vec := range ref.TextVectors {
		gotIDs := tok.Encode(vec.Input)
		if !intSlicesEqual(gotIDs, vec.TokenIDs) {
			encodeOK = false
			if firstMismatch == "" {
				firstMismatch = fmt.Sprintf("encode mismatch on %q (%s): got %d tokens %v, want %d tokens %v",
					vec.ID, vec.Category, len(gotIDs), previewInts(gotIDs, 12), len(vec.TokenIDs), previewInts(vec.TokenIDs, 12))
			}
		}
		gotKeep := tok.Decode(vec.TokenIDs, false)
		if gotKeep != vec.DecodedKeepSpecial {
			decodeOK = false
			if firstMismatch == "" {
				firstMismatch = fmt.Sprintf("decode(skip_special=false) mismatch on %q: got %q, want %q", vec.ID, gotKeep, vec.DecodedKeepSpecial)
			}
		}
		gotSkip := tok.Decode(vec.TokenIDs, true)
		if gotSkip != vec.DecodedSkipSpecial {
			decodeOK = false
			if firstMismatch == "" {
				firstMismatch = fmt.Sprintf("decode(skip_special=true) mismatch on %q: got %q, want %q", vec.ID, gotSkip, vec.DecodedSkipSpecial)
			}
		}
	}

	// 2. Verify chat-template rendering and token-ID parity.
	chatOK := true
	for _, cvec := range ref.ChatVectors {
		rendered, err := tok.ApplyChatTemplate(cvec.Messages, cvec.Tools, cvec.AddGenerationPrompt)
		if err != nil {
			chatOK = false
			if firstMismatch == "" {
				firstMismatch = fmt.Sprintf("chat template error on %q: %v", cvec.ID, err)
			}
			continue
		}
		if rendered != cvec.Rendered {
			chatOK = false
			if firstMismatch == "" {
				firstMismatch = fmt.Sprintf("chat template text mismatch on %q", cvec.ID)
			}
			continue
		}
		gotIDs := tok.Encode(rendered)
		if !intSlicesEqual(gotIDs, cvec.TokenIDs) {
			chatOK = false
			encodeOK = false
			if firstMismatch == "" {
				firstMismatch = fmt.Sprintf("chat template token mismatch on %q: got %d tokens, want %d tokens", cvec.ID, len(gotIDs), len(cvec.TokenIDs))
			}
		}
	}

	res.EncodeParity = encodeOK
	res.DecodeParity = decodeOK
	res.ChatTemplateParity = chatOK
	if encodeOK && decodeOK && chatOK {
		res.Status = TokenizerStatusVerified
		return res
	}
	res.Status = TokenizerStatusMismatch
	res.FailureReason = firstMismatch
	return res
}

// CheckMLXNativeGenerationGate enforces the hard Phase 3B-A gate before native
// MLX generation can ever start. Note that Phase 3B-A generation itself is not
// enabled yet; this gate validates the tokenizer prerequisites strictly.
func CheckMLXNativeGenerationGate(tok *Qwen2Tokenizer, compat MLXTokenizerCompatResult, contract Qwen2TokenizerContract) error {
	if tok == nil {
		return NewNonFallbackError(errors.New("native MLX generation gate closed: tokenizer not loaded"))
	}
	if compat.Status != TokenizerStatusVerified {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: tokenizer status is %q (%s)", compat.Status, compat.FailureReason))
	}
	if contract.ExpectedTokenizerHash != "" && tok.combinedHash != contract.ExpectedTokenizerHash {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: tokenizer hash %s does not match contract %s", tok.combinedHash, contract.ExpectedTokenizerHash))
	}
	if contract.ExpectedVocabSize > 0 && tok.modelVocabSize != contract.ExpectedVocabSize {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: vocab_size %d != contract %d", tok.modelVocabSize, contract.ExpectedVocabSize))
	}
	if err := verifySpecialTokenID(tok, "<|im_start|>", contract.ExpectedImStartID); err != nil {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: %w", err))
	}
	if err := verifySpecialTokenID(tok, "<|im_end|>", contract.ExpectedImEndID); err != nil {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: %w", err))
	}
	if err := verifySpecialTokenID(tok, "<|endoftext|>", contract.ExpectedEndoftextID); err != nil {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: %w", err))
	}
	if contract.ExpectedEOSTokenID > 0 && tok.eosTokenID != contract.ExpectedEOSTokenID {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: eos_token_id %d != contract %d", tok.eosTokenID, contract.ExpectedEOSTokenID))
	}
	if contract.ExpectedPadTokenID > 0 && tok.padTokenID != contract.ExpectedPadTokenID {
		return NewNonFallbackError(fmt.Errorf("native MLX generation gate closed: pad_token_id %d != contract %d", tok.padTokenID, contract.ExpectedPadTokenID))
	}
	if !compat.EncodeParity || !compat.DecodeParity || !compat.ChatTemplateParity {
		return NewNonFallbackError(errors.New("native MLX generation gate closed: encode/decode/chat-template parity incomplete"))
	}
	return nil
}

func verifySpecialTokenID(tok *Qwen2Tokenizer, literal string, expectedID int) error {
	if expectedID <= 0 {
		return nil
	}
	got, ok := tok.TokenID(literal)
	if !ok {
		return fmt.Errorf("special token %q missing from tokenizer", literal)
	}
	if got != expectedID {
		return fmt.Errorf("special token %q id=%d != expected %d", literal, got, expectedID)
	}
	return nil
}

func intSlicesEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func previewInts(a []int, limit int) []int {
	if len(a) <= limit {
		return a
	}
	return a[:limit]
}
