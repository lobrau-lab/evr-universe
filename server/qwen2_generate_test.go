package main

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"unicode/utf8"
)

// ============================================================================
// 1. Sampler Unit Tests
// ============================================================================

func TestQwen2SamplerFixedLogits(t *testing.T) {
	// Greedy decoding (temperature <= 0).
	logits := []float32{0.1, 2.5, 1.9, -0.4}
	tok, err := SampleNextToken(logits, DefaultQwen2SamplingOptions(), nil)
	if err != nil || tok != 1 {
		t.Fatalf("greedy: want 1, got %d (err=%v)", tok, err)
	}

	// Ties broken deterministically by lowest token ID.
	tied := []float32{1.0, 3.0, 3.0, 2.0}
	tok, err = SampleNextToken(tied, Qwen2SamplingOptions{Temperature: 0, TopP: 1.0}, nil)
	if err != nil || tok != 1 {
		t.Fatalf("tie greedy: want 1 (lowest ID), got %d (err=%v)", tok, err)
	}

	// Single-candidate set.
	tok, err = SampleNextToken([]float32{42.0}, Qwen2SamplingOptions{Temperature: 0.8, TopP: 1.0}, NewSplitMix64(7))
	if err != nil || tok != 0 {
		t.Fatalf("single candidate: want 0, got %d (err=%v)", tok, err)
	}

	// Empty candidate set.
	if _, err := SampleNextToken(nil, DefaultQwen2SamplingOptions(), nil); err == nil {
		t.Fatal("expected error for empty logits")
	}

	// NaN / -Inf / +Inf sanitization.
	nanVal := float32(math.NaN())
	negInf := float32(math.Inf(-1))
	posInf := float32(math.Inf(1))

	if _, err := SampleNextToken([]float32{nanVal, negInf}, DefaultQwen2SamplingOptions(), nil); err == nil {
		t.Fatal("expected error when all logits are NaN/-Inf")
	}
	tok, err = SampleNextToken([]float32{nanVal, negInf, 1.5, 0.2}, DefaultQwen2SamplingOptions(), nil)
	if err != nil || tok != 2 {
		t.Fatalf("sanitized finite: want 2, got %d (err=%v)", tok, err)
	}
	tok, err = SampleNextToken([]float32{1.0, posInf, posInf}, Qwen2SamplingOptions{Temperature: 1.0, TopP: 1.0}, NewSplitMix64(1))
	if err != nil || tok != 1 {
		t.Fatalf("+Inf tie: want lowest +Inf index 1, got %d (err=%v)", tok, err)
	}

	// Invalid options.
	if _, err := SampleNextToken(logits, Qwen2SamplingOptions{Temperature: 1.0, TopP: 0}, nil); err == nil {
		t.Fatal("expected error for top_p == 0 with temperature > 0")
	}
	if _, err := SampleNextToken(logits, Qwen2SamplingOptions{Temperature: 1.0, TopP: 1.5}, nil); err == nil {
		t.Fatal("expected error for top_p > 1.0")
	}
	if _, err := SampleNextToken(logits, Qwen2SamplingOptions{Temperature: 1.0, TopK: -1, TopP: 1.0}, nil); err == nil {
		t.Fatal("expected error for top_k < 0")
	}

	// top_k=1 forces top logit regardless of temperature/seed.
	s42 := uint64(42)
	tok, err = SampleNextToken([]float32{0.5, 0.9, 2.0, 1.8}, Qwen2SamplingOptions{Temperature: 1.5, TopK: 1, TopP: 1.0, Seed: &s42}, nil)
	if err != nil || tok != 2 {
		t.Fatalf("top_k=1: want 2, got %d (err=%v)", tok, err)
	}

	// top_k=2 restricts selection strictly to top 2 indices {2, 3}.
	for seed := uint64(0); seed < 50; seed++ {
		s := seed
		id, err := SampleNextToken([]float32{0.5, 0.9, 2.0, 1.8}, Qwen2SamplingOptions{Temperature: 2.0, TopK: 2, TopP: 1.0, Seed: &s}, nil)
		if err != nil {
			t.Fatalf("top_k=2 seed=%d err=%v", seed, err)
		}
		if id != 2 && id != 3 {
			t.Fatalf("top_k=2 selected disallowed token %d", id)
		}
	}

	// top_p=0.5 on peaked distribution keeps only dominant candidate {0}.
	peaked := []float32{10.0, 1.0, 0.5, 0.1}
	for seed := uint64(0); seed < 20; seed++ {
		s := seed
		id, err := SampleNextToken(peaked, Qwen2SamplingOptions{Temperature: 1.0, TopK: 0, TopP: 0.5, Seed: &s}, nil)
		if err != nil || id != 0 {
			t.Fatalf("top_p=0.5 peaked: want 0, got %d (err=%v)", id, err)
		}
	}

	// Deterministic seeded sampling: same logits + seed + opts -> identical sequence.
	uniform := []float32{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}
	optsSeeded := Qwen2SamplingOptions{Temperature: 1.0, TopK: 0, TopP: 1.0, Seed: &s42}
	rngA := NewSplitMix64(42)
	rngB := NewSplitMix64(42)
	for i := 0; i < 20; i++ {
		a, errA := SampleNextToken(uniform, optsSeeded, rngA)
		b, errB := SampleNextToken(uniform, optsSeeded, rngB)
		if errA != nil || errB != nil || a != b {
			t.Fatalf("step %d deterministic mismatch: %d vs %d", i, a, b)
		}
	}

	// Different seeds produce allowed but distinct results on flat logits.
	seen := make(map[int]bool)
	for seed := uint64(1); seed <= 30; seed++ {
		s := seed
		id, err := SampleNextToken(uniform, Qwen2SamplingOptions{Temperature: 1.0, TopP: 1.0, Seed: &s}, nil)
		if err != nil || id < 0 || id >= len(uniform) {
			t.Fatalf("seed=%d invalid token %d (err=%v)", seed, id, err)
		}
		seen[id] = true
	}
	if len(seen) < 2 {
		t.Fatalf("expected different seeds to produce >1 distinct token, got %v", seen)
	}
}

// ============================================================================
// 2. Incremental Detokenization & Stop-String Holdback Tests
// ============================================================================

func TestQwen2IncrementalDecoderUTF8AndStops(t *testing.T) {
	// Test helper feeding byte slices one chunk at a time and asserting every
	// emitted chunk is strictly valid UTF-8.
	runChunks := func(chunks [][]byte, stops []string) (string, bool, string) {
		dec := NewQwen2IncrementalDecoder(nil, Qwen2StopConfig{
			StopStrings:       stops,
			SkipSpecialTokens: true,
		})
		var out strings.Builder
		var stopped bool
		var matched string
		for _, ch := range chunks {
			emit, st, m := dec.PushRawBytes(ch)
			if !utf8.ValidString(emit) {
				t.Fatalf("emitted invalid UTF-8: %x", []byte(emit))
			}
			out.WriteString(emit)
			if st {
				stopped = true
				matched = m
				break
			}
		}
		if !stopped {
			tail := dec.Flush()
			if !utf8.ValidString(tail) {
				t.Fatalf("flushed invalid UTF-8: %x", []byte(tail))
			}
			out.WriteString(tail)
		}
		return out.String(), stopped, matched
	}

	// ASCII
	if got, st, _ := runChunks([][]byte{[]byte("Hello, "), []byte("world!")}, nil); got != "Hello, world!" || st {
		t.Fatalf("ASCII: got %q stopped=%v", got, st)
	}

	// Accented NFC text ("café") split mid-character across tokens.
	nfcBytes := []byte("caf\u00e9")
	if got, _, _ := runChunks([][]byte{nfcBytes[:4], nfcBytes[4:]}, nil); got != "café" {
		t.Fatalf("NFC split: got %q", got)
	}

	// Decomposed NFD text ("cafe\u0301") split mid-combining-mark.
	nfdBytes := []byte("cafe\u0301")
	if got, _, _ := runChunks([][]byte{nfdBytes[:5], nfdBytes[5:]}, nil); got != "cafe\u0301" {
		t.Fatalf("NFD split: got %q", got)
	}

	// Emoji (4-byte UTF-8 "🚀") split 1 byte per token!
	rocket := []byte("🚀")
	if got, _, _ := runChunks([][]byte{rocket[0:1], rocket[1:2], rocket[2:3], rocket[3:4]}, nil); got != "🚀" {
		t.Fatalf("emoji split: got %q", got)
	}

	// Emoji with zero-width joiners ("👨‍👩‍👧‍👦") split across arbitrary boundaries.
	zwj := []byte("👨‍👩‍👧‍👦")
	if got, _, _ := runChunks([][]byte{zwj[:3], zwj[3:9], zwj[9:16], zwj[16:]}, nil); got != "👨‍👩‍👧‍👦" {
		t.Fatalf("ZWJ emoji split: got %q", got)
	}

	// Invalid / incomplete trailing bytes at EOF -> replaced with U+FFFD, valid UTF-8.
	gotInvalid, _, _ := runChunks([][]byte{[]byte("ok"), []byte{0xF0, 0x9F}}, nil)
	if !strings.HasPrefix(gotInvalid, "ok") || !strings.ContainsRune(gotInvalid, utf8.RuneError) {
		t.Fatalf("incomplete trailing bytes: got %q", gotInvalid)
	}

	// Stop string split across tokens: "<|im" + "_end|>" must NOT leak either half!
	gotStop, stopped, matched := runChunks(
		[][]byte{[]byte("Answer: 42"), []byte("<|im"), []byte("_end|>"), []byte("trailing")},
		[]string{"<|im_end|>", "<|endoftext|>"},
	)
	if !stopped || matched != "<|im_end|>" || gotStop != "Answer: 42" {
		t.Fatalf("split stop string: got=%q stopped=%v matched=%q", gotStop, stopped, matched)
	}

	// Partial stop prefix that turns out NOT to be a stop string flushes cleanly!
	gotFalseAlarm, stopped2, _ := runChunks(
		[][]byte{[]byte("a<|im"), []byte("_not_stop")},
		[]string{"<|im_end|>"},
	)
	if stopped2 || gotFalseAlarm != "a<|im_not_stop" {
		t.Fatalf("false-alarm stop prefix: got=%q stopped=%v", gotFalseAlarm, stopped2)
	}
}

// ============================================================================
// 3. Synthetic Tokenizer & Deterministic Fake Forward Runner for Acceptance Tests
// ============================================================================

func buildTestQwen2Tokenizer() (*Qwen2Tokenizer, MLXTokenizerCompatResult, Qwen2TokenizerContract) {
	b2r, r2b := buildByteLevelTables()
	encodeSym := func(raw []byte) string {
		var sb strings.Builder
		for _, b := range raw {
			sb.WriteRune(b2r[b])
		}
		return sb.String()
	}

	rocket := []byte("🚀")
	tokens := map[int]string{
		0:  encodeSym([]byte("Hello")),
		1:  encodeSym([]byte(" ")),
		2:  encodeSym([]byte("world")),
		3:  encodeSym([]byte("<|im")),
		4:  encodeSym([]byte("_end|>")),
		5:  encodeSym(rocket[:2]),
		6:  encodeSym(rocket[2:]),
		7:  encodeSym([]byte("!")),
		8:  encodeSym([]byte("H")),
		9:  encodeSym([]byte("e")),
		10: encodeSym([]byte("l")),
		11: encodeSym([]byte("o")),
	}
	vocab := make(map[string]int, len(tokens)+3)
	idToToken := make(map[int]string, len(tokens)+3)
	for id, sym := range tokens {
		vocab[sym] = id
		idToToken[id] = sym
	}

	added := map[int]qwen2AddedToken{
		151643: {ID: 151643, Content: "<|endoftext|>", Special: true},
		151644: {ID: 151644, Content: "<|im_start|>", Special: true},
		151645: {ID: 151645, Content: "<|im_end|>", Special: true},
	}
	specialByContent := make(map[string]int, len(added))
	specialIDs := make(map[int]bool, len(added))
	addedTokens := make([]qwen2AddedToken, 0, len(added))
	for _, at := range added {
		vocab[at.Content] = at.ID
		idToToken[at.ID] = at.Content
		specialByContent[at.Content] = at.ID
		specialIDs[at.ID] = true
		addedTokens = append(addedTokens, at)
	}

	tok := &Qwen2Tokenizer{
		vocab:            vocab,
		idToToken:        idToToken,
		merges:           map[qwen2MergePair]int{},
		addedTokens:      addedTokens,
		addedByID:        added,
		specialByContent: specialByContent,
		specialIDs:       specialIDs,
		vocabSize:        len(vocab),
		modelVocabSize:   152064,
		eosToken:         "<|im_end|>",
		eosTokenID:       151645,
		padToken:         "<|endoftext|>",
		padTokenID:       151643,
		combinedHash:     "sha256:test_qwen2_tokenizer_hash_0001",
		byteToRune:       b2r,
		runeToByte:       r2b,
		bpeMem:           make(map[string][]int),
		chatTemplateRaw:  "{% for m in messages %}{{ m.content }}{% endfor %}",
	}
	compat := MLXTokenizerCompatResult{
		TokenizerHash:      tok.combinedHash,
		EncodeParity:       true,
		DecodeParity:       true,
		ChatTemplateParity: true,
		Status:             TokenizerStatusVerified,
	}
	contract := Qwen2TokenizerContract{
		ExpectedTokenizerHash: tok.combinedHash,
		ExpectedVocabSize:     152064,
		ExpectedImStartID:     151644,
		ExpectedImEndID:       151645,
		ExpectedEndoftextID:   151643,
		ExpectedEOSTokenID:    151645,
		ExpectedPadTokenID:    151643,
	}
	return tok, compat, contract
}

type fakeKVCache struct {
	length   int
	capacity int
	closed   bool
}

func (f *fakeKVCache) Len() int     { return f.length }
func (f *fakeKVCache) Reset() error { f.length = 0; return nil }
func (f *fakeKVCache) Close() error { f.closed = true; return nil }

type fakeQwen2Runner struct {
	vocabSize   int
	scripted    []int
	stepIdx     int
	seenOffsets []int
	onStep      func(step int)
	closed      bool
}

func (f *fakeQwen2Runner) NewKVCacheHandle(capacity int) (Qwen2KVCacheHandle, error) {
	return &fakeKVCache{capacity: capacity}, nil
}

func (f *fakeQwen2Runner) ForwardFull(tokenIDs []int, kv Qwen2KVCacheHandle, offset int) (*Qwen2ForwardTrace, error) {
	fkv := kv.(*fakeKVCache)
	f.seenOffsets = append(f.seenOffsets, offset)
	fkv.length += len(tokenIDs)

	if f.onStep != nil {
		f.onStep(f.stepIdx)
	}
	logits := make([]float32, f.vocabSize)
	for i := range logits {
		logits[i] = -10.0
	}
	nextID := 151645 // default EOS
	if f.stepIdx < len(f.scripted) {
		nextID = f.scripted[f.stepIdx]
	}
	f.stepIdx++
	if nextID >= 0 && nextID < len(logits) {
		logits[nextID] = 10.0
	}
	return &Qwen2ForwardTrace{
		TokenIDs:        tokenIDs,
		Offset:          offset,
		DeviceUsed:      "fake",
		KVCacheLen:      fkv.length,
		LogitsLastToken: logits,
		NextTokenID:     nextID,
	}, nil
}

func (f *fakeQwen2Runner) Close() error {
	f.closed = true
	return nil
}

// ============================================================================
// 4. Autoregressive Decode Loop Acceptance Tests
// ============================================================================

func TestQwen2NativeGenerateLoopAcceptance(t *testing.T) {
	tok, compat, contract := buildTestQwen2Tokenizer()

	// Verify gate stays false and mlx_provider.py stays intact.
	if isNativeMLXInferenceEnabled() {
		t.Fatal("native_inference gate must remain false")
	}
	if !verifyMLXProviderUnchangedOnDisk(filepath.Join("adapters", "mlx_provider.py")) {
		t.Fatal("mlx_provider.py must remain intact on disk")
	}

	// 1. Greedy generation + UTF-8 split emoji + EOS stop + KV-cache advancement + telemetry.
	var loadCount atomic.Int32
	var lastRunner *fakeQwen2Runner
	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(10000)

	rt := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen",
		ModelHash:       "sha256:model_test_hash",
		ContextLength:   256,
		EstimatedMemMB:  4000,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Registry:        reg,
		Loader: func() (Qwen2ForwardRunner, error) {
			loadCount.Add(1)
			lastRunner = &fakeQwen2Runner{
				vocabSize: 151646,
				// "Hello" + " " + "world" + rocket[0:2] + rocket[2:4] + "!" + <|im_end|>
				scripted: []int{0, 1, 2, 5, 6, 7, 151645},
			}
			return lastRunner, nil
		},
	})

	var chunks []NativeGenerateChunk
	seed7 := uint64(7)
	res, err := rt.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    "Hello",
		MaxTokens: 16,
		Sampling:  Qwen2SamplingOptions{Temperature: 0, TopP: 1.0, Seed: &seed7},
	}, func(ch NativeGenerateChunk) error {
		if ch.Text != "" && !utf8.ValidString(ch.Text) {
			t.Fatalf("invalid UTF-8 chunk emitted: %x", []byte(ch.Text))
		}
		chunks = append(chunks, ch)
		return nil
	})
	if err != nil {
		t.Fatalf("GenerateNative failed: %v", err)
	}
	if res.Text != "Hello world🚀!" || res.FinishReason != "stop" {
		t.Fatalf("unexpected result: text=%q finish=%q", res.Text, res.FinishReason)
	}
	if len(chunks) == 0 || !chunks[len(chunks)-1].Done || chunks[len(chunks)-1].FinishReason != "stop" {
		t.Fatalf("expected final Done chunk with stop, got %+v", chunks)
	}
	// Verify KV-cache offset advanced strictly monotonically (0, promptLen, promptLen+1, ...).
	if len(lastRunner.seenOffsets) < 3 || lastRunner.seenOffsets[0] != 0 || lastRunner.seenOffsets[1] <= 0 || lastRunner.seenOffsets[2] != lastRunner.seenOffsets[1]+1 {
		t.Fatalf("unexpected KV offsets: %v", lastRunner.seenOffsets)
	}
	// Verify telemetry fields populated without customer content.
	if res.Telemetry.InputTokens == 0 || res.Telemetry.OutputTokens != 7 ||
		res.Telemetry.ModelID != "mlx/evr-qwen" || res.Telemetry.ModelHash != "sha256:model_test_hash" ||
		res.Telemetry.TokenizerHash != tok.combinedHash || res.Telemetry.Seed != 7 || res.Telemetry.Cancelled {
		t.Fatalf("unexpected telemetry: %+v", res.Telemetry)
	}

	// 2. Unload and reload lifecycle.
	if !rt.IsLoaded() {
		t.Fatal("expected runtime loaded after generation")
	}
	if err := rt.Unload(); err != nil {
		t.Fatalf("Unload: %v", err)
	}
	if rt.IsLoaded() || !lastRunner.closed {
		t.Fatal("expected model unloaded and closed")
	}
	if err := rt.Reload(context.Background()); err != nil {
		t.Fatalf("Reload: %v", err)
	}
	if !rt.IsLoaded() || loadCount.Load() != 2 {
		t.Fatalf("expected reload to re-invoke loader (count=%d)", loadCount.Load())
	}

	// 3. Stop-string across token boundaries ("<|im" + "_end|>") and max_tokens.
	rtStop := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen-stop",
		ContextLength:   256,
		EstimatedMemMB:  1000,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Loader: func() (Qwen2ForwardRunner, error) {
			return &fakeQwen2Runner{
				vocabSize: 151646,
				// "Hello" + "<|im" + "_end|>" + "world"
				scripted: []int{0, 3, 4, 2},
			}, nil
		},
	})
	resStop, err := rtStop.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    "Hello",
		MaxTokens: 10,
	}, nil)
	if err != nil || resStop.Text != "Hello" || resStop.FinishReason != "stop" {
		t.Fatalf("split stop-string: text=%q finish=%q err=%v", resStop.Text, resStop.FinishReason, err)
	}

	// 4. Caller stop-token ID + empty output on immediate EOS.
	rtEmpty := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen-empty",
		ContextLength:   256,
		EstimatedMemMB:  1000,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Loader: func() (Qwen2ForwardRunner, error) {
			return &fakeQwen2Runner{vocabSize: 151646, scripted: []int{151645}}, nil
		},
	})
	resEmpty, err := rtEmpty.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    "Hello",
		MaxTokens: 8,
	}, nil)
	if err != nil || resEmpty.Text != "" || resEmpty.FinishReason != "stop" {
		t.Fatalf("empty output: text=%q finish=%q err=%v", resEmpty.Text, resEmpty.FinishReason, err)
	}

	// 5. max_tokens cap -> finish_reason == "length".
	rtLen := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen-len",
		ContextLength:   256,
		EstimatedMemMB:  1000,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Loader: func() (Qwen2ForwardRunner, error) {
			return &fakeQwen2Runner{vocabSize: 151646, scripted: []int{0, 1, 2, 7, 7}}, nil
		},
	})
	resLen, err := rtLen.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    "Hello",
		MaxTokens: 2,
	}, nil)
	if err != nil || resLen.FinishReason != "length" || resLen.Usage.OutputTokens != 2 {
		t.Fatalf("max_tokens: finish=%q out=%d err=%v", resLen.FinishReason, resLen.Usage.OutputTokens, err)
	}

	// 6. Mid-stream context cancellation -> finish_reason == "cancelled".
	ctxCancel, cancel := context.WithCancel(context.Background())
	rtCancel := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen-cancel",
		ContextLength:   256,
		EstimatedMemMB:  1000,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Loader: func() (Qwen2ForwardRunner, error) {
			return &fakeQwen2Runner{
				vocabSize: 151646,
				scripted:  []int{0, 1, 2, 7},
				onStep: func(step int) {
					if step == 1 {
						cancel()
					}
				},
			}, nil
		},
	})
	resCancel, errCancel := rtCancel.GenerateNative(ctxCancel, NativeGenerateRequest{
		Prompt:    "Hello",
		MaxTokens: 10,
	}, nil)
	if errCancel == nil || resCancel.FinishReason != "cancelled" || !resCancel.Telemetry.Cancelled {
		t.Fatalf("cancellation: finish=%q cancelled=%v err=%v", resCancel.FinishReason, resCancel.Telemetry.Cancelled, errCancel)
	}

	// 7. Tokenizer gate rejection (unverified status) fails closed with NonFallbackError.
	badCompat := compat
	badCompat.Status = TokenizerStatusMismatch
	rtBadTok := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen-badtok",
		Tokenizer:       tok,
		TokenizerCompat: badCompat,
		Contract:        contract,
	})
	_, errTok := rtBadTok.GenerateNative(context.Background(), NativeGenerateRequest{Prompt: "Hello"}, nil)
	if errTok == nil || !IsNonFallbackError(errTok) {
		t.Fatalf("expected tokenizer gate NonFallbackError, got %v", errTok)
	}

	// 8. UMA admission rejection fails closed with NonFallbackError.
	tightReg := NewProviderRegistry("", nil)
	tightReg.SetResidencyBudgetMB(500)
	rtTight := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen-uma",
		EstimatedMemMB:  5000,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Registry:        tightReg,
		Loader: func() (Qwen2ForwardRunner, error) {
			return &fakeQwen2Runner{vocabSize: 151646, scripted: []int{0}}, nil
		},
	})
	_, errUMA := rtTight.GenerateNative(context.Background(), NativeGenerateRequest{Prompt: "Hello"}, nil)
	if errUMA == nil || !IsNonFallbackError(errUMA) {
		t.Fatalf("expected UMA admission NonFallbackError, got %v", errUMA)
	}
}

// TestQwen2NativeGenerateLiveMetal runs an end-to-end deterministic greedy
// generation against the real /Users/tk/projects/models/evr-qwen weights on
// Metal when built with CGO_ENABLED=1 -tags evr.
func TestQwen2NativeGenerateLiveMetal(t *testing.T) {
	modelDir := strings.TrimSpace(os.Getenv("EVR_TEST_QWEN2_DIR"))
	if modelDir == "" {
		modelDir = filepath.Clean(filepath.Join("..", "..", "models", "evr-qwen"))
	}
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Skip("evr-qwen model directory not present")
	}
	vectorsPath := qwen2GoldenVecRelLoc
	if _, err := os.Stat(vectorsPath); err != nil {
		t.Skip("qwen2_tokenizer_golden_v1.json not present")
	}
	// Guarantee zero Python/external subprocesses can be spawned during native generation.
	t.Setenv("PATH", "")

	tok, err := LoadQwen2Tokenizer(modelDir)
	if err != nil {
		t.Fatalf("LoadQwen2Tokenizer: %v", err)
	}
	compat := VerifyQwen2Tokenizer(tok, vectorsPath)
	contract := DefaultEvrQwenTokenizerContract()

	reg := NewProviderRegistry("", nil)
	reg.SetResidencyBudgetMB(24576)

	rt := NewNativeQwen2Runtime(NativeQwen2RuntimeConfig{
		ModelID:         "mlx/evr-qwen",
		ModelDir:        modelDir,
		ModelHash:       "sha256:evr-qwen-live",
		ContextLength:   2048,
		EstimatedMemMB:  5200,
		DeviceMode:      Qwen2DeviceAuto,
		Tokenizer:       tok,
		TokenizerCompat: compat,
		Contract:        contract,
		Registry:        reg,
	})
	defer rt.Unload()

	var streamed int
	res, err := rt.GenerateNative(context.Background(), NativeGenerateRequest{
		Prompt:    "<|im_start|>user\nReply with one word: hello<|im_end|>\n<|im_start|>assistant\n",
		MaxTokens: 6,
		Sampling:  DefaultQwen2SamplingOptions(),
	}, func(ch NativeGenerateChunk) error {
		if ch.Text != "" {
			if !utf8.ValidString(ch.Text) {
				t.Fatalf("invalid UTF-8 chunk: %x", []byte(ch.Text))
			}
			streamed++
		}
		return nil
	})
	if err != nil {
		if strings.Contains(err.Error(), "requires macOS with CGO_ENABLED=1 -tags evr") {
			t.Skip("native Qwen2 mlx-c runtime not enabled in this build")
		}
		t.Fatalf("live native Qwen2 generation failed: %v", err)
	}
	if res.Usage.InputTokens == 0 || res.Usage.OutputTokens == 0 || res.Telemetry.TTFTMS <= 0 {
		t.Fatalf("unexpected live telemetry: %+v", res.Telemetry)
	}
	t.Logf("live native Qwen2 Metal: text=%q tokens=%v streamed=%d finish=%s ttft=%.2fms itl=%.2fms kv_offset=%d",
		res.Text, res.TokenIDs, streamed, res.FinishReason, res.Telemetry.TTFTMS, res.Telemetry.ITLMS, res.FinalKVOffset)

	if err := rt.Unload(); err != nil {
		t.Fatalf("live Unload: %v", err)
	}
	if rt.IsLoaded() {
		t.Fatal("expected live model unloaded")
	}
}
