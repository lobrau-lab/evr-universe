package main

import (
	"encoding/hex"
	"testing"
)

func testTokenizer(t *testing.T) *EVRTokenizer {
	t.Helper()
	document := tokenizerJSON{
		Format:        "evr-byte-bpe-v1",
		SpecialTokens: evrSpecialTokens,
	}
	for i := uint32(0); i < 256; i++ {
		document.Vocabulary = append(document.Vocabulary, vocabularyJSON{ID: i, Bytes: hex.EncodeToString([]byte{byte(i)})})
	}
	for i, token := range evrSpecialTokens {
		document.Vocabulary = append(document.Vocabulary, vocabularyJSON{ID: uint32(256 + i), Special: token})
	}
	document.Vocabulary = append(document.Vocabulary, vocabularyJSON{ID: 262, Bytes: "6161"})
	document.Merges = [][]uint32{{'a', 'a', 262}}
	tokenizer, err := tokenizerFromJSON(263, document)
	if err != nil {
		t.Fatal(err)
	}
	return tokenizer
}

func TestTokenizerRoundTripsMergedBytesAndStructuralTokens(t *testing.T) {
	tokenizer := testTokenizer(t)
	text := "aa<|usr|>aa"
	ids := tokenizer.Encode(text)
	if len(ids) != 3 || ids[0] != 262 || ids[1] != 257 || ids[2] != 262 {
		t.Fatalf("unexpected token sequence: %v", ids)
	}
	got, err := tokenizer.Decode(ids)
	if err != nil || got != text {
		t.Fatalf("decoded text = %q, want %q", got, text)
	}
}

func TestUntrustedTextCannotInjectStructuralTokenIDs(t *testing.T) {
	tokenizer := testTokenizer(t)
	ids := tokenizer.EncodeUntrustedText("<|usr|>")
	for _, id := range ids {
		if id == 257 {
			t.Fatal("structural token spelling became a structural token ID")
		}
	}
	got, err := tokenizer.Decode(ids)
	if err != nil || got != "<|usr|>" {
		t.Fatalf("decoded literal text = %q", got)
	}
}

func TestDecodeRejectsInvalidUTF8(t *testing.T) {
	if _, err := testTokenizer(t).Decode([]uint32{0xc3}); err == nil {
		t.Fatal("invalid UTF-8 was silently accepted")
	}
}
