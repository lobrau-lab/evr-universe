package main

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"unicode/utf8"
)

const (
	evrHeaderBytes   = 52
	maxTokenizerJSON = 64 << 20
	firstMergeToken  = 262
)

var evrSpecialTokens = []string{"<|sys|>", "<|usr|>", "<|evr|>", "<|verify|>", "<|act|>", "<|eom|>"}

type tokenizerJSON struct {
	Format        string           `json:"format"`
	SpecialTokens []string         `json:"special_tokens"`
	Vocabulary    []vocabularyJSON `json:"vocabulary"`
	Merges        [][]uint32       `json:"merges"`
}

type vocabularyJSON struct {
	ID      uint32 `json:"id"`
	Bytes   string `json:"bytes"`
	Special string `json:"special"`
}

type bpeMerge struct {
	left  uint32
	right uint32
	merge uint32
}

type EVRTokenizer struct {
	tokens      [][]byte
	merges      []bpeMerge
	specialToID map[string]uint32
	specialByID map[uint32]string
}

func LoadEVRTokenizer(modelPath string) (*EVRTokenizer, error) {
	file, err := os.Open(modelPath)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() < evrHeaderBytes {
		return nil, errors.New("truncated .evrbin header")
	}
	header := make([]byte, evrHeaderBytes)
	if _, err := file.ReadAt(header, 0); err != nil {
		return nil, err
	}
	if string(header[:4]) != "EVR\x01" || binary.LittleEndian.Uint32(header[4:8]) != evrHeaderBytes {
		return nil, errors.New("unsupported .evrbin header")
	}
	vocabularySize := binary.LittleEndian.Uint32(header[12:16])
	mergeCount := binary.LittleEndian.Uint32(header[28:32])
	metadataSize := binary.LittleEndian.Uint64(header[36:44])
	if vocabularySize < firstMergeToken || vocabularySize > 1<<20 ||
		metadataSize == 0 || metadataSize > maxTokenizerJSON ||
		metadataSize > uint64(info.Size()-evrHeaderBytes) {
		return nil, errors.New("invalid .evrbin metadata size")
	}
	metadata := make([]byte, int(metadataSize))
	if _, err := file.ReadAt(metadata, evrHeaderBytes); err != nil {
		return nil, err
	}
	var document struct {
		Tokenizer tokenizerJSON `json:"tokenizer"`
	}
	if err := json.Unmarshal(metadata, &document); err != nil {
		return nil, errors.New("invalid .evrbin tokenizer metadata")
	}
	if mergeCount != uint32(len(document.Tokenizer.Merges)) {
		return nil, errors.New(".evrbin merge count does not match tokenizer metadata")
	}
	return tokenizerFromJSON(vocabularySize, document.Tokenizer)
}

func tokenizerFromJSON(vocabularySize uint32, document tokenizerJSON) (*EVRTokenizer, error) {
	if document.Format != "evr-byte-bpe-v1" || len(document.SpecialTokens) != len(evrSpecialTokens) ||
		len(document.Vocabulary) != int(vocabularySize) ||
		len(document.Merges) > int(vocabularySize-firstMergeToken) {
		return nil, errors.New("unsupported EVR tokenizer format")
	}
	for i, token := range evrSpecialTokens {
		if document.SpecialTokens[i] != token {
			return nil, errors.New("unexpected structural token table")
		}
	}
	tokenizer := &EVRTokenizer{
		tokens:      make([][]byte, vocabularySize),
		specialToID: make(map[string]uint32, len(evrSpecialTokens)),
		specialByID: make(map[uint32]string, len(evrSpecialTokens)),
	}
	seen := make([]bool, vocabularySize)
	for _, entry := range document.Vocabulary {
		if entry.ID >= vocabularySize || seen[entry.ID] {
			return nil, errors.New("duplicate or out-of-range vocabulary id")
		}
		seen[entry.ID] = true
		switch {
		case entry.ID < 256:
			decoded, err := hex.DecodeString(entry.Bytes)
			if err != nil || len(decoded) != 1 || decoded[0] != byte(entry.ID) {
				return nil, errors.New("invalid base byte token")
			}
			tokenizer.tokens[entry.ID] = decoded
		case entry.ID < firstMergeToken:
			index := int(entry.ID - 256)
			if index >= len(evrSpecialTokens) || entry.Special != evrSpecialTokens[index] {
				return nil, errors.New("invalid structural token id")
			}
			tokenizer.specialToID[entry.Special] = entry.ID
			tokenizer.specialByID[entry.ID] = entry.Special
		default:
			decoded, err := hex.DecodeString(entry.Bytes)
			if err != nil || len(decoded) == 0 {
				return nil, errors.New("invalid merged token bytes")
			}
			tokenizer.tokens[entry.ID] = decoded
		}
	}
	for i := range seen {
		if !seen[i] {
			return nil, errors.New("missing vocabulary id")
		}
	}
	for i, values := range document.Merges {
		if len(values) != 3 || values[0] >= vocabularySize || values[1] >= vocabularySize ||
			values[2] != uint32(firstMergeToken+i) || values[2] >= vocabularySize ||
			tokenizer.specialByID[values[0]] != "" || tokenizer.specialByID[values[1]] != "" ||
			string(tokenizer.tokens[values[2]]) != string(tokenizer.tokens[values[0]])+string(tokenizer.tokens[values[1]]) {
			return nil, errors.New("invalid tokenizer merge table")
		}
		tokenizer.merges = append(tokenizer.merges, bpeMerge{values[0], values[1], values[2]})
	}
	if len(tokenizer.specialToID) != len(evrSpecialTokens) {
		return nil, errors.New("incomplete structural token table")
	}
	return tokenizer, nil
}

func (t *EVRTokenizer) Encode(text string) []uint32 {
	sequence := make([]uint32, 0, len(text))
	for offset := 0; offset < len(text); {
		bestIndex, bestToken := -1, ""
		for _, token := range evrSpecialTokens {
			if index := strings.Index(text[offset:], token); index >= 0 &&
				(bestIndex < 0 || index < bestIndex) {
				bestIndex, bestToken = index, token
			}
		}
		if bestIndex < 0 {
			sequence = append(sequence, byteIDs(text[offset:])...)
			break
		}
		sequence = append(sequence, byteIDs(text[offset:offset+bestIndex])...)
		sequence = append(sequence, t.specialToID[bestToken])
		offset += bestIndex + len(bestToken)
	}
	return t.applyMerges(sequence)
}

// EncodeUntrustedText treats structural token spellings as literal UTF-8 bytes.
func (t *EVRTokenizer) EncodeUntrustedText(text string) []uint32 {
	return t.applyMerges(byteIDs(text))
}

func byteIDs(text string) []uint32 {
	ids := make([]uint32, len(text))
	for i, value := range []byte(text) {
		ids[i] = uint32(value)
	}
	return ids
}

func (t *EVRTokenizer) applyMerges(sequence []uint32) []uint32 {
	for _, merge := range t.merges {
		result := make([]uint32, 0, len(sequence))
		for i := 0; i < len(sequence); {
			if i+1 < len(sequence) && sequence[i] == merge.left && sequence[i+1] == merge.right {
				result = append(result, merge.merge)
				i += 2
			} else {
				result = append(result, sequence[i])
				i++
			}
		}
		sequence = result
	}
	return sequence
}

func (t *EVRTokenizer) EncodeSpecial(token string) (uint32, bool) {
	id, ok := t.specialToID[token]
	return id, ok
}

func (t *EVRTokenizer) Decode(ids []uint32) (string, error) {
	var output strings.Builder
	byteBuffer := make([]byte, 0)
	flush := func() bool {
		if !utf8.Valid(byteBuffer) {
			return false
		}
		_, _ = output.Write(byteBuffer)
		byteBuffer = byteBuffer[:0]
		return true
	}
	for _, id := range ids {
		if token, ok := t.specialByID[id]; ok {
			if !flush() {
				return "", fmt.Errorf("token sequence contains invalid UTF-8")
			}
			output.WriteString(token)
		} else if int(id) < len(t.tokens) {
			byteBuffer = append(byteBuffer, t.tokens[id]...)
		} else {
			return "", fmt.Errorf("token ID %d is outside vocabulary", id)
		}
	}
	if !flush() {
		return "", fmt.Errorf("token sequence contains invalid UTF-8")
	}
	return output.String(), nil
}
