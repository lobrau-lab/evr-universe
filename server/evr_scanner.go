package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	evrBinMagic          = "EVR\x01"
	evrBinHeaderSize     = 52
	evrBinTensorSize     = 72
	evrBinAlignment      = 64
	evrBinDTypeF32       = 1
	evrBinDTypeI8        = 2
	evrBinMaxRank        = 4
	evrBinMaxMetadata    = 64 << 20 // 64 MiB cap on JSON metadata header
	evrBinMaxTensorCount = 1 << 20  // 1M tensor entries sanity ceiling
)

// EVRBinHeader mirrors evr/evr_bin.h (52 bytes, little-endian).
type EVRBinHeader struct {
	Magic         [4]byte
	HeaderBytes   uint32
	Flags         uint32
	VocabSize     uint32
	HiddenSize    uint32
	StateSize     uint32
	NumLayers     uint32
	NumMerges     uint32
	TensorCount   uint32
	MetadataBytes uint64
	PayloadBytes  uint64
}

// EVRArtifact is a validated native .evrbin model discovered on disk.
type EVRArtifact struct {
	ID                string       `json:"id"`
	Path              string       `json:"path"`
	SHA256            string       `json:"sha256"`
	FileBytes         int64        `json:"file_bytes"`
	Header            EVRBinHeader `json:"header"`
	EstimatedMemoryMB int          `json:"estimated_memory_mb"`
}

// ScanWarning records a skipped or invalid model artifact without crashing startup.
type ScanWarning struct {
	Path   string `json:"path"`
	Reason string `json:"reason"`
}

func align64(n uint64) (uint64, bool) {
	rem := n % evrBinAlignment
	if rem == 0 {
		return n, true
	}
	pad := evrBinAlignment - rem
	if n > math.MaxUint64-pad {
		return 0, false
	}
	return n + pad, true
}

func addU64(a, b uint64) (uint64, bool) {
	if a > math.MaxUint64-b {
		return 0, false
	}
	return a + b, true
}

func mulU64(a, b uint64) (uint64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a > math.MaxUint64/b {
		return 0, false
	}
	return a * b, true
}

// EstimateEVRMemoryMB estimates total UMA footprint for a native .evrbin model:
// weight mapping + recurrent state + Metal/runtime scratch buffers + headroom.
func EstimateEVRMemoryMB(fileBytes int64, hdr EVRBinHeader) int {
	weightsMB := float64(fileBytes) / (1024 * 1024)
	// Recurrent state is state_size float32s (4 bytes each), plus logits/scratch buffers.
	stateMB := float64(hdr.StateSize) * 4.0 / (1024 * 1024)
	logitsMB := float64(hdr.VocabSize) * 4.0 / (1024 * 1024)
	// Add 25% Metal/runtime buffer overhead + 64 MB fixed headroom floor.
	total := math.Ceil(weightsMB*1.25 + stateMB*2.0 + logitsMB*2.0 + 64.0)
	if total < 64 {
		return 64
	}
	return int(total)
}

// ValidateEVRBin performs strict header, section-bound, tensor-table, and
// non-overlap validation against the file's actual size, and computes SHA-256.
func ValidateEVRBin(path string) (EVRArtifact, error) {
	clean := filepath.Clean(path)
	linfo, err := os.Lstat(clean)
	if err != nil {
		return EVRArtifact{}, fmt.Errorf("lstat: %w", err)
	}
	if linfo.Mode()&os.ModeSymlink != 0 {
		return EVRArtifact{}, errors.New("symlinks are skipped by default")
	}
	if !linfo.Mode().IsRegular() {
		return EVRArtifact{}, errors.New("not a regular file")
	}
	fileSize := linfo.Size()
	if fileSize < evrBinHeaderSize {
		return EVRArtifact{}, fmt.Errorf("file too small (%d bytes < %d)", fileSize, evrBinHeaderSize)
	}
	uFileSize := uint64(fileSize)

	f, err := os.Open(clean)
	if err != nil {
		return EVRArtifact{}, fmt.Errorf("open: %w", err)
	}
	defer f.Close()

	var hdrBuf [evrBinHeaderSize]byte
	if _, err := io.ReadFull(f, hdrBuf[:]); err != nil {
		return EVRArtifact{}, fmt.Errorf("read header: %w", err)
	}
	hdr := EVRBinHeader{
		HeaderBytes:   binary.LittleEndian.Uint32(hdrBuf[4:8]),
		Flags:         binary.LittleEndian.Uint32(hdrBuf[8:12]),
		VocabSize:     binary.LittleEndian.Uint32(hdrBuf[12:16]),
		HiddenSize:    binary.LittleEndian.Uint32(hdrBuf[16:20]),
		StateSize:     binary.LittleEndian.Uint32(hdrBuf[20:24]),
		NumLayers:     binary.LittleEndian.Uint32(hdrBuf[24:28]),
		NumMerges:     binary.LittleEndian.Uint32(hdrBuf[28:32]),
		TensorCount:   binary.LittleEndian.Uint32(hdrBuf[32:36]),
		MetadataBytes: binary.LittleEndian.Uint64(hdrBuf[36:44]),
		PayloadBytes:  binary.LittleEndian.Uint64(hdrBuf[44:52]),
	}
	copy(hdr.Magic[:], hdrBuf[0:4])

	if string(hdr.Magic[:]) != evrBinMagic {
		return EVRArtifact{}, fmt.Errorf("unexpected magic %q (want %q)", string(hdr.Magic[:]), evrBinMagic)
	}
	if hdr.HeaderBytes != evrBinHeaderSize {
		return EVRArtifact{}, fmt.Errorf("invalid header_bytes %d (want %d)", hdr.HeaderBytes, evrBinHeaderSize)
	}
	if hdr.Flags != 0 {
		return EVRArtifact{}, fmt.Errorf("unsupported flags 0x%x", hdr.Flags)
	}
	if hdr.VocabSize == 0 || hdr.HiddenSize == 0 || hdr.NumLayers == 0 || hdr.TensorCount == 0 {
		return EVRArtifact{}, errors.New("invalid zero dimension or tensor_count in header")
	}
	if hdr.MetadataBytes == 0 || hdr.MetadataBytes > evrBinMaxMetadata {
		return EVRArtifact{}, fmt.Errorf("metadata_bytes out of bounds (%d)", hdr.MetadataBytes)
	}
	if hdr.TensorCount > evrBinMaxTensorCount {
		return EVRArtifact{}, fmt.Errorf("tensor_count out of bounds (%d)", hdr.TensorCount)
	}

	metaEnd, ok := addU64(evrBinHeaderSize, hdr.MetadataBytes)
	if !ok || metaEnd > uFileSize {
		return EVRArtifact{}, errors.New("metadata section exceeds file size")
	}
	tableStart, ok := align64(metaEnd)
	if !ok || tableStart > uFileSize {
		return EVRArtifact{}, errors.New("tensor table start exceeds file size")
	}
	tableBytes, ok := mulU64(uint64(hdr.TensorCount), evrBinTensorSize)
	if !ok {
		return EVRArtifact{}, errors.New("tensor table size overflow")
	}
	tableEnd, ok := addU64(tableStart, tableBytes)
	if !ok || tableEnd > uFileSize {
		return EVRArtifact{}, errors.New("tensor table exceeds file size")
	}
	payloadStart, ok := align64(tableEnd)
	if !ok || payloadStart > uFileSize {
		return EVRArtifact{}, errors.New("payload start exceeds file size")
	}
	payloadEnd, ok := addU64(payloadStart, hdr.PayloadBytes)
	if !ok || payloadEnd > uFileSize {
		return EVRArtifact{}, fmt.Errorf("payload span [%d..%d) exceeds file size %d", payloadStart, payloadEnd, uFileSize)
	}

	// Validate metadata is valid UTF-8 JSON.
	metaBuf := make([]byte, hdr.MetadataBytes)
	if _, err := io.ReadFull(f, metaBuf); err != nil {
		return EVRArtifact{}, fmt.Errorf("read metadata: %w", err)
	}
	if !json.Valid(metaBuf) {
		return EVRArtifact{}, errors.New("metadata block is not valid JSON")
	}

	// Validate every tensor entry (bounds, alignment, dtype*dims == bytes, no overlap).
	if _, err := f.Seek(int64(tableStart), io.SeekStart); err != nil {
		return EVRArtifact{}, fmt.Errorf("seek tensor table: %w", err)
	}
	type span struct {
		name  string
		start uint64
		end   uint64
	}
	spans := make([]span, 0, hdr.TensorCount)
	var entryBuf [evrBinTensorSize]byte
	for i := uint32(0); i < hdr.TensorCount; i++ {
		if _, err := io.ReadFull(f, entryBuf[:]); err != nil {
			return EVRArtifact{}, fmt.Errorf("read tensor entry %d: %w", i, err)
		}
		nameBytes := entryBuf[0:32]
		nul := 0
		for nul < len(nameBytes) && nameBytes[nul] != 0 {
			nul++
		}
		name := string(nameBytes[:nul])
		if name == "" {
			return EVRArtifact{}, fmt.Errorf("tensor %d has empty name", i)
		}
		dtype := binary.LittleEndian.Uint32(entryBuf[32:36])
		var elemSize uint64
		switch dtype {
		case evrBinDTypeF32:
			elemSize = 4
		case evrBinDTypeI8:
			elemSize = 1
		default:
			return EVRArtifact{}, fmt.Errorf("tensor %q has unsupported dtype %d", name, dtype)
		}
		rank := binary.LittleEndian.Uint32(entryBuf[36:40])
		if rank == 0 || rank > evrBinMaxRank {
			return EVRArtifact{}, fmt.Errorf("tensor %q has invalid rank %d", name, rank)
		}
		elems := uint64(1)
		for d := uint32(0); d < evrBinMaxRank; d++ {
			dim := binary.LittleEndian.Uint32(entryBuf[40+d*4 : 44+d*4])
			if d < rank {
				if dim == 0 {
					return EVRArtifact{}, fmt.Errorf("tensor %q has zero dim at axis %d", name, d)
				}
				elems, ok = mulU64(elems, uint64(dim))
				if !ok {
					return EVRArtifact{}, fmt.Errorf("tensor %q dimension product overflow", name)
				}
			} else if dim != 0 {
				return EVRArtifact{}, fmt.Errorf("tensor %q has non-zero unused dim at axis %d", name, d)
			}
		}
		expectedBytes, ok := mulU64(elems, elemSize)
		if !ok {
			return EVRArtifact{}, fmt.Errorf("tensor %q byte size overflow", name)
		}
		offset := binary.LittleEndian.Uint64(entryBuf[56:64])
		nbytes := binary.LittleEndian.Uint64(entryBuf[64:72])
		if nbytes != expectedBytes {
			return EVRArtifact{}, fmt.Errorf("tensor %q bytes=%d != expected %d", name, nbytes, expectedBytes)
		}
		if offset%evrBinAlignment != 0 {
			return EVRArtifact{}, fmt.Errorf("tensor %q offset %d is not %d-byte aligned", name, offset, evrBinAlignment)
		}
		end, ok := addU64(offset, nbytes)
		if !ok || offset < payloadStart || end > payloadEnd {
			return EVRArtifact{}, fmt.Errorf("tensor %q span [%d..%d) outside payload [%d..%d)", name, offset, end, payloadStart, payloadEnd)
		}
		spans = append(spans, span{name: name, start: offset, end: end})
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return EVRArtifact{}, fmt.Errorf("overlapping tensors %q and %q", spans[i-1].name, spans[i].name)
		}
	}

	// Hash the complete artifact so loaded weights are auditable.
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return EVRArtifact{}, fmt.Errorf("seek for sha256: %w", err)
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return EVRArtifact{}, fmt.Errorf("sha256: %w", err)
	}
	stem := strings.TrimSuffix(filepath.Base(clean), filepath.Ext(clean))
	return EVRArtifact{
		ID:                "evr/" + stem,
		Path:              clean,
		SHA256:            "sha256:" + hex.EncodeToString(h.Sum(nil)),
		FileBytes:         fileSize,
		Header:            hdr,
		EstimatedMemoryMB: EstimateEVRMemoryMB(fileSize, hdr),
	}, nil
}

// hasEVRMagicPrefix reads only the first 4 bytes of path to avoid opening or
// hashing unrelated files during model-root discovery.
func hasEVRMagicPrefix(path string) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	var prefix [4]byte
	n, err := io.ReadFull(f, prefix[:])
	if err != nil {
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return false, nil
		}
		return false, err
	}
	return n == 4 && string(prefix[:]) == evrBinMagic, nil
}

// ScanEVRModelRoot walks root without following symlinks, sniffs 4-byte magic
// headers, validates every EVR\x01 candidate, and skips invalid files with
// structured warnings rather than failing startup.
func ScanEVRModelRoot(root string) ([]EVRArtifact, []ScanWarning, error) {
	root = strings.TrimSpace(root)
	if root == "" {
		return nil, nil, nil
	}
	cleanRoot := filepath.Clean(root)
	info, err := os.Lstat(cleanRoot)
	if err != nil {
		return nil, nil, fmt.Errorf("stat model root %q: %w", cleanRoot, err)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil, nil, fmt.Errorf("model root %q must not be a symlink", cleanRoot)
	}
	if !info.IsDir() {
		return nil, nil, fmt.Errorf("model root %q is not a directory", cleanRoot)
	}

	var artifacts []EVRArtifact
	var warnings []ScanWarning
	seenIDs := make(map[string]string)

	err = filepath.WalkDir(cleanRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			warnings = append(warnings, ScanWarning{Path: path, Reason: walkErr.Error()})
			return nil
		}
		if path != cleanRoot {
			name := d.Name()
			if strings.HasPrefix(name, ".") || name == "_archive_unused" {
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}
		}
		if d.Type()&os.ModeSymlink != 0 {
			if strings.EqualFold(filepath.Ext(path), ".evrbin") {
				warnings = append(warnings, ScanWarning{Path: path, Reason: "symlink skipped by default"})
			}
			return nil
		}
		if d.IsDir() {
			return nil
		}
		isEVRExt := strings.EqualFold(filepath.Ext(path), ".evrbin")
		matched, prefixErr := hasEVRMagicPrefix(path)
		if prefixErr != nil {
			if isEVRExt {
				warnings = append(warnings, ScanWarning{Path: path, Reason: prefixErr.Error()})
			}
			return nil
		}
		if !matched {
			if isEVRExt {
				warnings = append(warnings, ScanWarning{Path: path, Reason: "file has .evrbin extension but lacks EVR\\x01 magic"})
			}
			return nil
		}
		art, valErr := ValidateEVRBin(path)
		if valErr != nil {
			warnings = append(warnings, ScanWarning{Path: path, Reason: valErr.Error()})
			return nil
		}
		if prev, dup := seenIDs[art.ID]; dup {
			warnings = append(warnings, ScanWarning{
				Path:   path,
				Reason: fmt.Sprintf("duplicate model ID %q (already discovered at %s)", art.ID, prev),
			})
			return nil
		}
		seenIDs[art.ID] = path
		artifacts = append(artifacts, art)
		return nil
	})
	if err != nil {
		return artifacts, warnings, err
	}
	sort.Slice(artifacts, func(i, j int) bool { return artifacts[i].ID < artifacts[j].ID })
	return artifacts, warnings, nil
}

// RegisterNativeEVRModels scans root for validated .evrbin artifacts and
// registers them as native in-process EVR backends (lazy-loaded on first use,
// unloadable via the residency manager). Invalid models are skipped with
// structured warnings so startup never crashes.
func RegisterNativeEVRModels(root string, registry *ProviderRegistry) ([]EVRArtifact, []ScanWarning, error) {
	artifacts, warnings, err := ScanEVRModelRoot(root)
	if err != nil {
		return nil, warnings, err
	}
	var registered []EVRArtifact
	for _, art := range artifacts {
		backend, err := NewEVRBackend(art.Path)
		if err != nil {
			warnings = append(warnings, ScanWarning{Path: art.Path, Reason: fmt.Sprintf("native load failed: %v", err)})
			continue
		}
		if binder, ok := backend.(interface {
			BindRegistry(r *ProviderRegistry, id string, memoryMB int)
		}); ok {
			binder.BindRegistry(registry, art.ID, art.EstimatedMemoryMB)
		}
		if err := registry.Register(art.ID, "evr-native", backend); err != nil {
			warnings = append(warnings, ScanWarning{Path: art.Path, Reason: fmt.Sprintf("register skipped: %v", err)})
			continue
		}
		log.Printf("registered native EVR model %s (%d MB est., %s) from %s",
			art.ID, art.EstimatedMemoryMB, art.SHA256[:19], art.Path)
		registered = append(registered, art)
	}
	return registered, warnings, nil
}
