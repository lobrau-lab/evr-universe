package genesis

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// CASStore provides immutable, content-addressed SHA-256 artifact storage.
type CASStore struct {
	root string
}

// NewCASStore initializes a content-addressed store directory.
func NewCASStore(root string) (*CASStore, error) {
	if strings.TrimSpace(root) == "" {
		return nil, errors.New("CAS root directory is required")
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return nil, err
	}
	return &CASStore{root: root}, nil
}

func (c *CASStore) objectPath(digest string) (string, error) {
	if !sha256PrefixPattern.MatchString(digest) {
		return "", fmt.Errorf("invalid CAS digest %q", digest)
	}
	hexDigest := strings.TrimPrefix(digest, "sha256:")
	return filepath.Join(c.root, hexDigest[:2], hexDigest), nil
}

// Put writes data atomically and returns its immutable sha256:<hex> digest.
func (c *CASStore) Put(data []byte) (string, error) {
	sum := sha256.Sum256(data)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	dst, err := c.objectPath(digest)
	if err != nil {
		return "", err
	}

	// If already present, verify integrity and return without mutating.
	if _, err := os.Stat(dst); err == nil {
		if err := c.Verify(digest); err != nil {
			return "", fmt.Errorf("existing CAS object corrupted: %w", err)
		}
		return digest, nil
	}

	dir := filepath.Dir(dst)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}

	tmp, err := os.CreateTemp(dir, ".cas-tmp-*")
	if err != nil {
		return "", err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return "", err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return "", err
	}
	if err := tmp.Chmod(0o444); err != nil {
		_ = tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if err := os.Rename(tmpPath, dst); err != nil {
		return "", err
	}
	cleanup = false
	return digest, nil
}

// Get reads an immutable artifact and verifies its SHA-256 digest before returning.
func (c *CASStore) Get(digest string) ([]byte, error) {
	p, err := c.objectPath(digest)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(data)
	actual := "sha256:" + hex.EncodeToString(sum[:])
	if actual != digest {
		return nil, fmt.Errorf("CAS corruption detected for %s: actual %s", digest, actual)
	}
	return data, nil
}

// Verify checks that an artifact exists and matches its SHA-256 digest.
func (c *CASStore) Verify(digest string) error {
	_, err := c.Get(digest)
	return err
}

// ListDigests returns all sha256:<hex> digests currently stored in the CAS root.
func (c *CASStore) ListDigests() ([]string, error) {
	var digests []string
	err := filepath.WalkDir(c.root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || strings.HasPrefix(d.Name(), ".cas-tmp-") {
			return nil
		}
		candidate := "sha256:" + d.Name()
		if sha256PrefixPattern.MatchString(candidate) {
			digests = append(digests, candidate)
		}
		return nil
	})
	return digests, err
}
