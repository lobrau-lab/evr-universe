//go:build !(darwin && cgo && evr)

package main

import "errors"

func NewGGUFBackend(string, GGUFArtifact) (BackendEngine, error) {
	return nil, errors.New("native GGUF backend requires building on macOS with CGO_ENABLED=1 -tags evr")
}

func InitNativeGGMLBackend() (string, []string) {
	return "", nil
}
