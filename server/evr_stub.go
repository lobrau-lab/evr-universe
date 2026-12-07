//go:build !darwin || !cgo || !evr

package main

import "errors"

func NewEVRBackend(string) (BackendEngine, error) {
	return nil, errors.New("native EVR backend is disabled; build on macOS with cgo, -tags evr, and evr/libevr.dylib")
}
