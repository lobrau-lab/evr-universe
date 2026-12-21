//go:build !(darwin && cgo && evr)

package main

// ProbeMLXRuntime reports that native libmlxc probing is unavailable when built
// without macOS CGO + -tags evr.
func ProbeMLXRuntime() MLXProbeResult {
	const msg = "libmlxc probe requires building on macOS with CGO_ENABLED=1 -tags evr"
	return MLXProbeResult{
		CGOEnabled:    false,
		LibraryLoaded: false,
		ProbeError:    msg,
		Error:         msg,
	}
}

func probeMLXRuntimeWithOptions(string, string, bool) MLXProbeResult {
	return ProbeMLXRuntime()
}
