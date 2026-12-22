//go:build darwin && cgo && evr

package main

/*
#cgo CFLAGS: -I/opt/homebrew/include
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mlx/c/mlx.h"

typedef void       (*fn_mlx_set_error_handler)(mlx_error_handler_func, void*, void (*)(void*));
typedef void       (*fn_mlx_error)(const char*, const int, const char*, ...);
typedef int        (*fn_mlx_version)(mlx_string*);
typedef mlx_string (*fn_mlx_string_new)(void);
typedef const char*(*fn_mlx_string_data)(mlx_string);
typedef int        (*fn_mlx_string_free)(mlx_string);
typedef int        (*fn_mlx_metal_is_available)(bool*);
typedef int        (*fn_mlx_metal_is_nax_available)(bool*);
typedef mlx_stream (*fn_mlx_default_gpu_stream_new)(void);
typedef mlx_stream (*fn_mlx_default_cpu_stream_new)(void);
typedef int        (*fn_mlx_stream_free)(mlx_stream);
typedef mlx_array  (*fn_mlx_array_new)(void);
typedef mlx_array  (*fn_mlx_array_new_float32)(float);
typedef int        (*fn_mlx_add)(mlx_array*, const mlx_array, const mlx_array, const mlx_stream);
typedef int        (*fn_mlx_array_eval)(mlx_array);
typedef int        (*fn_mlx_array_item_float32)(float*, const mlx_array);
typedef int        (*fn_mlx_array_free)(mlx_array);

typedef struct {
	bool has_error;
	char msg[256];
} evr_mlx_err_ctx;

static _Thread_local evr_mlx_err_ctx * g_evr_mlx_tls_err = NULL;

static void evr_mlx_error_callback(const char * msg, void * data) {
	evr_mlx_err_ctx * ctx = (evr_mlx_err_ctx *)data;
	if (!ctx) {
		ctx = g_evr_mlx_tls_err;
	}
	if (!ctx) {
		return;
	}
	ctx->has_error = true;
	if (msg && msg[0] != '\0') {
		snprintf(ctx->msg, sizeof(ctx->msg), "%s", msg);
	} else {
		snprintf(ctx->msg, sizeof(ctx->msg), "unknown MLX error");
	}
}

typedef struct {
	bool  library_loaded;
	bool  sym_set_error_handler;
	bool  sym_version;
	bool  sym_metal_is_available;
	bool  sym_metal_is_nax_available;
	bool  sym_default_gpu_stream;
	bool  sym_array_new_float32;
	bool  sym_add;
	bool  sym_array_eval;
	bool  sym_array_item_float32;
	bool  metal_available;
	bool  nax_available;
	bool  minimal_op_passed;
	float minimal_op_value;
	char  version[128];
	char  error[256];
} evr_mlx_probe_out;

static void evr_probe_libmlxc_opts(
	const char * lib_path,
	const char * inject_error,
	bool force_no_metal,
	evr_mlx_probe_out * out
) {
	memset(out, 0, sizeof(*out));
	void * handle = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
	if (!handle) {
		const char * err = dlerror();
		snprintf(out->error, sizeof(out->error), "dlopen(%s) failed: %s", lib_path, err ? err : "unknown error");
		return;
	}
	out->library_loaded = true;

	fn_mlx_set_error_handler p_set_err = (fn_mlx_set_error_handler)dlsym(handle, "mlx_set_error_handler");
	fn_mlx_error p_mlx_error = (fn_mlx_error)dlsym(handle, "_mlx_error");
	fn_mlx_version p_version = (fn_mlx_version)dlsym(handle, "mlx_version");
	fn_mlx_string_new p_str_new = (fn_mlx_string_new)dlsym(handle, "mlx_string_new");
	fn_mlx_string_data p_str_data = (fn_mlx_string_data)dlsym(handle, "mlx_string_data");
	fn_mlx_string_free p_str_free = (fn_mlx_string_free)dlsym(handle, "mlx_string_free");
	fn_mlx_metal_is_available p_metal = (fn_mlx_metal_is_available)dlsym(handle, "mlx_metal_is_available");
	fn_mlx_metal_is_nax_available p_nax = (fn_mlx_metal_is_nax_available)dlsym(handle, "mlx_metal_is_nax_available");
	fn_mlx_default_gpu_stream_new p_gpu_stream = (fn_mlx_default_gpu_stream_new)dlsym(handle, "mlx_default_gpu_stream_new");
	fn_mlx_default_cpu_stream_new p_cpu_stream = (fn_mlx_default_cpu_stream_new)dlsym(handle, "mlx_default_cpu_stream_new");
	fn_mlx_stream_free p_stream_free = (fn_mlx_stream_free)dlsym(handle, "mlx_stream_free");
	fn_mlx_array_new p_arr_new = (fn_mlx_array_new)dlsym(handle, "mlx_array_new");
	fn_mlx_array_new_float32 p_arr_f32 = (fn_mlx_array_new_float32)dlsym(handle, "mlx_array_new_float32");
	fn_mlx_add p_add = (fn_mlx_add)dlsym(handle, "mlx_add");
	fn_mlx_array_eval p_eval = (fn_mlx_array_eval)dlsym(handle, "mlx_array_eval");
	fn_mlx_array_item_float32 p_item_f32 = (fn_mlx_array_item_float32)dlsym(handle, "mlx_array_item_float32");
	fn_mlx_array_free p_arr_free = (fn_mlx_array_free)dlsym(handle, "mlx_array_free");

	out->sym_set_error_handler = (p_set_err != NULL);
	out->sym_version = (p_version != NULL && p_str_new != NULL && p_str_data != NULL && p_str_free != NULL);
	out->sym_metal_is_available = (p_metal != NULL);
	out->sym_metal_is_nax_available = (p_nax != NULL);
	out->sym_default_gpu_stream = (p_gpu_stream != NULL && p_stream_free != NULL);
	out->sym_array_new_float32 = (p_arr_new != NULL && p_arr_f32 != NULL && p_arr_free != NULL);
	out->sym_add = (p_add != NULL);
	out->sym_array_eval = (p_eval != NULL);
	out->sym_array_item_float32 = (p_item_f32 != NULL);

	if (!out->sym_set_error_handler || !out->sym_version || !out->sym_metal_is_available ||
		!out->sym_array_new_float32 || !out->sym_add || !out->sym_array_eval || !out->sym_array_item_float32) {
		snprintf(out->error, sizeof(out->error), "missing required libmlxc symbols");
		dlclose(handle);
		return;
	}

	evr_mlx_err_ctx err_ctx;
	memset(&err_ctx, 0, sizeof(err_ctx));
	evr_mlx_err_ctx * prev_tls = g_evr_mlx_tls_err;
	g_evr_mlx_tls_err = &err_ctx;

	// Install custom error handler BEFORE any Metal-dependent or MLX runtime call
	// so MLX errors populate err_ctx instead of aborting the evrd process.
	p_set_err(evr_mlx_error_callback, &err_ctx, NULL);

	if (inject_error != NULL && inject_error[0] != '\0' && p_mlx_error != NULL) {
		p_mlx_error(__FILE__, __LINE__, "%s", inject_error);
		if (err_ctx.has_error) {
			snprintf(out->error, sizeof(out->error), "%s", err_ctx.msg);
		}
		p_set_err(NULL, NULL, NULL);
		g_evr_mlx_tls_err = prev_tls;
		dlclose(handle);
		return;
	}

	{
		mlx_string s = p_str_new();
		if (p_version(&s) == 0 && !err_ctx.has_error) {
			const char * txt = p_str_data(s);
			if (txt) {
				snprintf(out->version, sizeof(out->version), "%s", txt);
			}
		}
		p_str_free(s);
	}

	if (force_no_metal) {
		out->metal_available = false;
		out->nax_available = false;
		snprintf(out->error, sizeof(out->error), "Metal device unavailable");
		p_set_err(NULL, NULL, NULL);
		g_evr_mlx_tls_err = prev_tls;
		dlclose(handle);
		return;
	}

	{
		bool avail = false;
		int rc = p_metal(&avail);
		if (rc != 0 || err_ctx.has_error) {
			out->metal_available = false;
			out->nax_available = false;
			if (err_ctx.has_error && err_ctx.msg[0] != '\0') {
				snprintf(out->error, sizeof(out->error), "%s", err_ctx.msg);
			} else {
				snprintf(out->error, sizeof(out->error), "mlx_metal_is_available failed (rc=%d)", rc);
			}
			p_set_err(NULL, NULL, NULL);
			g_evr_mlx_tls_err = prev_tls;
			dlclose(handle);
			return;
		}
		out->metal_available = avail;
	}

	if (!out->metal_available) {
		out->nax_available = false;
		snprintf(out->error, sizeof(out->error), "Metal device unavailable");
		p_set_err(NULL, NULL, NULL);
		g_evr_mlx_tls_err = prev_tls;
		dlclose(handle);
		return;
	}

	if (out->sym_metal_is_nax_available) {
		bool nax = false;
		int rc = p_nax(&nax);
		if (rc == 0 && !err_ctx.has_error) {
			out->nax_available = nax;
		} else {
			// Clear non-fatal NAX query error so Metal op probe can proceed.
			out->nax_available = false;
			err_ctx.has_error = false;
			err_ctx.msg[0] = '\0';
		}
	}

	// Execute a minimal supported operation: 1.5 + 2.5 == 4.0 on GPU (or CPU fallback).
	if (p_stream_free != NULL) {
		mlx_stream s;
		bool have_stream = false;
		if (out->metal_available && p_gpu_stream != NULL) {
			s = p_gpu_stream();
			if (!err_ctx.has_error) {
				have_stream = true;
			}
		} else if (p_cpu_stream != NULL) {
			s = p_cpu_stream();
			if (!err_ctx.has_error) {
				have_stream = true;
			}
		}
		if (err_ctx.has_error) {
			out->metal_available = false;
			out->nax_available = false;
			snprintf(out->error, sizeof(out->error), "%s", err_ctx.msg);
		} else if (have_stream) {
			mlx_array a = p_arr_f32(1.5f);
			mlx_array b = p_arr_f32(2.5f);
			mlx_array r = p_arr_new();
			if (!err_ctx.has_error && p_add(&r, a, b, s) == 0 && !err_ctx.has_error && p_eval(r) == 0 && !err_ctx.has_error) {
				float val = 0.0f;
				if (p_item_f32(&val, r) == 0 && !err_ctx.has_error) {
					out->minimal_op_value = val;
					out->minimal_op_passed = (val > 3.99f && val < 4.01f);
				}
			}
			if (err_ctx.has_error) {
				out->metal_available = false;
				out->nax_available = false;
				out->minimal_op_passed = false;
				snprintf(out->error, sizeof(out->error), "%s", err_ctx.msg);
			} else if (!out->minimal_op_passed) {
				snprintf(out->error, sizeof(out->error), "minimal mlx_add op failed");
			}
			p_arr_free(r);
			p_arr_free(b);
			p_arr_free(a);
			p_stream_free(s);
		}
	}

	// Restore default error handler before closing the handle.
	p_set_err(NULL, NULL, NULL);
	g_evr_mlx_tls_err = prev_tls;
	dlclose(handle);
}
*/
import "C"

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unsafe"
)

const defaultMLXCPath = "/opt/homebrew/lib/libmlxc.dylib"

var mlxProbeMu sync.Mutex

// resolveMLXCPath resolves libmlxc.dylib in strict order:
//  1. Explicit EVR_MLXC_LIB_PATH override
//  2. Bundled EVR.app/Contents/Frameworks/libmlxc.dylib relative to os.Executable()
//  3. Development fallback /opt/homebrew/lib/libmlxc.dylib
func resolveMLXCPath() string {
	if explicit := strings.TrimSpace(os.Getenv("EVR_MLXC_LIB_PATH")); explicit != "" {
		return explicit
	}
	if exe, err := os.Executable(); err == nil {
		bundled := filepath.Clean(filepath.Join(filepath.Dir(exe), "..", "Frameworks", "libmlxc.dylib"))
		if st, stErr := os.Stat(bundled); stErr == nil && !st.IsDir() {
			return bundled
		}
	}
	return defaultMLXCPath
}

// ProbeMLXRuntime probes libmlxc.dylib via dlopen/dlsym for library presence,
// symbol availability, version, Metal readiness, and a minimal mlx_add op.
// It installs a custom MLX error handler before any Metal-dependent call so
// unavailable Metal or MLX runtime errors never abort evrd.
func ProbeMLXRuntime() MLXProbeResult {
	return probeMLXRuntimeWithOptions(resolveMLXCPath(), "", false)
}

func probeMLXRuntimeWithOptions(libPath string, injectError string, forceNoMetal bool) MLXProbeResult {
	mlxProbeMu.Lock()
	defer mlxProbeMu.Unlock()

	cPath := C.CString(libPath)
	defer C.free(unsafe.Pointer(cPath))

	var cInject *C.char
	if injectError != "" {
		cInject = C.CString(injectError)
		defer C.free(unsafe.Pointer(cInject))
	}

	var out C.evr_mlx_probe_out
	C.evr_probe_libmlxc_opts(cPath, cInject, C.bool(forceNoMetal), &out)

	errStr := C.GoString(&out.error[0])
	return MLXProbeResult{
		CGOEnabled:      true,
		LibraryLoaded:   bool(out.library_loaded),
		LibraryPath:     libPath,
		Version:         C.GoString(&out.version[0]),
		MetalAvailable:  bool(out.metal_available),
		NAXAvailable:    bool(out.nax_available),
		MinimalOpPassed: bool(out.minimal_op_passed),
		MinimalOpValue:  float32(out.minimal_op_value),
		SymbolsAvailable: map[string]bool{
			"mlx_set_error_handler":      bool(out.sym_set_error_handler),
			"mlx_version":                bool(out.sym_version),
			"mlx_metal_is_available":     bool(out.sym_metal_is_available),
			"mlx_metal_is_nax_available": bool(out.sym_metal_is_nax_available),
			"mlx_default_gpu_stream_new": bool(out.sym_default_gpu_stream),
			"mlx_array_new_float32":      bool(out.sym_array_new_float32),
			"mlx_add":                    bool(out.sym_add),
			"mlx_array_eval":             bool(out.sym_array_eval),
			"mlx_array_item_float32":     bool(out.sym_array_item_float32),
		},
		ProbeError: errStr,
		Error:      errStr,
	}
}
