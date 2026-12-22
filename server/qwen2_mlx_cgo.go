//go:build darwin && cgo && evr

package main

/*
#cgo CFLAGS: -I/opt/homebrew/include
#cgo LDFLAGS: -lm
#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mlx/c/mlx.h"

#define EVR_QWEN2_LAYERS 28

typedef void       (*q2_set_error_handler)(mlx_error_handler_func, void*, void (*)(void*));
typedef int        (*q2_metal_is_available)(bool*);
typedef mlx_device (*q2_device_new_type)(mlx_device_type, int);
typedef int        (*q2_device_free)(mlx_device);
typedef int        (*q2_set_default_device)(mlx_device);
typedef mlx_stream (*q2_default_gpu_stream_new)(void);
typedef mlx_stream (*q2_default_cpu_stream_new)(void);
typedef int        (*q2_stream_free)(mlx_stream);
typedef mlx_array  (*q2_array_new)(void);
typedef mlx_array  (*q2_array_new_data)(const void*, const int*, int, mlx_dtype);
typedef int        (*q2_array_eval)(mlx_array);
typedef int        (*q2_array_free)(mlx_array);
typedef const float* (*q2_array_data_float32)(const mlx_array);
typedef int        (*q2_clear_cache)(void);

typedef mlx_map_string_to_array  (*q2_map_arr_new)(void);
typedef int                      (*q2_map_arr_free)(mlx_map_string_to_array);
typedef int                      (*q2_map_arr_get)(mlx_array*, const mlx_map_string_to_array, const char*);
typedef mlx_map_string_to_string (*q2_map_str_new)(void);
typedef int                      (*q2_map_str_free)(mlx_map_string_to_string);
typedef int                      (*q2_load_safetensors)(mlx_map_string_to_array*, mlx_map_string_to_string*, const char*, const mlx_stream);

typedef int (*q2_take_axis)(mlx_array*, const mlx_array, const mlx_array, int, const mlx_stream);
typedef int (*q2_dequantize)(mlx_array*, const mlx_array, const mlx_array, const mlx_array, mlx_optional_int, mlx_optional_int, const char*, const mlx_array, mlx_optional_dtype, const mlx_stream);
typedef int (*q2_quantized_matmul)(mlx_array*, const mlx_array, const mlx_array, const mlx_array, const mlx_array, bool, mlx_optional_int, mlx_optional_int, const char*, const mlx_stream);
typedef int (*q2_add)(mlx_array*, const mlx_array, const mlx_array, const mlx_stream);
typedef int (*q2_multiply)(mlx_array*, const mlx_array, const mlx_array, const mlx_stream);
typedef int (*q2_sigmoid)(mlx_array*, const mlx_array, const mlx_stream);
typedef int (*q2_reshape)(mlx_array*, const mlx_array, const int*, size_t, const mlx_stream);
typedef int (*q2_transpose_axes)(mlx_array*, const mlx_array, const int*, size_t, const mlx_stream);
typedef int (*q2_slice)(mlx_array*, const mlx_array, const int*, size_t, const int*, size_t, const int*, size_t, const mlx_stream);
typedef int (*q2_slice_update)(mlx_array*, const mlx_array, const mlx_array, const int*, size_t, const int*, size_t, const int*, size_t, const mlx_stream);
typedef int (*q2_zeros)(mlx_array*, const int*, size_t, mlx_dtype, const mlx_stream);
typedef int (*q2_astype)(mlx_array*, const mlx_array, mlx_dtype, const mlx_stream);

typedef int (*q2_fast_rms_norm)(mlx_array*, const mlx_array, const mlx_array, float, const mlx_stream);
typedef int (*q2_fast_rope)(mlx_array*, const mlx_array, int, bool, mlx_optional_float, float, int, const mlx_array, const mlx_stream);
typedef int (*q2_fast_sdpa)(mlx_array*, const mlx_array, const mlx_array, const mlx_array, float, int, const char*, const mlx_array, const mlx_array, bool, const mlx_stream);

typedef struct {
	bool has_error;
	char msg[256];
} evr_q2_err_ctx;

static _Thread_local evr_q2_err_ctx * g_evr_q2_tls_err = NULL;

static void evr_q2_error_callback(const char * msg, void * data) {
	evr_q2_err_ctx * ctx = (evr_q2_err_ctx *)data;
	if (!ctx) ctx = g_evr_q2_tls_err;
	if (!ctx) return;
	ctx->has_error = true;
	snprintf(ctx->msg, sizeof(ctx->msg), "%s", (msg && msg[0]) ? msg : "unknown MLX error");
}

typedef struct {
	void * handle;
	q2_set_error_handler      set_error_handler;
	q2_metal_is_available     metal_is_available;
	q2_device_new_type        device_new_type;
	q2_device_free            device_free;
	q2_set_default_device     set_default_device;
	q2_default_gpu_stream_new default_gpu_stream_new;
	q2_default_cpu_stream_new default_cpu_stream_new;
	q2_stream_free            stream_free;
	q2_array_new              array_new;
	q2_array_new_data         array_new_data;
	q2_array_eval             array_eval;
	q2_array_free             array_free;
	q2_array_data_float32     array_data_float32;
	q2_clear_cache            clear_cache;
	q2_map_arr_new            map_arr_new;
	q2_map_arr_free           map_arr_free;
	q2_map_arr_get            map_arr_get;
	q2_map_str_new            map_str_new;
	q2_map_str_free           map_str_free;
	q2_load_safetensors       load_safetensors;
	q2_take_axis              take_axis;
	q2_dequantize             dequantize;
	q2_quantized_matmul       quantized_matmul;
	q2_add                    add;
	q2_multiply               multiply;
	q2_sigmoid                sigmoid;
	q2_reshape                reshape;
	q2_transpose_axes         transpose_axes;
	q2_slice                  slice;
	q2_slice_update           slice_update;
	q2_zeros                  zeros;
	q2_astype                 astype;
	q2_fast_rms_norm          fast_rms_norm;
	q2_fast_rope              fast_rope;
	q2_fast_sdpa              fast_sdpa;
} evr_q2_api;

typedef struct {
	mlx_array weight;
	mlx_array scales;
	mlx_array biases;
	bool      has_bias;
	mlx_array bias;
} evr_q2_qlinear;

typedef struct {
	mlx_array      input_layernorm;
	mlx_array      post_attention_layernorm;
	evr_q2_qlinear q_proj;
	evr_q2_qlinear k_proj;
	evr_q2_qlinear v_proj;
	evr_q2_qlinear o_proj;
	evr_q2_qlinear gate_proj;
	evr_q2_qlinear up_proj;
	evr_q2_qlinear down_proj;
} evr_q2_layer;

typedef struct {
	evr_q2_api     api;
	mlx_stream     stream;
	bool           using_gpu;
	int            num_layers;
	int            hidden_size;
	int            num_heads;
	int            num_kv_heads;
	int            head_dim;
	int            vocab_size;
	int            quant_bits;
	int            quant_group_size;
	float          rms_norm_eps;
	float          rope_theta;
	evr_q2_qlinear embed_tokens;
	mlx_array      norm_weight;
	evr_q2_qlinear lm_head;
	evr_q2_layer   layers[EVR_QWEN2_LAYERS];
} evr_q2_model;

typedef struct {
	int       capacity;
	int       length;
	mlx_array k[EVR_QWEN2_LAYERS];
	mlx_array v[EVR_QWEN2_LAYERS];
} evr_q2_kv_cache;

#define LOAD_SYM(api_ptr, field, sym_name) do { \
	(api_ptr)->field = dlsym((api_ptr)->handle, sym_name); \
	if (!(api_ptr)->field) { \
		snprintf(err_buf, err_len, "missing libmlxc symbol: %s", sym_name); \
		return -1; \
	} \
} while (0)

static int evr_q2_load_api(const char * lib_path, evr_q2_api * api, char * err_buf, size_t err_len) {
	memset(api, 0, sizeof(*api));
	api->handle = dlopen(lib_path, RTLD_LAZY | RTLD_LOCAL);
	if (!api->handle) {
		const char * e = dlerror();
		snprintf(err_buf, err_len, "dlopen(%s) failed: %s", lib_path, e ? e : "unknown");
		return -1;
	}
	LOAD_SYM(api, set_error_handler, "mlx_set_error_handler");
	LOAD_SYM(api, metal_is_available, "mlx_metal_is_available");
	LOAD_SYM(api, device_new_type, "mlx_device_new_type");
	LOAD_SYM(api, device_free, "mlx_device_free");
	LOAD_SYM(api, set_default_device, "mlx_set_default_device");
	LOAD_SYM(api, default_gpu_stream_new, "mlx_default_gpu_stream_new");
	LOAD_SYM(api, default_cpu_stream_new, "mlx_default_cpu_stream_new");
	LOAD_SYM(api, stream_free, "mlx_stream_free");
	LOAD_SYM(api, array_new, "mlx_array_new");
	LOAD_SYM(api, array_new_data, "mlx_array_new_data");
	LOAD_SYM(api, array_eval, "mlx_array_eval");
	LOAD_SYM(api, array_free, "mlx_array_free");
	LOAD_SYM(api, array_data_float32, "mlx_array_data_float32");
	LOAD_SYM(api, clear_cache, "mlx_clear_cache");
	LOAD_SYM(api, map_arr_new, "mlx_map_string_to_array_new");
	LOAD_SYM(api, map_arr_free, "mlx_map_string_to_array_free");
	LOAD_SYM(api, map_arr_get, "mlx_map_string_to_array_get");
	LOAD_SYM(api, map_str_new, "mlx_map_string_to_string_new");
	LOAD_SYM(api, map_str_free, "mlx_map_string_to_string_free");
	LOAD_SYM(api, load_safetensors, "mlx_load_safetensors");
	LOAD_SYM(api, take_axis, "mlx_take_axis");
	LOAD_SYM(api, dequantize, "mlx_dequantize");
	LOAD_SYM(api, quantized_matmul, "mlx_quantized_matmul");
	LOAD_SYM(api, add, "mlx_add");
	LOAD_SYM(api, multiply, "mlx_multiply");
	LOAD_SYM(api, sigmoid, "mlx_sigmoid");
	LOAD_SYM(api, reshape, "mlx_reshape");
	LOAD_SYM(api, transpose_axes, "mlx_transpose_axes");
	LOAD_SYM(api, slice, "mlx_slice");
	LOAD_SYM(api, slice_update, "mlx_slice_update");
	LOAD_SYM(api, zeros, "mlx_zeros");
	LOAD_SYM(api, astype, "mlx_astype");
	LOAD_SYM(api, fast_rms_norm, "mlx_fast_rms_norm");
	LOAD_SYM(api, fast_rope, "mlx_fast_rope");
	LOAD_SYM(api, fast_sdpa, "mlx_fast_scaled_dot_product_attention");
	return 0;
}

static int evr_q2_get_tensor(
	evr_q2_api * api,
	mlx_map_string_to_array weights,
	const char * name,
	mlx_array * dst,
	char * err_buf,
	size_t err_len
) {
	*dst = api->array_new();
	if (api->map_arr_get(dst, weights, name) != 0) {
		snprintf(err_buf, err_len, "missing tensor in loaded safetensors map: %s", name);
		return -1;
	}
	return 0;
}

static int evr_q2_get_qlinear(
	evr_q2_api * api,
	mlx_map_string_to_array weights,
	const char * prefix,
	bool has_bias,
	evr_q2_qlinear * ql,
	char * err_buf,
	size_t err_len
) {
	char key[160];
	ql->has_bias = has_bias;
	snprintf(key, sizeof(key), "%s.weight", prefix);
	if (evr_q2_get_tensor(api, weights, key, &ql->weight, err_buf, err_len) != 0) return -1;
	snprintf(key, sizeof(key), "%s.scales", prefix);
	if (evr_q2_get_tensor(api, weights, key, &ql->scales, err_buf, err_len) != 0) return -1;
	snprintf(key, sizeof(key), "%s.biases", prefix);
	if (evr_q2_get_tensor(api, weights, key, &ql->biases, err_buf, err_len) != 0) return -1;
	if (has_bias) {
		snprintf(key, sizeof(key), "%s.bias", prefix);
		if (evr_q2_get_tensor(api, weights, key, &ql->bias, err_buf, err_len) != 0) return -1;
	}
	return 0;
}

static void evr_q2_free_qlinear(evr_q2_api * api, evr_q2_qlinear * ql) {
	if (ql->weight.ctx) api->array_free(ql->weight);
	if (ql->scales.ctx) api->array_free(ql->scales);
	if (ql->biases.ctx) api->array_free(ql->biases);
	if (ql->has_bias && ql->bias.ctx) api->array_free(ql->bias);
	memset(ql, 0, sizeof(*ql));
}

static void evr_q2_model_free(evr_q2_model * m) {
	if (!m) return;
	evr_q2_api * api = &m->api;
	if (api->handle) {
		evr_q2_free_qlinear(api, &m->embed_tokens);
		if (m->norm_weight.ctx) api->array_free(m->norm_weight);
		evr_q2_free_qlinear(api, &m->lm_head);
		for (int i = 0; i < EVR_QWEN2_LAYERS; i++) {
			if (m->layers[i].input_layernorm.ctx) api->array_free(m->layers[i].input_layernorm);
			if (m->layers[i].post_attention_layernorm.ctx) api->array_free(m->layers[i].post_attention_layernorm);
			evr_q2_free_qlinear(api, &m->layers[i].q_proj);
			evr_q2_free_qlinear(api, &m->layers[i].k_proj);
			evr_q2_free_qlinear(api, &m->layers[i].v_proj);
			evr_q2_free_qlinear(api, &m->layers[i].o_proj);
			evr_q2_free_qlinear(api, &m->layers[i].gate_proj);
			evr_q2_free_qlinear(api, &m->layers[i].up_proj);
			evr_q2_free_qlinear(api, &m->layers[i].down_proj);
		}
		if (m->stream.ctx) api->stream_free(m->stream);
		if (m->using_gpu && api->clear_cache) api->clear_cache();
		dlclose(api->handle);
		api->handle = NULL;
	}
	free(m);
}

static evr_q2_model * evr_q2_model_load(
	const char * lib_path,
	const char * weights_path,
	int device_mode, // 0=auto, 1=gpu, 2=cpu
	int num_layers,
	int hidden_size,
	int num_heads,
	int num_kv_heads,
	int head_dim,
	int vocab_size,
	int quant_bits,
	int quant_group_size,
	float rms_norm_eps,
	float rope_theta,
	char * err_buf,
	size_t err_len
) {
	evr_q2_model * m = (evr_q2_model *)calloc(1, sizeof(evr_q2_model));
	if (!m) {
		snprintf(err_buf, err_len, "oom allocating evr_q2_model");
		return NULL;
	}
	if (evr_q2_load_api(lib_path, &m->api, err_buf, err_len) != 0) {
		evr_q2_model_free(m);
		return NULL;
	}
	evr_q2_api * api = &m->api;

	evr_q2_err_ctx err_ctx;
	memset(&err_ctx, 0, sizeof(err_ctx));
	evr_q2_err_ctx * prev_tls = g_evr_q2_tls_err;
	g_evr_q2_tls_err = &err_ctx;
	api->set_error_handler(evr_q2_error_callback, &err_ctx, NULL);

	bool use_gpu = false;
	if (device_mode == 2) {
		use_gpu = false;
	} else {
		bool metal_ok = false;
		if (api->metal_is_available(&metal_ok) == 0 && !err_ctx.has_error && metal_ok) {
			mlx_stream test_s = api->default_gpu_stream_new();
			if (!err_ctx.has_error && test_s.ctx) {
				m->stream = test_s;
				use_gpu = true;
			} else {
				if (test_s.ctx) api->stream_free(test_s);
				err_ctx.has_error = false;
				err_ctx.msg[0] = '\0';
			}
		} else {
			err_ctx.has_error = false;
			err_ctx.msg[0] = '\0';
		}
		if (!use_gpu && device_mode == 1) {
			snprintf(err_buf, err_len, "Metal GPU requested but unavailable");
			api->set_error_handler(NULL, NULL, NULL);
			g_evr_q2_tls_err = prev_tls;
			evr_q2_model_free(m);
			return NULL;
		}
	}
	if (!use_gpu) {
		mlx_device cpu_dev = api->device_new_type(MLX_CPU, 0);
		api->set_default_device(cpu_dev);
		api->device_free(cpu_dev);
		m->stream = api->default_cpu_stream_new();
		if (err_ctx.has_error || !m->stream.ctx) {
			snprintf(err_buf, err_len, "failed to create CPU stream: %s", err_ctx.msg);
			api->set_error_handler(NULL, NULL, NULL);
			g_evr_q2_tls_err = prev_tls;
			evr_q2_model_free(m);
			return NULL;
		}
	} else {
		mlx_device gpu_dev = api->device_new_type(MLX_GPU, 0);
		api->set_default_device(gpu_dev);
		api->device_free(gpu_dev);
	}
	m->using_gpu = use_gpu;
	m->num_layers = num_layers;
	m->hidden_size = hidden_size;
	m->num_heads = num_heads;
	m->num_kv_heads = num_kv_heads;
	m->head_dim = head_dim;
	m->vocab_size = vocab_size;
	m->quant_bits = quant_bits;
	m->quant_group_size = quant_group_size;
	m->rms_norm_eps = rms_norm_eps;
	m->rope_theta = rope_theta;

	mlx_map_string_to_array weights = api->map_arr_new();
	mlx_map_string_to_string meta = api->map_str_new();
	// MLX file Load ops only execute on the CPU stream (zero-copy into Apple Silicon UMA),
	// while all transformer forward ops execute on m->stream (Metal GPU when available).
	mlx_stream load_stream = api->default_cpu_stream_new();
	int load_rc = api->load_safetensors(&weights, &meta, weights_path, load_stream);
	api->stream_free(load_stream);
	if (load_rc != 0 || err_ctx.has_error) {
		snprintf(err_buf, err_len, "mlx_load_safetensors failed: %s", err_ctx.msg);
		api->map_arr_free(weights);
		api->map_str_free(meta);
		api->set_error_handler(NULL, NULL, NULL);
		g_evr_q2_tls_err = prev_tls;
		evr_q2_model_free(m);
		return NULL;
	}
	api->map_str_free(meta);

	bool ok = true;
	if (evr_q2_get_qlinear(api, weights, "model.embed_tokens", false, &m->embed_tokens, err_buf, err_len) != 0) ok = false;
	if (ok && evr_q2_get_tensor(api, weights, "model.norm.weight", &m->norm_weight, err_buf, err_len) != 0) ok = false;
	if (ok && evr_q2_get_qlinear(api, weights, "lm_head", false, &m->lm_head, err_buf, err_len) != 0) ok = false;

	for (int i = 0; ok && i < num_layers; i++) {
		char p[128];
		snprintf(p, sizeof(p), "model.layers.%d.input_layernorm.weight", i);
		if (evr_q2_get_tensor(api, weights, p, &m->layers[i].input_layernorm, err_buf, err_len) != 0) { ok = false; break; }
		snprintf(p, sizeof(p), "model.layers.%d.post_attention_layernorm.weight", i);
		if (evr_q2_get_tensor(api, weights, p, &m->layers[i].post_attention_layernorm, err_buf, err_len) != 0) { ok = false; break; }

		snprintf(p, sizeof(p), "model.layers.%d.self_attn.q_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, true, &m->layers[i].q_proj, err_buf, err_len) != 0) { ok = false; break; }
		snprintf(p, sizeof(p), "model.layers.%d.self_attn.k_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, true, &m->layers[i].k_proj, err_buf, err_len) != 0) { ok = false; break; }
		snprintf(p, sizeof(p), "model.layers.%d.self_attn.v_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, true, &m->layers[i].v_proj, err_buf, err_len) != 0) { ok = false; break; }
		snprintf(p, sizeof(p), "model.layers.%d.self_attn.o_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, false, &m->layers[i].o_proj, err_buf, err_len) != 0) { ok = false; break; }

		snprintf(p, sizeof(p), "model.layers.%d.mlp.gate_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, false, &m->layers[i].gate_proj, err_buf, err_len) != 0) { ok = false; break; }
		snprintf(p, sizeof(p), "model.layers.%d.mlp.up_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, false, &m->layers[i].up_proj, err_buf, err_len) != 0) { ok = false; break; }
		snprintf(p, sizeof(p), "model.layers.%d.mlp.down_proj", i);
		if (evr_q2_get_qlinear(api, weights, p, false, &m->layers[i].down_proj, err_buf, err_len) != 0) { ok = false; break; }
	}

	api->map_arr_free(weights);
	api->set_error_handler(NULL, NULL, NULL);
	g_evr_q2_tls_err = prev_tls;

	if (!ok || err_ctx.has_error) {
		if (err_buf[0] == '\0' && err_ctx.has_error) {
			snprintf(err_buf, err_len, "%s", err_ctx.msg);
		}
		evr_q2_model_free(m);
		return NULL;
	}
	return m;
}

static evr_q2_kv_cache * evr_q2_kv_new(evr_q2_model * m, int capacity, char * err_buf, size_t err_len) {
	evr_q2_kv_cache * kv = (evr_q2_kv_cache *)calloc(1, sizeof(evr_q2_kv_cache));
	if (!kv) {
		snprintf(err_buf, err_len, "oom allocating kv cache");
		return NULL;
	}
	kv->capacity = capacity;
	kv->length = 0;

	evr_q2_api * api = &m->api;
	evr_q2_err_ctx err_ctx;
	memset(&err_ctx, 0, sizeof(err_ctx));
	evr_q2_err_ctx * prev_tls = g_evr_q2_tls_err;
	g_evr_q2_tls_err = &err_ctx;
	api->set_error_handler(evr_q2_error_callback, &err_ctx, NULL);

	int shape[4] = {1, m->num_kv_heads, capacity, m->head_dim};
	for (int i = 0; i < m->num_layers; i++) {
		kv->k[i] = api->array_new();
		kv->v[i] = api->array_new();
		if (api->zeros(&kv->k[i], shape, 4, MLX_BFLOAT16, m->stream) != 0 ||
			api->zeros(&kv->v[i], shape, 4, MLX_BFLOAT16, m->stream) != 0 ||
			err_ctx.has_error) {
			snprintf(err_buf, err_len, "kv cache alloc layer %d failed: %s", i, err_ctx.msg);
			for (int j = 0; j <= i; j++) {
				if (kv->k[j].ctx) api->array_free(kv->k[j]);
				if (kv->v[j].ctx) api->array_free(kv->v[j]);
			}
			free(kv);
			api->set_error_handler(NULL, NULL, NULL);
			g_evr_q2_tls_err = prev_tls;
			return NULL;
		}
	}

	api->set_error_handler(NULL, NULL, NULL);
	g_evr_q2_tls_err = prev_tls;
	return kv;
}

static void evr_q2_kv_free(evr_q2_model * m, evr_q2_kv_cache * kv) {
	if (!kv) return;
	if (m && m->api.handle) {
		for (int i = 0; i < m->num_layers; i++) {
			if (kv->k[i].ctx) m->api.array_free(kv->k[i]);
			if (kv->v[i].ctx) m->api.array_free(kv->v[i]);
		}
	}
	free(kv);
}

static int evr_q2_qlinear_forward(
	evr_q2_model * m,
	const mlx_array x,
	const evr_q2_qlinear * ql,
	mlx_array * out
) {
	evr_q2_api * api = &m->api;
	mlx_optional_int gs = {m->quant_group_size, true};
	mlx_optional_int bits = {m->quant_bits, true};
	mlx_array y = api->array_new();
	if (api->quantized_matmul(&y, x, ql->weight, ql->scales, ql->biases, true, gs, bits, "affine", m->stream) != 0) {
		api->array_free(y);
		return -1;
	}
	if (ql->has_bias) {
		mlx_array yb = api->array_new();
		if (api->add(&yb, y, ql->bias, m->stream) != 0) {
			api->array_free(y);
			api->array_free(yb);
			return -1;
		}
		api->array_free(y);
		*out = yb;
		return 0;
	}
	*out = y;
	return 0;
}

static int evr_q2_embed(
	evr_q2_model * m,
	const int32_t * token_ids,
	int seq_len,
	mlx_array * out
) {
	evr_q2_api * api = &m->api;
	int idx_shape[2] = {1, seq_len};
	mlx_array idx = api->array_new_data(token_ids, idx_shape, 2, MLX_INT32);
	if (!idx.ctx) {
		return -1;
	}

	mlx_array w_sel = api->array_new();
	mlx_array s_sel = api->array_new();
	mlx_array b_sel = api->array_new();
	int rc = 0;
	if (api->take_axis(&w_sel, m->embed_tokens.weight, idx, 0, m->stream) != 0 ||
		api->take_axis(&s_sel, m->embed_tokens.scales, idx, 0, m->stream) != 0 ||
		api->take_axis(&b_sel, m->embed_tokens.biases, idx, 0, m->stream) != 0) {
		rc = -1;
	}
	api->array_free(idx);
	if (rc != 0) {
		api->array_free(w_sel);
		api->array_free(s_sel);
		api->array_free(b_sel);
		return -1;
	}

	mlx_optional_int gs = {m->quant_group_size, true};
	mlx_optional_int bits = {m->quant_bits, true};
	mlx_optional_dtype dt = {MLX_BFLOAT16, true};
	mlx_array emb = api->array_new();
	rc = api->dequantize(&emb, w_sel, s_sel, b_sel, gs, bits, "affine", mlx_array_empty, dt, m->stream);
	api->array_free(w_sel);
	api->array_free(s_sel);
	api->array_free(b_sel);
	if (rc != 0) {
		api->array_free(emb);
		return -1;
	}
	*out = emb;
	return 0;
}

static int evr_q2_layer_forward(
	evr_q2_model * m,
	int layer_idx,
	const mlx_array x,
	int seq_len,
	evr_q2_kv_cache * kv,
	int offset,
	mlx_array * out
) {
	evr_q2_api * api = &m->api;
	evr_q2_layer * l = &m->layers[layer_idx];
	mlx_array null_arr = mlx_array_empty;

	// 1. Pre-attention RMSNorm
	mlx_array h = api->array_new();
	if (api->fast_rms_norm(&h, x, l->input_layernorm, m->rms_norm_eps, m->stream) != 0) {
		api->array_free(null_arr); api->array_free(h); return -1;
	}

	// 2. Q, K, V projections
	mlx_array q = api->array_new(), k = api->array_new(), v = api->array_new();
	if (evr_q2_qlinear_forward(m, h, &l->q_proj, &q) != 0 ||
		evr_q2_qlinear_forward(m, h, &l->k_proj, &k) != 0 ||
		evr_q2_qlinear_forward(m, h, &l->v_proj, &v) != 0) {
		api->array_free(null_arr); api->array_free(h);
		api->array_free(q); api->array_free(k); api->array_free(v);
		return -1;
	}
	api->array_free(h);

	// 3. Reshape & transpose to [1, heads, L, head_dim]
	int q_rshape[4] = {1, seq_len, m->num_heads, m->head_dim};
	int kv_rshape[4] = {1, seq_len, m->num_kv_heads, m->head_dim};
	int perm[4] = {0, 2, 1, 3};

	mlx_array qr = api->array_new(), qt = api->array_new();
	mlx_array kr = api->array_new(), kt = api->array_new();
	mlx_array vr = api->array_new(), vt = api->array_new();
	if (api->reshape(&qr, q, q_rshape, 4, m->stream) != 0 ||
		api->transpose_axes(&qt, qr, perm, 4, m->stream) != 0 ||
		api->reshape(&kr, k, kv_rshape, 4, m->stream) != 0 ||
		api->transpose_axes(&kt, kr, perm, 4, m->stream) != 0 ||
		api->reshape(&vr, v, kv_rshape, 4, m->stream) != 0 ||
		api->transpose_axes(&vt, vr, perm, 4, m->stream) != 0) {
		api->array_free(null_arr);
		api->array_free(q); api->array_free(k); api->array_free(v);
		api->array_free(qr); api->array_free(qt);
		api->array_free(kr); api->array_free(kt);
		api->array_free(vr); api->array_free(vt);
		return -1;
	}
	api->array_free(q); api->array_free(k); api->array_free(v);
	api->array_free(qr); api->array_free(kr); api->array_free(vr);

	// 4. RoPE (non-traditional, base=1e6, scale=1.0, offset)
	mlx_optional_float base = {m->rope_theta, true};
	mlx_array q_rope = api->array_new(), k_rope = api->array_new();
	if (api->fast_rope(&q_rope, qt, m->head_dim, false, base, 1.0f, offset, null_arr, m->stream) != 0 ||
		api->fast_rope(&k_rope, kt, m->head_dim, false, base, 1.0f, offset, null_arr, m->stream) != 0) {
		api->array_free(null_arr);
		api->array_free(qt); api->array_free(kt); api->array_free(vt);
		api->array_free(q_rope); api->array_free(k_rope);
		return -1;
	}
	api->array_free(qt); api->array_free(kt);

	// 5. KV-cache update [1, 4, capacity, 128] BF16 + active slice [0 : offset+seq_len]
	mlx_array k_active = api->array_new(), v_active = api->array_new();
	if (kv != NULL) {
		int start[4] = {0, 0, offset, 0};
		int stop[4] = {1, m->num_kv_heads, offset + seq_len, m->head_dim};
		int strides[4] = {1, 1, 1, 1};
		mlx_array new_k = api->array_new(), new_v = api->array_new();
		if (api->slice_update(&new_k, kv->k[layer_idx], k_rope, start, 4, stop, 4, strides, 4, m->stream) != 0 ||
			api->slice_update(&new_v, kv->v[layer_idx], vt, start, 4, stop, 4, strides, 4, m->stream) != 0) {
			api->array_free(null_arr);
			api->array_free(q_rope); api->array_free(k_rope); api->array_free(vt);
			api->array_free(new_k); api->array_free(new_v);
			api->array_free(k_active); api->array_free(v_active);
			return -1;
		}
		api->array_free(kv->k[layer_idx]);
		api->array_free(kv->v[layer_idx]);
		kv->k[layer_idx] = new_k;
		kv->v[layer_idx] = new_v;

		int s_start[4] = {0, 0, 0, 0};
		int s_stop[4] = {1, m->num_kv_heads, offset + seq_len, m->head_dim};
		if (api->slice(&k_active, kv->k[layer_idx], s_start, 4, s_stop, 4, strides, 4, m->stream) != 0 ||
			api->slice(&v_active, kv->v[layer_idx], s_start, 4, s_stop, 4, strides, 4, m->stream) != 0) {
			api->array_free(null_arr);
			api->array_free(q_rope); api->array_free(k_rope); api->array_free(vt);
			api->array_free(k_active); api->array_free(v_active);
			return -1;
		}
		api->array_free(k_rope);
		api->array_free(vt);
	} else {
		k_active = k_rope;
		v_active = vt;
	}

	// 6. Scaled Dot-Product Attention (GQA 28 Q-heads / 4 KV-heads)
	float attn_scale = 1.0f / sqrtf((float)m->head_dim);
	const char * mask_mode = (seq_len > 1) ? "causal" : "";
	mlx_array attn = api->array_new();
	if (api->fast_sdpa(&attn, q_rope, k_active, v_active, attn_scale, -1, mask_mode, null_arr, null_arr, false, m->stream) != 0) {
		api->array_free(null_arr);
		api->array_free(q_rope); api->array_free(k_active); api->array_free(v_active);
		api->array_free(attn);
		return -1;
	}
	api->array_free(q_rope); api->array_free(k_active); api->array_free(v_active);

	// 7. Transpose back [1, L, 28, 128] -> reshape [1, L, 3584] -> o_proj -> residual
	mlx_array attn_t = api->array_new(), attn_flat = api->array_new(), o = api->array_new(), h_mid = api->array_new();
	int flat_shape[3] = {1, seq_len, m->hidden_size};
	if (api->transpose_axes(&attn_t, attn, perm, 4, m->stream) != 0 ||
		api->reshape(&attn_flat, attn_t, flat_shape, 3, m->stream) != 0 ||
		evr_q2_qlinear_forward(m, attn_flat, &l->o_proj, &o) != 0 ||
		api->add(&h_mid, x, o, m->stream) != 0) {
		api->array_free(null_arr);
		api->array_free(attn); api->array_free(attn_t); api->array_free(attn_flat);
		api->array_free(o); api->array_free(h_mid);
		return -1;
	}
	api->array_free(attn); api->array_free(attn_t); api->array_free(attn_flat); api->array_free(o);

	// 8. Post-attention RMSNorm + SwiGLU MLP + residual
	mlx_array m_in = api->array_new();
	mlx_array gate = api->array_new(), up = api->array_new();
	mlx_array sig = api->array_new(), silu = api->array_new(), swiglu = api->array_new();
	mlx_array mlp_out = api->array_new(), h_out = api->array_new();
	if (api->fast_rms_norm(&m_in, h_mid, l->post_attention_layernorm, m->rms_norm_eps, m->stream) != 0 ||
		evr_q2_qlinear_forward(m, m_in, &l->gate_proj, &gate) != 0 ||
		evr_q2_qlinear_forward(m, m_in, &l->up_proj, &up) != 0 ||
		api->sigmoid(&sig, gate, m->stream) != 0 ||
		api->multiply(&silu, gate, sig, m->stream) != 0 ||
		api->multiply(&swiglu, silu, up, m->stream) != 0 ||
		evr_q2_qlinear_forward(m, swiglu, &l->down_proj, &mlp_out) != 0 ||
		api->add(&h_out, h_mid, mlp_out, m->stream) != 0) {
		api->array_free(null_arr);
		api->array_free(h_mid); api->array_free(m_in);
		api->array_free(gate); api->array_free(up);
		api->array_free(sig); api->array_free(silu); api->array_free(swiglu);
		api->array_free(mlp_out); api->array_free(h_out);
		return -1;
	}
	api->array_free(null_arr);
	api->array_free(h_mid); api->array_free(m_in);
	api->array_free(gate); api->array_free(up);
	api->array_free(sig); api->array_free(silu); api->array_free(swiglu);
	api->array_free(mlp_out);

	*out = h_out;
	return 0;
}

// Extracts the last token slice [0:1, seq_len-1:seq_len, 0:dim] as float32 into dst_buf.
static int evr_q2_extract_last_f32(
	evr_q2_model * m,
	const mlx_array tensor3d,
	int seq_len,
	int dim,
	float * dst_buf
) {
	evr_q2_api * api = &m->api;
	int start[3] = {0, seq_len - 1, 0};
	int stop[3] = {1, seq_len, dim};
	int strides[3] = {1, 1, 1};
	mlx_array sl = api->array_new(), f32 = api->array_new();
	if (api->slice(&sl, tensor3d, start, 3, stop, 3, strides, 3, m->stream) != 0 ||
		api->astype(&f32, sl, MLX_FLOAT32, m->stream) != 0 ||
		api->array_eval(f32) != 0) {
		api->array_free(sl);
		api->array_free(f32);
		return -1;
	}
	const float * ptr = api->array_data_float32(f32);
	if (!ptr) {
		api->array_free(sl);
		api->array_free(f32);
		return -1;
	}
	memcpy(dst_buf, ptr, (size_t)dim * sizeof(float));
	api->array_free(sl);
	api->array_free(f32);
	return 0;
}

static int evr_q2_run_embedding(
	evr_q2_model * m,
	const int32_t * token_ids,
	int seq_len,
	float * out_last_emb,
	char * err_buf,
	size_t err_len
) {
	evr_q2_api * api = &m->api;
	evr_q2_err_ctx err_ctx;
	memset(&err_ctx, 0, sizeof(err_ctx));
	evr_q2_err_ctx * prev_tls = g_evr_q2_tls_err;
	g_evr_q2_tls_err = &err_ctx;
	api->set_error_handler(evr_q2_error_callback, &err_ctx, NULL);

	mlx_array emb = api->array_new();
	int rc = evr_q2_embed(m, token_ids, seq_len, &emb);
	if (rc == 0 && !err_ctx.has_error) {
		rc = evr_q2_extract_last_f32(m, emb, seq_len, m->hidden_size, out_last_emb);
	}
	api->array_free(emb);

	api->set_error_handler(NULL, NULL, NULL);
	g_evr_q2_tls_err = prev_tls;
	if (rc != 0 || err_ctx.has_error) {
		snprintf(err_buf, err_len, "embedding forward failed: %s", err_ctx.has_error ? err_ctx.msg : "op error");
		return -1;
	}
	return 0;
}

static void evr_q2_ensure_thread_stream(evr_q2_model * m) {
	evr_q2_api * api = &m->api;
	if (m->stream.ctx) {
		api->stream_free(m->stream);
		m->stream.ctx = NULL;
	}
	if (m->using_gpu) {
		mlx_device gpu_dev = api->device_new_type(MLX_GPU, 0);
		api->set_default_device(gpu_dev);
		api->device_free(gpu_dev);
		m->stream = api->default_gpu_stream_new();
	} else {
		mlx_device cpu_dev = api->device_new_type(MLX_CPU, 0);
		api->set_default_device(cpu_dev);
		api->device_free(cpu_dev);
		m->stream = api->default_cpu_stream_new();
	}
}

static int evr_q2_run_one_layer(
	evr_q2_model * m,
	const int32_t * token_ids,
	int seq_len,
	int layer_idx,
	evr_q2_kv_cache * kv,
	int offset,
	float * out_last_hidden,
	char * err_buf,
	size_t err_len
) {
	evr_q2_api * api = &m->api;
	evr_q2_err_ctx err_ctx;
	memset(&err_ctx, 0, sizeof(err_ctx));
	evr_q2_err_ctx * prev_tls = g_evr_q2_tls_err;
	g_evr_q2_tls_err = &err_ctx;
	api->set_error_handler(evr_q2_error_callback, &err_ctx, NULL);
	evr_q2_ensure_thread_stream(m);

	mlx_array emb = api->array_new();
	mlx_array h1 = api->array_new();
	int rc = evr_q2_embed(m, token_ids, seq_len, &emb);
	if (rc == 0 && !err_ctx.has_error) {
		rc = evr_q2_layer_forward(m, layer_idx, emb, seq_len, kv, offset, &h1);
	}
	if (rc == 0 && !err_ctx.has_error) {
		rc = evr_q2_extract_last_f32(m, h1, seq_len, m->hidden_size, out_last_hidden);
	}
	api->array_free(emb);
	api->array_free(h1);

	api->set_error_handler(NULL, NULL, NULL);
	g_evr_q2_tls_err = prev_tls;
	if (rc != 0 || err_ctx.has_error) {
		snprintf(err_buf, err_len, "layer %d forward failed: %s", layer_idx, err_ctx.has_error ? err_ctx.msg : "op error");
		return -1;
	}
	return 0;
}

static int evr_q2_run_full(
	evr_q2_model * m,
	const int32_t * token_ids,
	int seq_len,
	evr_q2_kv_cache * kv,
	int offset,
	float * out_emb,         // optional (NULL to skip)
	float * out_layer0,      // optional (NULL to skip)
	float * out_final_h,     // optional (NULL to skip)
	float * out_logits,      // required [vocab_size]
	char * err_buf,
	size_t err_len
) {
	evr_q2_api * api = &m->api;
	evr_q2_err_ctx err_ctx;
	memset(&err_ctx, 0, sizeof(err_ctx));
	evr_q2_err_ctx * prev_tls = g_evr_q2_tls_err;
	g_evr_q2_tls_err = &err_ctx;
	api->set_error_handler(evr_q2_error_callback, &err_ctx, NULL);
	evr_q2_ensure_thread_stream(m);

	mlx_array h = api->array_new();
	int rc = evr_q2_embed(m, token_ids, seq_len, &h);
	if (rc == 0 && !err_ctx.has_error && out_emb != NULL) {
		rc = evr_q2_extract_last_f32(m, h, seq_len, m->hidden_size, out_emb);
	}

	for (int i = 0; rc == 0 && !err_ctx.has_error && i < m->num_layers; i++) {
		mlx_array next_h = api->array_new();
		rc = evr_q2_layer_forward(m, i, h, seq_len, kv, offset, &next_h);
		api->array_free(h);
		h = next_h;
		if (rc == 0 && !err_ctx.has_error && i == 0 && out_layer0 != NULL) {
			rc = evr_q2_extract_last_f32(m, h, seq_len, m->hidden_size, out_layer0);
		}
	}

	mlx_array normed = api->array_new();
	if (rc == 0 && !err_ctx.has_error) {
		rc = api->fast_rms_norm(&normed, h, m->norm_weight, m->rms_norm_eps, m->stream);
	}
	api->array_free(h);

	if (rc == 0 && !err_ctx.has_error && out_final_h != NULL) {
		rc = evr_q2_extract_last_f32(m, normed, seq_len, m->hidden_size, out_final_h);
	}

	// Slice last token [0:1, seq_len-1:seq_len, 0:hidden] before lm_head to save compute.
	mlx_array last_h = api->array_new();
	mlx_array logits = api->array_new();
	if (rc == 0 && !err_ctx.has_error) {
		int start[3] = {0, seq_len - 1, 0};
		int stop[3] = {1, seq_len, m->hidden_size};
		int strides[3] = {1, 1, 1};
		if (api->slice(&last_h, normed, start, 3, stop, 3, strides, 3, m->stream) != 0 ||
			evr_q2_qlinear_forward(m, last_h, &m->lm_head, &logits) != 0) {
			rc = -1;
		}
	}
	api->array_free(normed);
	api->array_free(last_h);

	if (rc == 0 && !err_ctx.has_error) {
		rc = evr_q2_extract_last_f32(m, logits, 1, m->vocab_size, out_logits);
	}
	api->array_free(logits);

	if (rc == 0 && !err_ctx.has_error && kv != NULL) {
		kv->length = offset + seq_len;
	}

	api->set_error_handler(NULL, NULL, NULL);
	g_evr_q2_tls_err = prev_tls;
	if (rc != 0 || err_ctx.has_error) {
		snprintf(err_buf, err_len, "full forward failed: %s", err_ctx.has_error ? err_ctx.msg : "op error");
		return -1;
	}
	return 0;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"unsafe"
)

// Qwen2MLXModel holds a loaded native mlx-c Qwen2ForCausalLM model.
type Qwen2MLXModel struct {
	mu         sync.Mutex
	cModel     *C.evr_q2_model
	Manifest   *Qwen2SafetensorsManifest
	DeviceUsed string
}

// Qwen2KVCache holds pre-allocated [1, 4, capacity, 128] BF16 K/V tensors for all 28 layers.
type Qwen2KVCache struct {
	model    *Qwen2MLXModel
	cKV      *C.evr_q2_kv_cache
	Capacity int
}

// LoadQwen2MLXModel validates the 735-tensor allowlist and model/tokenizer hash
// pairing, then loads all 735 tensors into native mlx-c arrays.
func LoadQwen2MLXModel(modelDir string, expectedTokenizerHash string, deviceMode Qwen2DeviceMode) (*Qwen2MLXModel, error) {
	manifest, err := ValidateQwen2Safetensors(modelDir, expectedTokenizerHash)
	if err != nil {
		return nil, fmt.Errorf("validate Qwen2 safetensors: %w", err)
	}

	libPath := strings.TrimSpace(os.Getenv("EVR_MLXC_LIB_PATH"))
	if libPath == "" {
		libPath = defaultMLXCPath
	}

	cLib := C.CString(libPath)
	defer C.free(unsafe.Pointer(cLib))
	cWeights := C.CString(manifest.WeightsPath)
	defer C.free(unsafe.Pointer(cWeights))

	cfg := manifest.Config
	q := cfg.EffectiveQuant()
	var errBuf [256]C.char

	cModel := C.evr_q2_model_load(
		cLib,
		cWeights,
		C.int(deviceMode),
		C.int(cfg.NumHiddenLayers),
		C.int(cfg.HiddenSize),
		C.int(cfg.NumAttentionHeads),
		C.int(cfg.NumKeyValueHeads),
		C.int(cfg.HeadDim()),
		C.int(cfg.VocabSize),
		C.int(q.Bits),
		C.int(q.GroupSize),
		C.float(cfg.RMSNormEps),
		C.float(cfg.RopeTheta),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if cModel == nil {
		return nil, fmt.Errorf("load mlx-c Qwen2 model: %s", C.GoString(&errBuf[0]))
	}

	dev := "cpu"
	if bool(cModel.using_gpu) {
		dev = "gpu"
	}
	return &Qwen2MLXModel{
		cModel:     cModel,
		Manifest:   manifest,
		DeviceUsed: dev,
	}, nil
}

// Close releases all native mlx-c weight arrays, stream, and cache.
func (m *Qwen2MLXModel) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cModel != nil {
		C.evr_q2_model_free(m.cModel)
		m.cModel = nil
	}
	return nil
}

// NewKVCache allocates [1, 4, capacity, 128] BF16 K and V buffers across all 28 layers.
func (m *Qwen2MLXModel) NewKVCache(capacity int) (*Qwen2KVCache, error) {
	if m == nil || m.cModel == nil {
		return nil, errors.New("Qwen2MLXModel is closed")
	}
	if capacity <= 0 {
		return nil, fmt.Errorf("invalid KV-cache capacity %d", capacity)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	var errBuf [256]C.char
	cKV := C.evr_q2_kv_new(m.cModel, C.int(capacity), &errBuf[0], C.size_t(len(errBuf)))
	if cKV == nil {
		return nil, fmt.Errorf("allocate KV cache: %s", C.GoString(&errBuf[0]))
	}
	return &Qwen2KVCache{
		model:    m,
		cKV:      cKV,
		Capacity: capacity,
	}, nil
}

// Len returns the number of cached sequence positions.
func (c *Qwen2KVCache) Len() int {
	if c == nil || c.cKV == nil {
		return 0
	}
	return int(c.cKV.length)
}

// Reset zeroes the logical sequence length without reallocating buffers.
func (c *Qwen2KVCache) Reset() error {
	if c == nil || c.cKV == nil {
		return errors.New("KV cache is closed")
	}
	c.cKV.length = 0
	return nil
}

// Close frees all native KV-cache arrays.
func (c *Qwen2KVCache) Close() error {
	if c == nil || c.cKV == nil {
		return nil
	}
	if c.model != nil {
		c.model.mu.Lock()
		defer c.model.mu.Unlock()
		C.evr_q2_kv_free(c.model.cModel, c.cKV)
	}
	c.cKV = nil
	return nil
}

// ForwardEmbedding computes the quantized embedding lookup for tokenIDs and
// returns the last token's hidden vector [hidden_size] in float32.
func (m *Qwen2MLXModel) ForwardEmbedding(tokenIDs []int) ([]float32, error) {
	if m == nil || m.cModel == nil {
		return nil, errors.New("Qwen2MLXModel is closed")
	}
	if len(tokenIDs) == 0 {
		return nil, errors.New("empty tokenIDs")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	cTokens := make([]C.int32_t, len(tokenIDs))
	for i, id := range tokenIDs {
		cTokens[i] = C.int32_t(id)
	}
	out := make([]float32, m.Manifest.Config.HiddenSize)
	var errBuf [256]C.char
	rc := C.evr_q2_run_embedding(
		m.cModel,
		&cTokens[0],
		C.int(len(cTokens)),
		(*C.float)(unsafe.Pointer(&out[0])),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	return out, nil
}

// ForwardOneLayer runs quantized embedding + a single transformer layer and
// returns the last token's hidden vector [hidden_size] in float32.
func (m *Qwen2MLXModel) ForwardOneLayer(tokenIDs []int, layerIdx int, kv *Qwen2KVCache, offset int) ([]float32, error) {
	if m == nil || m.cModel == nil {
		return nil, errors.New("Qwen2MLXModel is closed")
	}
	if len(tokenIDs) == 0 {
		return nil, errors.New("empty tokenIDs")
	}
	if layerIdx < 0 || layerIdx >= m.Manifest.Config.NumHiddenLayers {
		return nil, fmt.Errorf("layer index %d out of range [0,%d)", layerIdx, m.Manifest.Config.NumHiddenLayers)
	}
	if kv != nil && offset+len(tokenIDs) > kv.Capacity {
		return nil, fmt.Errorf("sequence end %d exceeds KV-cache capacity %d", offset+len(tokenIDs), kv.Capacity)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	cTokens := make([]C.int32_t, len(tokenIDs))
	for i, id := range tokenIDs {
		cTokens[i] = C.int32_t(id)
	}
	var cKV *C.evr_q2_kv_cache
	if kv != nil {
		cKV = kv.cKV
	}
	out := make([]float32, m.Manifest.Config.HiddenSize)
	var errBuf [256]C.char
	rc := C.evr_q2_run_one_layer(
		m.cModel,
		&cTokens[0],
		C.int(len(cTokens)),
		C.int(layerIdx),
		cKV,
		C.int(offset),
		(*C.float)(unsafe.Pointer(&out[0])),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	return out, nil
}

// ForwardFull runs the full 28-layer Qwen2ForCausalLM forward pass (embedding ->
// 28 transformer layers with KV-cache -> final RMSNorm -> lm_head) and returns
// logits, argmax next-token ID, top-5 tokens, and optional intermediate vectors.
func (m *Qwen2MLXModel) ForwardFull(tokenIDs []int, kv *Qwen2KVCache, offset int, captureIntermediates bool) (*Qwen2ForwardTrace, error) {
	if m == nil || m.cModel == nil {
		return nil, errors.New("Qwen2MLXModel is closed")
	}
	if len(tokenIDs) == 0 {
		return nil, errors.New("empty tokenIDs")
	}
	if kv != nil && offset+len(tokenIDs) > kv.Capacity {
		return nil, fmt.Errorf("sequence end %d exceeds KV-cache capacity %d", offset+len(tokenIDs), kv.Capacity)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	cTokens := make([]C.int32_t, len(tokenIDs))
	for i, id := range tokenIDs {
		cTokens[i] = C.int32_t(id)
	}
	var cKV *C.evr_q2_kv_cache
	if kv != nil {
		cKV = kv.cKV
	}

	h := m.Manifest.Config.HiddenSize
	v := m.Manifest.Config.VocabSize

	var embOut, l0Out, finalOut []float32
	var pEmb, pL0, pFinal *C.float
	if captureIntermediates {
		embOut = make([]float32, h)
		l0Out = make([]float32, h)
		finalOut = make([]float32, h)
		pEmb = (*C.float)(unsafe.Pointer(&embOut[0]))
		pL0 = (*C.float)(unsafe.Pointer(&l0Out[0]))
		pFinal = (*C.float)(unsafe.Pointer(&finalOut[0]))
	}
	logits := make([]float32, v)
	var errBuf [256]C.char
	rc := C.evr_q2_run_full(
		m.cModel,
		&cTokens[0],
		C.int(len(cTokens)),
		cKV,
		C.int(offset),
		pEmb,
		pL0,
		pFinal,
		(*C.float)(unsafe.Pointer(&logits[0])),
		&errBuf[0],
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}

	type tokScore struct {
		id  int
		val float32
	}
	top := make([]tokScore, 0, 6)
	bestID := 0
	bestVal := logits[0]
	for id, val := range logits {
		if val > bestVal {
			bestVal = val
			bestID = id
		}
		if len(top) < 5 || val > top[len(top)-1].val {
			top = append(top, tokScore{id: id, val: val})
			sort.Slice(top, func(i, j int) bool { return top[i].val > top[j].val })
			if len(top) > 5 {
				top = top[:5]
			}
		}
	}
	topIDs := make([]int, len(top))
	topVals := make([]float32, len(top))
	for i, ts := range top {
		topIDs[i] = ts.id
		topVals[i] = ts.val
	}

	kvLen := 0
	if kv != nil {
		kvLen = kv.Len()
	}
	tokCopy := append([]int(nil), tokenIDs...)
	return &Qwen2ForwardTrace{
		TokenIDs:             tokCopy,
		Offset:               offset,
		DeviceUsed:           m.DeviceUsed,
		KVCacheLen:           kvLen,
		EmbeddingLastToken:   embOut,
		Layer0LastToken:      l0Out,
		FinalHiddenLastToken: finalOut,
		LogitsLastToken:      logits,
		NextTokenID:          bestID,
		Top5TokenIDs:         topIDs,
		Top5Logits:           topVals,
	}, nil
}
