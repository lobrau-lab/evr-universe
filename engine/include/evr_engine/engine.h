#ifndef EVR_ENGINE_H
#define EVR_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EVR_ENGINE_VERSION "0.1.0"
#define EVR_ECS_MAX_ENTITIES 1024u

/* ---- 1. Memory: Deterministic Linear Arena Allocator ---- */
typedef struct {
    uint8_t *base;
    size_t capacity;
    size_t offset;
} evr_arena_t;

void evr_arena_init(evr_arena_t *arena, void *backing_mem, size_t capacity);
void *evr_arena_alloc(evr_arena_t *arena, size_t size, size_t align);
void evr_arena_reset(evr_arena_t *arena);
size_t evr_arena_used(const evr_arena_t *arena);

/* ---- 2. Math: Portable C17 Vec3 & AABB ---- */
typedef struct {
    double x;
    double y;
    double z;
} evr_vec3_t;

typedef struct {
    evr_vec3_t min;
    evr_vec3_t max;
} evr_aabb_t;

evr_vec3_t evr_vec3_add(evr_vec3_t a, evr_vec3_t b);
evr_vec3_t evr_vec3_scale(evr_vec3_t v, double s);
bool evr_aabb_intersects(evr_aabb_t a, evr_aabb_t b);

/* ---- 3. Deterministic Seeded RNG (SplitMix64) ---- */
typedef struct {
    uint64_t state;
} evr_rng_t;

void evr_rng_init(evr_rng_t *rng, uint64_t seed);
uint64_t evr_rng_next_u64(evr_rng_t *rng);

/* ---- 4. Sparse-Set Deterministic ECS & Simulation Runtime ---- */
typedef struct {
    uint32_t id;
    bool active;
    evr_vec3_t pos;
    evr_vec3_t vel;
    evr_vec3_t half_extents;
    char tag[32];
} evr_entity_t;

typedef struct {
    uint64_t seed;
    uint64_t tick;
    double fixed_dt_sec;
    evr_rng_t rng;
    uint32_t next_id;
    uint32_t count;
    uint32_t collision_count;
    evr_entity_t entities[EVR_ECS_MAX_ENTITIES];
} evr_sim_world_t;

void evr_sim_init(evr_sim_world_t *world, uint64_t seed, double fixed_dt_sec);
uint32_t evr_sim_spawn(evr_sim_world_t *world, uint32_t explicit_id, evr_vec3_t pos, evr_vec3_t vel, evr_vec3_t half_extents, const char *tag);
bool evr_sim_despawn(evr_sim_world_t *world, uint32_t id);
evr_entity_t *evr_sim_find(evr_sim_world_t *world, uint32_t id);

/* Deterministic fixed-step physics integration + pairwise AABB collision count. */
void evr_sim_step(evr_sim_world_t *world);

/* ---- 5. Canonical Cross-Language Replay Hash (evr_sim_trace/v1) ---- */
int64_t evr_quantize_micro(double v);
uint64_t evr_sim_state_hash(const evr_sim_world_t *world);

/* ---- 6. Telemetry JSON Emitter (missing metrics emitted as JSON null) ---- */
/* Pass step_us < 0.0 or mem_bytes < 0 to emit null (never fabricated zero). */
int evr_trace_emit_json(
    const evr_sim_world_t *world,
    double step_us,
    int64_t mem_bytes,
    char *out_buf,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* EVR_ENGINE_H */
