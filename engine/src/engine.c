#include "evr_engine/engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- 1. Memory: Deterministic Linear Arena Allocator ---- */

void evr_arena_init(evr_arena_t *arena, void *backing_mem, size_t capacity) {
    arena->base = (uint8_t *)backing_mem;
    arena->capacity = capacity;
    arena->offset = 0;
}

void *evr_arena_alloc(evr_arena_t *arena, size_t size, size_t align) {
    if (!arena || !arena->base || size == 0) return NULL;
    if (align == 0) align = 8;
    size_t rem = arena->offset % align;
    size_t aligned = rem == 0 ? arena->offset : arena->offset + (align - rem);
    if (aligned + size > arena->capacity) return NULL;
    void *ptr = arena->base + aligned;
    arena->offset = aligned + size;
    return ptr;
}

void evr_arena_reset(evr_arena_t *arena) {
    if (arena) arena->offset = 0;
}

size_t evr_arena_used(const evr_arena_t *arena) {
    return arena ? arena->offset : 0;
}

/* ---- 2. Math: Portable C17 Vec3 & AABB ---- */

evr_vec3_t evr_vec3_add(evr_vec3_t a, evr_vec3_t b) {
    evr_vec3_t out = {a.x + b.x, a.y + b.y, a.z + b.z};
    return out;
}

evr_vec3_t evr_vec3_scale(evr_vec3_t v, double s) {
    evr_vec3_t out = {v.x * s, v.y * s, v.z * s};
    return out;
}

bool evr_aabb_intersects(evr_aabb_t a, evr_aabb_t b) {
    return a.min.x <= b.max.x && a.max.x >= b.min.x &&
           a.min.y <= b.max.y && a.max.y >= b.min.y &&
           a.min.z <= b.max.z && a.max.z >= b.min.z;
}

/* ---- 3. SplitMix64 Deterministic RNG ---- */

void evr_rng_init(evr_rng_t *rng, uint64_t seed) {
    rng->state = seed == 0 ? UINT64_C(0x9E3779B97F4A7C15) : seed;
}

uint64_t evr_rng_next_u64(evr_rng_t *rng) {
    rng->state += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = rng->state;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/* ---- 4. Deterministic ECS & Fixed-Step Simulation ---- */

void evr_sim_init(evr_sim_world_t *world, uint64_t seed, double fixed_dt_sec) {
    memset(world, 0, sizeof(*world));
    world->seed = seed;
    world->tick = 0;
    world->fixed_dt_sec = fixed_dt_sec > 0.0 ? fixed_dt_sec : (1.0 / 60.0);
    world->next_id = 1;
    evr_rng_init(&world->rng, seed);
}

uint32_t evr_sim_spawn(
    evr_sim_world_t *world,
    uint32_t explicit_id,
    evr_vec3_t pos,
    evr_vec3_t vel,
    evr_vec3_t half_extents,
    const char *tag
) {
    if (!world || world->count >= EVR_ECS_MAX_ENTITIES) return 0;
    uint32_t id = explicit_id != 0 ? explicit_id : world->next_id++;
    if (id >= world->next_id) world->next_id = id + 1;

    /* SHORTCUT: Fixed-capacity dense array (1024 entities); upgrade to paged sparse-set for >10k entities. */
    evr_entity_t *e = &world->entities[world->count++];
    memset(e, 0, sizeof(*e));
    e->id = id;
    e->active = true;
    e->pos = pos;
    e->vel = vel;
    e->half_extents = half_extents;
    if (tag) {
        snprintf(e->tag, sizeof(e->tag), "%s", tag);
    }
    return id;
}

bool evr_sim_despawn(evr_sim_world_t *world, uint32_t id) {
    if (!world) return false;
    for (uint32_t i = 0; i < world->count; i++) {
        if (world->entities[i].active && world->entities[i].id == id) {
            world->entities[i] = world->entities[world->count - 1];
            world->count--;
            return true;
        }
    }
    return false;
}

evr_entity_t *evr_sim_find(evr_sim_world_t *world, uint32_t id) {
    if (!world) return NULL;
    for (uint32_t i = 0; i < world->count; i++) {
        if (world->entities[i].active && world->entities[i].id == id) {
            return &world->entities[i];
        }
    }
    return NULL;
}

static evr_aabb_t entity_aabb(const evr_entity_t *e) {
    evr_aabb_t box = {
        {e->pos.x - e->half_extents.x, e->pos.y - e->half_extents.y, e->pos.z - e->half_extents.z},
        {e->pos.x + e->half_extents.x, e->pos.y + e->half_extents.y, e->pos.z + e->half_extents.z}
    };
    return box;
}

void evr_sim_step(evr_sim_world_t *world) {
    if (!world) return;
    const double dt = world->fixed_dt_sec;
    for (uint32_t i = 0; i < world->count; i++) {
        evr_entity_t *e = &world->entities[i];
        if (!e->active) continue;
        e->pos = evr_vec3_add(e->pos, evr_vec3_scale(e->vel, dt));
    }

    uint32_t collisions = 0;
    for (uint32_t i = 0; i < world->count; i++) {
        if (!world->entities[i].active) continue;
        evr_aabb_t a = entity_aabb(&world->entities[i]);
        for (uint32_t j = i + 1; j < world->count; j++) {
            if (!world->entities[j].active) continue;
            if (evr_aabb_intersects(a, entity_aabb(&world->entities[j]))) {
                collisions++;
            }
        }
    }
    world->collision_count = collisions;
    world->tick++;
}

/* ---- 5. Canonical Cross-Language Replay Hash (FNV-1a-64, Fixed-Point Micro-Units) ---- */

int64_t evr_quantize_micro(double v) {
    if (!isfinite(v)) return 0;
    long long rounded = llround(v * 1000000.0);
    return rounded == 0 ? 0 : (int64_t)rounded;
}

static void fnv_mix_le(uint64_t *h, uint64_t val, int bytes) {
    const uint64_t prime = UINT64_C(0x00000100000001b3);
    for (int i = 0; i < bytes; i++) {
        uint64_t b = (val >> (i * 8)) & 0xffu;
        *h ^= b;
        *h *= prime;
    }
}

static int cmp_entity_ptr_by_id(const void *a, const void *b) {
    const evr_entity_t *ea = *(const evr_entity_t *const *)a;
    const evr_entity_t *eb = *(const evr_entity_t *const *)b;
    if (ea->id < eb->id) return -1;
    if (ea->id > eb->id) return 1;
    return 0;
}

uint64_t evr_sim_state_hash(const evr_sim_world_t *world) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    if (!world) return h;

    const evr_entity_t *sorted[EVR_ECS_MAX_ENTITIES];
    uint32_t active_n = 0;
    for (uint32_t i = 0; i < world->count; i++) {
        if (world->entities[i].active) {
            sorted[active_n++] = &world->entities[i];
        }
    }
    qsort(sorted, active_n, sizeof(sorted[0]), cmp_entity_ptr_by_id);

    fnv_mix_le(&h, world->seed, 8);
    fnv_mix_le(&h, world->tick, 8);
    fnv_mix_le(&h, (uint64_t)active_n, 4);

    for (uint32_t i = 0; i < active_n; i++) {
        const evr_entity_t *e = sorted[i];
        fnv_mix_le(&h, (uint64_t)e->id, 4);
        fnv_mix_le(&h, (uint64_t)evr_quantize_micro(e->pos.x), 8);
        fnv_mix_le(&h, (uint64_t)evr_quantize_micro(e->pos.y), 8);
        fnv_mix_le(&h, (uint64_t)evr_quantize_micro(e->pos.z), 8);
        fnv_mix_le(&h, (uint64_t)evr_quantize_micro(e->vel.x), 8);
        fnv_mix_le(&h, (uint64_t)evr_quantize_micro(e->vel.y), 8);
        fnv_mix_le(&h, (uint64_t)evr_quantize_micro(e->vel.z), 8);
    }
    return h;
}

/* ---- 6. Canonical Telemetry JSON Emitter (evr_sim_trace/v1) ---- */

int evr_trace_emit_json(
    const evr_sim_world_t *world,
    double step_us,
    int64_t mem_bytes,
    char *out_buf,
    size_t out_cap
) {
    if (!world || !out_buf || out_cap < 64) return -1;
    uint64_t hash = evr_sim_state_hash(world);

    char step_field[32];
    if (step_us < 0.0 || !isfinite(step_us)) {
        snprintf(step_field, sizeof(step_field), "null");
    } else {
        snprintf(step_field, sizeof(step_field), "%.3f", step_us);
    }

    char mem_field[32];
    if (mem_bytes < 0) {
        snprintf(mem_field, sizeof(mem_field), "null");
    } else {
        snprintf(mem_field, sizeof(mem_field), "%lld", (long long)mem_bytes);
    }

    return snprintf(
        out_buf,
        out_cap,
        "{\"schema_version\":\"evr_sim_trace/v1\",\"seed\":%llu,\"tick\":%llu,\"fixed_dt_sec\":%.6f,"
        "\"entity_count\":%u,\"collisions\":%u,"
        "\"telemetry\":{\"step_us\":%s,\"memory_used_bytes\":%s,\"state_hash\":\"%016llx\"}}",
        (unsigned long long)world->seed,
        (unsigned long long)world->tick,
        world->fixed_dt_sec,
        world->count,
        world->collision_count,
        step_field,
        mem_field,
        (unsigned long long)hash
    );
}
