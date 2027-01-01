#include "evr_engine/engine.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void test_arena_allocator(void) {
    uint8_t buf[256];
    evr_arena_t arena;
    evr_arena_init(&arena, buf, sizeof(buf));
    void *p1 = evr_arena_alloc(&arena, 32, 16);
    void *p2 = evr_arena_alloc(&arena, 64, 16);
    assert(p1 != NULL && p2 != NULL);
    assert(evr_arena_used(&arena) >= 96);
    assert(evr_arena_alloc(&arena, 512, 8) == NULL); /* Bounded OOM returns NULL */
    evr_arena_reset(&arena);
    assert(evr_arena_used(&arena) == 0);
}

static void test_canonical_hash_order_independence_and_replay(void) {
    evr_sim_world_t w1, w2;
    evr_sim_init(&w1, 42, 1.0 / 60.0);
    evr_sim_init(&w2, 42, 1.0 / 60.0);

    /* Spawn same entities in opposite order -> hash MUST be bit-for-bit identical */
    evr_sim_spawn(&w1, 1, (evr_vec3_t){1.5, 2.25, 0.0}, (evr_vec3_t){0.5, -0.25, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "agent");
    evr_sim_spawn(&w1, 2, (evr_vec3_t){-3.0, 4.0, 1.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "target");

    evr_sim_spawn(&w2, 2, (evr_vec3_t){-3.0, 4.0, 1.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "target");
    evr_sim_spawn(&w2, 1, (evr_vec3_t){1.5, 2.25, 0.0}, (evr_vec3_t){0.5, -0.25, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "agent");

    w1.tick = 10;
    w2.tick = 10;
    uint64_t h1 = evr_sim_state_hash(&w1);
    uint64_t h2 = evr_sim_state_hash(&w2);
    assert(h1 == h2);
    printf("CANONICAL_HASH_SEED42_TICK10=%016llx\n", (unsigned long long)h1);

    /* Nullable telemetry check */
    char json[512];
    int n = evr_trace_emit_json(&w1, -1.0, -1, json, sizeof(json));
    assert(n > 0);
    assert(strstr(json, "\"step_us\":null") != NULL);
    assert(strstr(json, "\"memory_used_bytes\":null") != NULL);
}

static void test_fixed_step_collision_and_benchmark(void) {
    evr_sim_world_t w;
    evr_sim_init(&w, 1337, 1.0 / 60.0);
    evr_sim_spawn(&w, 1, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){6.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "a");
    evr_sim_spawn(&w, 2, (evr_vec3_t){2.0, 0.0, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "b");

    bool hit = false;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < 10000; i++) {
        evr_sim_step(&w);
        if (w.collision_count > 0) hit = true;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
    assert(hit);
    assert(w.tick == 10000);
    printf("BENCH_10000_TICKS_US=%.2f (%.3f us/tick) FINAL_HASH=%016llx\n",
           elapsed_us, elapsed_us / 10000.0, (unsigned long long)evr_sim_state_hash(&w));
}

int main(void) {
    test_arena_allocator();
    test_canonical_hash_order_independence_and_replay();
    test_fixed_step_collision_and_benchmark();
    printf("EVR_ENGINE_C17_TESTS: ALL PASSED\n");
    return 0;
}
