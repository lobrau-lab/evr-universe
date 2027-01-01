#include "evr_engine/perception.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void test_range_fov_quantization_and_speed_boundaries(void) {
    evr_sim_world_t w;
    evr_sim_init(&w, 123, 1.0 / 60.0);

    /* Observer at origin facing +X */
    evr_sim_spawn(&w, 1, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "observer");
    /* Entity 2: exactly on max_range=5.0, moving at speed 1.0 -> INCLUSIVE pass */
    evr_sim_spawn(&w, 2, (evr_vec3_t){5.0, 0.0, 0.0}, (evr_vec3_t){1.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "edge_ok");
    /* Entity 3: beyond range (5.1, 0) -> excluded */
    evr_sim_spawn(&w, 3, (evr_vec3_t){5.1, 0.0, 0.0}, (evr_vec3_t){2.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "too_far");
    /* Entity 4: behind observer (-2.0, 0) -> excluded by 90-deg FOV */
    evr_sim_spawn(&w, 4, (evr_vec3_t){-2.0, 0.0, 0.0}, (evr_vec3_t){2.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "behind");
    /* Entity 5: inside range & FOV (2.3, 0.4), stationary -> excluded when min_speed=1.0 */
    evr_sim_spawn(&w, 5, (evr_vec3_t){2.3, 0.4, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "still");
    /* Entity 6: inside range & FOV (2.3, 0.4), moving at 1.5 -> included and quantized to 0.5 grid */
    evr_sim_spawn(&w, 6, (evr_vec3_t){2.3, 0.4, 0.0}, (evr_vec3_t){1.5, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "moving");

    uint64_t hash_before = evr_sim_state_hash(&w);

    evr_sensor_profile_t p = evr_sensor_default_profile();
    p.max_range = 5.0;
    p.fov_radians = M_PI * 0.5; /* 90 deg cone around +X */
    p.facing_x = 1.0;
    p.facing_y = 0.0;
    p.min_detectable_speed = 1.0;
    p.spatial_quantization = 0.5;

    evr_observation_t obs;
    assert(evr_perceive_world(&w, 1, &p, &obs));

    /* Read-only invariant: authoritative world hash unchanged */
    assert(evr_sim_state_hash(&w) == hash_before);

    /* Only entities 6 (closer) and 2 (at exact range=5.0) pass */
    assert(obs.total_detected == 2);
    assert(obs.count == 2);
    assert(obs.truncated_count == 0);
    assert(obs.entities[0].id == 6);
    assert(obs.entities[1].id == 2);
    /* Quantization to 0.5: (2.3, 0.4) -> (2.5, 0.5) */
    assert(fabs(obs.entities[0].pos.x - 2.5) < 1e-9);
    assert(fabs(obs.entities[0].pos.y - 0.5) < 1e-9);
}

static void test_deterministic_distance_tiebreak_and_truncation(void) {
    evr_sim_world_t w;
    evr_sim_init(&w, 456, 1.0 / 60.0);
    evr_sim_spawn(&w, 1, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "obs");
    /* Spawn 3 equidistant targets in reverse ID order (30, 10, 20) */
    evr_sim_spawn(&w, 30, (evr_vec3_t){0.0, 3.0, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "t30");
    evr_sim_spawn(&w, 10, (evr_vec3_t){3.0, 0.0, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "t10");
    evr_sim_spawn(&w, 20, (evr_vec3_t){-3.0, 0.0, 0.0}, (evr_vec3_t){0.0, 0.0, 0.0}, (evr_vec3_t){0.5, 0.5, 0.5}, "t20");

    evr_sensor_profile_t p = evr_sensor_default_profile();
    p.max_range = 10.0;
    p.max_observations = 2;

    evr_observation_t obs;
    assert(evr_perceive_world(&w, 1, &p, &obs));
    assert(obs.total_detected == 3);
    assert(obs.count == 2);
    assert(obs.truncated_count == 1);
    /* Must deterministically tie-break by ascending ID: 10 then 20 (30 truncated) */
    assert(obs.entities[0].id == 10);
    assert(obs.entities[1].id == 20);
}

int main(void) {
    test_range_fov_quantization_and_speed_boundaries();
    test_deterministic_distance_tiebreak_and_truncation();
    printf("EVR_PERCEPTION_C17_TESTS: ALL PASSED\n");
    return 0;
}
