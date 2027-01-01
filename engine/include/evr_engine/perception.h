#ifndef EVR_PERCEPTION_H
#define EVR_PERCEPTION_H

#include "evr_engine/engine.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EVR_MAX_OBSERVATIONS 64u

/* Band-limited observer sensor profile.
 *
 * Explicit boundary contract:
 *  - Read-only: perception takes `const evr_sim_world_t *` and NEVER mutates world state.
 *  - Range: INCLUSIVE (`dist <= max_range`).
 *  - FOV: centered on normalized `(facing_x, facing_y)`; if zero vector, falls back to
 *    observer's authoritative 2D velocity direction, or `+X` `(1, 0)` if stationary.
 *    INCLUSIVE cone (`dot(unit_dir, facing) >= cos(fov_radians * 0.5)`). `fov_radians >= 2*pi`
 *    is omnidirectional (360 deg).
 *  - Speed threshold: INCLUSIVE (`|target.vel| >= min_detectable_speed`), strictly from
 *    authoritative world velocity (zero hidden observer state).
 *  - Spatial quantization: if `spatial_quantization > 0.0`, observed `pos` coordinates are
 *    snapped to `llround(coord / q) * q`.
 *  - Truncation: candidates sorted by ascending squared distance, tie-broken by ascending
 *    `entity.id`, then truncated to `min(max_observations, EVR_MAX_OBSERVATIONS)`.
 */
typedef struct {
    double max_range;            /* Must be finite and >= 0.0 */
    double fov_radians;          /* Must be finite and > 0.0; >= 2*pi means 360 deg */
    double facing_x;             /* Explicit 2D heading X (0,0 => fallback to observer vel or +X) */
    double facing_y;             /* Explicit 2D heading Y */
    double spatial_quantization; /* 0.0 = exact; > 0.0 snaps observed pos to grid step */
    double min_detectable_speed; /* Must be finite and >= 0.0; uses authoritative target velocity */
    uint32_t max_observations;   /* 0 or > EVR_MAX_OBSERVATIONS clamped to EVR_MAX_OBSERVATIONS */
    bool include_self;           /* Default false: observer does not observe itself */
} evr_sensor_profile_t;

typedef struct {
    uint32_t id;
    evr_vec3_t pos;
    evr_vec3_t vel;
    double distance;
    char tag[32];
} evr_observed_entity_t;

typedef struct {
    uint32_t observer_id;
    uint64_t world_tick;
    uint64_t world_state_hash;
    uint32_t total_detected;
    uint32_t count;
    uint32_t truncated_count;
    evr_observed_entity_t entities[EVR_MAX_OBSERVATIONS];
} evr_observation_t;

evr_sensor_profile_t evr_sensor_default_profile(void);

bool evr_perceive_world(
    const evr_sim_world_t *world,
    uint32_t observer_id,
    const evr_sensor_profile_t *profile,
    evr_observation_t *out_obs
);

#ifdef __cplusplus
}
#endif

#endif /* EVR_PERCEPTION_H */
