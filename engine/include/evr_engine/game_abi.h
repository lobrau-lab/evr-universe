#ifndef EVR_GAME_ABI_H
#define EVR_GAME_ABI_H

#include "evr_engine/action_schedule.h"
#include "evr_engine/engine.h"
#include "evr_engine/perception.h"
#include "evr_engine/temporal.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EVR_GAME_ABI_VERSION 1u

/* Opaque simulation handle — callers cannot directly mutate engine memory. */
typedef struct evr_game_engine evr_game_engine_t;

typedef enum {
    EVR_ABI_OK                   = 0,
    EVR_ABI_ERR_NULL_ARG         = -1,
    EVR_ABI_ERR_INVALID_CONFIG   = -2,
    EVR_ABI_ERR_INVALID_COMMAND  = -3,
    EVR_ABI_ERR_OUT_OF_BOUNDS    = -4,
    EVR_ABI_ERR_SPEED_LIMIT      = -5,
    EVR_ABI_ERR_ENTITY_NOT_FOUND = -6,
    EVR_ABI_ERR_DUPLICATE_ENTITY = -7,
    EVR_ABI_ERR_CAPACITY         = -8,
    EVR_ABI_ERR_NON_FINITE       = -9,
    EVR_ABI_ERR_BUFFER_TOO_SMALL = -10
} evr_abi_status_t;

typedef struct {
    uint64_t seed;
    double fixed_dt_sec;
    bool enforce_bounds;
    double world_min_x;
    double world_min_y;
    double world_max_x;
    double world_max_y;
    double max_speed; /* 0.0 = unlimited; > 0.0 enforces |v| <= max_speed */
} evr_game_config_t;

typedef enum {
    EVR_CMD_NONE           = 0,
    EVR_CMD_SPAWN_ENTITY   = 1,
    EVR_CMD_DESPAWN_ENTITY = 2,
    EVR_CMD_SET_VELOCITY   = 3,
    EVR_CMD_APPLY_IMPULSE  = 4,
    EVR_CMD_STOP_ENTITY    = 5
} evr_game_command_type_t;

typedef struct {
    evr_game_command_type_t type;
    uint32_t entity_id;      /* 0 = auto-assign on SPAWN; target entity ID otherwise */
    evr_vec3_t vec_a;        /* SPAWN: pos | SET_VELOCITY: vel | APPLY_IMPULSE: delta_v */
    evr_vec3_t vec_b;        /* SPAWN: initial vel */
    evr_vec3_t half_extents; /* SPAWN: half extents (>= 0) */
    char tag[32];            /* SPAWN: NUL-terminated label */
} evr_game_command_t;

typedef struct {
    uint32_t id;
    evr_vec3_t pos;
    evr_vec3_t vel;
    evr_vec3_t half_extents;
    char tag[32];
} evr_game_entity_state_t;

typedef struct {
    uint64_t seed;
    uint64_t tick;
    double fixed_dt_sec;
    uint32_t entity_count;
    uint32_t collision_count;
    uint64_t state_hash;
    uint64_t commands_accepted;
    uint64_t commands_rejected;
    evr_game_entity_state_t entities[EVR_ECS_MAX_ENTITIES]; /* sorted ascending by id */
} evr_game_state_t;

evr_game_engine_t *evr_game_engine_create(const evr_game_config_t *config);

evr_abi_status_t evr_game_engine_execute(
    evr_game_engine_t *engine,
    const evr_game_command_t *command,
    uint32_t *out_entity_id
);

evr_abi_status_t evr_game_engine_step(
    evr_game_engine_t *engine,
    uint32_t ticks
);

evr_abi_status_t evr_game_engine_get_state(
    const evr_game_engine_t *engine,
    evr_game_state_t *out_state
);

evr_abi_status_t evr_game_engine_emit_trace_json(
    const evr_game_engine_t *engine,
    double step_us,
    int64_t mem_bytes,
    char *out_buf,
    size_t out_cap
);

void evr_game_engine_destroy(evr_game_engine_t *engine);

/* ---- Stage 8: Additive Multi-Rate Temporal & Band-Limited Perception ABI ---- */

evr_abi_status_t evr_game_engine_configure_temporal(
    evr_game_engine_t *engine,
    const evr_temporal_config_t *config
);

evr_abi_status_t evr_game_engine_set_time_scale_ppm(
    evr_game_engine_t *engine,
    uint32_t new_scale_ppm
);

evr_abi_status_t evr_game_engine_set_subsystem_paused(
    evr_game_engine_t *engine,
    evr_clock_id_t clock_id,
    bool paused
);

/* Advances the integer master clock by wall_dt_us (scaled by time_scale_ppm).
 * Steps authoritative physics on each master tick where EVR_CLOCK_PHYSICS fires. */
evr_abi_status_t evr_game_engine_advance_temporal(
    evr_game_engine_t *engine,
    int64_t wall_dt_us,
    evr_temporal_step_report_t *out_report
);

evr_abi_status_t evr_game_engine_get_temporal(
    const evr_game_engine_t *engine,
    evr_temporal_bank_t *out_bank
);

/* Read-only band-limited perception query; never mutates authoritative world state. */
evr_abi_status_t evr_game_engine_perceive(
    const evr_game_engine_t *engine,
    uint32_t observer_id,
    const evr_sensor_profile_t *profile,
    evr_observation_t *out_obs
);

/* ---- Stage 9: Additive Action Scheduling, Policy Gate & Evidence Ledger ABI ---- */

evr_abi_status_t evr_game_engine_set_action_policy(
    evr_game_engine_t *engine,
    const evr_action_policy_t *policy
);

evr_abi_status_t evr_game_engine_submit_proposal(
    evr_game_engine_t *engine,
    const evr_action_proposal_t *proposal,
    uint64_t *out_proposal_id,
    evr_action_outcome_t *out_submit_outcome
);

evr_abi_status_t evr_game_engine_get_action_ledger(
    const evr_game_engine_t *engine,
    evr_action_record_t *out_records,
    uint32_t max_records,
    uint32_t *out_count,
    uint64_t *out_ledger_hash
);

#ifdef __cplusplus
}
#endif

#endif /* EVR_GAME_ABI_H */
