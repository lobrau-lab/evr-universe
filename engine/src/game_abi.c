#include "evr_engine/game_abi.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct evr_game_engine {
    evr_sim_world_t world;
    evr_game_config_t config;
    uint64_t commands_accepted;
    uint64_t commands_rejected;
};

static bool vec3_is_finite(evr_vec3_t v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

static bool vec3_speed_ok(evr_vec3_t v, double max_speed) {
    if (max_speed <= 0.0) return true;
    double speed_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    double limit = max_speed + 1e-9;
    return speed_sq <= limit * limit;
}

static bool pos_within_bounds(const evr_game_config_t *cfg, evr_vec3_t pos) {
    if (!cfg->enforce_bounds) return true;
    return pos.x >= cfg->world_min_x && pos.x <= cfg->world_max_x &&
           pos.y >= cfg->world_min_y && pos.y <= cfg->world_max_y;
}

static bool config_is_valid(const evr_game_config_t *cfg) {
    if (!cfg) return false;
    if (!isfinite(cfg->fixed_dt_sec) || cfg->fixed_dt_sec <= 0.0 || cfg->fixed_dt_sec > 1.0) {
        return false;
    }
    if (!isfinite(cfg->max_speed) || cfg->max_speed < 0.0) {
        return false;
    }
    if (cfg->enforce_bounds) {
        if (!isfinite(cfg->world_min_x) || !isfinite(cfg->world_max_x) ||
            !isfinite(cfg->world_min_y) || !isfinite(cfg->world_max_y)) {
            return false;
        }
        if (cfg->world_min_x >= cfg->world_max_x || cfg->world_min_y >= cfg->world_max_y) {
            return false;
        }
    }
    return true;
}

evr_game_engine_t *evr_game_engine_create(const evr_game_config_t *config) {
    if (!config_is_valid(config)) return NULL;
    evr_game_engine_t *engine = (evr_game_engine_t *)calloc(1, sizeof(*engine));
    if (!engine) return NULL;
    engine->config = *config;
    evr_sim_init(&engine->world, config->seed, config->fixed_dt_sec);
    return engine;
}

static evr_abi_status_t reject(evr_game_engine_t *engine, evr_abi_status_t status) {
    if (engine) engine->commands_rejected++;
    return status;
}

evr_abi_status_t evr_game_engine_execute(
    evr_game_engine_t *engine,
    const evr_game_command_t *command,
    uint32_t *out_entity_id
) {
    if (!engine || !command) return EVR_ABI_ERR_NULL_ARG;

    switch (command->type) {
    case EVR_CMD_SPAWN_ENTITY: {
        if (!vec3_is_finite(command->vec_a) ||
            !vec3_is_finite(command->vec_b) ||
            !vec3_is_finite(command->half_extents)) {
            return reject(engine, EVR_ABI_ERR_NON_FINITE);
        }
        if (command->half_extents.x < 0.0 ||
            command->half_extents.y < 0.0 ||
            command->half_extents.z < 0.0) {
            return reject(engine, EVR_ABI_ERR_INVALID_COMMAND);
        }
        if (!pos_within_bounds(&engine->config, command->vec_a)) {
            return reject(engine, EVR_ABI_ERR_OUT_OF_BOUNDS);
        }
        if (!vec3_speed_ok(command->vec_b, engine->config.max_speed)) {
            return reject(engine, EVR_ABI_ERR_SPEED_LIMIT);
        }
        if (command->entity_id != 0 && evr_sim_find(&engine->world, command->entity_id) != NULL) {
            return reject(engine, EVR_ABI_ERR_DUPLICATE_ENTITY);
        }
        if (engine->world.count >= EVR_ECS_MAX_ENTITIES) {
            return reject(engine, EVR_ABI_ERR_CAPACITY);
        }
        char safe_tag[32];
        memcpy(safe_tag, command->tag, sizeof(safe_tag));
        safe_tag[sizeof(safe_tag) - 1] = '\0';

        uint32_t id = evr_sim_spawn(
            &engine->world,
            command->entity_id,
            command->vec_a,
            command->vec_b,
            command->half_extents,
            safe_tag
        );
        if (id == 0) return reject(engine, EVR_ABI_ERR_CAPACITY);
        if (out_entity_id) *out_entity_id = id;
        engine->commands_accepted++;
        return EVR_ABI_OK;
    }

    case EVR_CMD_DESPAWN_ENTITY: {
        if (command->entity_id == 0) return reject(engine, EVR_ABI_ERR_ENTITY_NOT_FOUND);
        if (!evr_sim_despawn(&engine->world, command->entity_id)) {
            return reject(engine, EVR_ABI_ERR_ENTITY_NOT_FOUND);
        }
        if (out_entity_id) *out_entity_id = command->entity_id;
        engine->commands_accepted++;
        return EVR_ABI_OK;
    }

    case EVR_CMD_SET_VELOCITY: {
        if (!vec3_is_finite(command->vec_a)) {
            return reject(engine, EVR_ABI_ERR_NON_FINITE);
        }
        if (!vec3_speed_ok(command->vec_a, engine->config.max_speed)) {
            return reject(engine, EVR_ABI_ERR_SPEED_LIMIT);
        }
        evr_entity_t *e = evr_sim_find(&engine->world, command->entity_id);
        if (!e) return reject(engine, EVR_ABI_ERR_ENTITY_NOT_FOUND);
        e->vel = command->vec_a;
        if (out_entity_id) *out_entity_id = e->id;
        engine->commands_accepted++;
        return EVR_ABI_OK;
    }

    case EVR_CMD_APPLY_IMPULSE: {
        if (!vec3_is_finite(command->vec_a)) {
            return reject(engine, EVR_ABI_ERR_NON_FINITE);
        }
        evr_entity_t *e = evr_sim_find(&engine->world, command->entity_id);
        if (!e) return reject(engine, EVR_ABI_ERR_ENTITY_NOT_FOUND);
        evr_vec3_t next_vel = evr_vec3_add(e->vel, command->vec_a);
        if (!vec3_is_finite(next_vel)) {
            return reject(engine, EVR_ABI_ERR_NON_FINITE);
        }
        if (!vec3_speed_ok(next_vel, engine->config.max_speed)) {
            return reject(engine, EVR_ABI_ERR_SPEED_LIMIT);
        }
        e->vel = next_vel;
        if (out_entity_id) *out_entity_id = e->id;
        engine->commands_accepted++;
        return EVR_ABI_OK;
    }

    case EVR_CMD_STOP_ENTITY: {
        evr_entity_t *e = evr_sim_find(&engine->world, command->entity_id);
        if (!e) return reject(engine, EVR_ABI_ERR_ENTITY_NOT_FOUND);
        e->vel = (evr_vec3_t){0.0, 0.0, 0.0};
        if (out_entity_id) *out_entity_id = e->id;
        engine->commands_accepted++;
        return EVR_ABI_OK;
    }

    default:
        return reject(engine, EVR_ABI_ERR_INVALID_COMMAND);
    }
}

evr_abi_status_t evr_game_engine_step(
    evr_game_engine_t *engine,
    uint32_t ticks
) {
    if (!engine) return EVR_ABI_ERR_NULL_ARG;
    for (uint32_t t = 0; t < ticks; t++) {
        evr_sim_step(&engine->world);
        if (engine->config.enforce_bounds) {
            for (uint32_t i = 0; i < engine->world.count; i++) {
                evr_entity_t *e = &engine->world.entities[i];
                if (!e->active) continue;
                if (e->pos.x < engine->config.world_min_x) {
                    e->pos.x = engine->config.world_min_x;
                    if (e->vel.x < 0.0) e->vel.x = 0.0;
                } else if (e->pos.x > engine->config.world_max_x) {
                    e->pos.x = engine->config.world_max_x;
                    if (e->vel.x > 0.0) e->vel.x = 0.0;
                }
                if (e->pos.y < engine->config.world_min_y) {
                    e->pos.y = engine->config.world_min_y;
                    if (e->vel.y < 0.0) e->vel.y = 0.0;
                } else if (e->pos.y > engine->config.world_max_y) {
                    e->pos.y = engine->config.world_max_y;
                    if (e->vel.y > 0.0) e->vel.y = 0.0;
                }
            }
        }
    }
    return EVR_ABI_OK;
}

static int cmp_entity_state_by_id(const void *a, const void *b) {
    const evr_game_entity_state_t *ea = (const evr_game_entity_state_t *)a;
    const evr_game_entity_state_t *eb = (const evr_game_entity_state_t *)b;
    if (ea->id < eb->id) return -1;
    if (ea->id > eb->id) return 1;
    return 0;
}

evr_abi_status_t evr_game_engine_get_state(
    const evr_game_engine_t *engine,
    evr_game_state_t *out_state
) {
    if (!engine || !out_state) return EVR_ABI_ERR_NULL_ARG;
    memset(out_state, 0, sizeof(*out_state));
    out_state->seed = engine->world.seed;
    out_state->tick = engine->world.tick;
    out_state->fixed_dt_sec = engine->world.fixed_dt_sec;
    out_state->collision_count = engine->world.collision_count;
    out_state->state_hash = evr_sim_state_hash(&engine->world);
    out_state->commands_accepted = engine->commands_accepted;
    out_state->commands_rejected = engine->commands_rejected;

    uint32_t active_n = 0;
    for (uint32_t i = 0; i < engine->world.count; i++) {
        const evr_entity_t *e = &engine->world.entities[i];
        if (!e->active) continue;
        evr_game_entity_state_t *dst = &out_state->entities[active_n++];
        dst->id = e->id;
        dst->pos = e->pos;
        dst->vel = e->vel;
        dst->half_extents = e->half_extents;
        memcpy(dst->tag, e->tag, sizeof(dst->tag));
    }
    qsort(out_state->entities, active_n, sizeof(out_state->entities[0]), cmp_entity_state_by_id);
    out_state->entity_count = active_n;
    return EVR_ABI_OK;
}

evr_abi_status_t evr_game_engine_emit_trace_json(
    const evr_game_engine_t *engine,
    double step_us,
    int64_t mem_bytes,
    char *out_buf,
    size_t out_cap
) {
    if (!engine || !out_buf) return EVR_ABI_ERR_NULL_ARG;
    int written = evr_trace_emit_json(&engine->world, step_us, mem_bytes, out_buf, out_cap);
    if (written < 0 || (size_t)written >= out_cap) {
        return EVR_ABI_ERR_BUFFER_TOO_SMALL;
    }
    return EVR_ABI_OK;
}

void evr_game_engine_destroy(evr_game_engine_t *engine) {
    free(engine);
}
