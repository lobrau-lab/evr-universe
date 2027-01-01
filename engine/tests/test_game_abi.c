#include "evr_engine/game_abi.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void test_lifecycle_and_invalid_configs(void) {
    assert(evr_game_engine_create(NULL) == NULL);

    evr_game_config_t bad_dt = {.seed = 1, .fixed_dt_sec = 0.0};
    assert(evr_game_engine_create(&bad_dt) == NULL);

    evr_game_config_t bad_speed = {.seed = 1, .fixed_dt_sec = 0.016, .max_speed = -5.0};
    assert(evr_game_engine_create(&bad_speed) == NULL);

    evr_game_config_t bad_bounds = {
        .seed = 1,
        .fixed_dt_sec = 0.016,
        .enforce_bounds = true,
        .world_min_x = 10.0,
        .world_max_x = 5.0,
        .world_min_y = 0.0,
        .world_max_y = 10.0
    };
    assert(evr_game_engine_create(&bad_bounds) == NULL);

    /* Null safety on all ABI calls */
    evr_game_command_t cmd = {0};
    evr_game_state_t st = {0};
    char buf[256];
    assert(evr_game_engine_execute(NULL, &cmd, NULL) == EVR_ABI_ERR_NULL_ARG);
    assert(evr_game_engine_step(NULL, 1) == EVR_ABI_ERR_NULL_ARG);
    assert(evr_game_engine_get_state(NULL, &st) == EVR_ABI_ERR_NULL_ARG);
    assert(evr_game_engine_emit_trace_json(NULL, -1.0, -1, buf, sizeof(buf)) == EVR_ABI_ERR_NULL_ARG);
    evr_game_engine_destroy(NULL); /* must be safe no-op */
}

static void test_regression_fixture_840640afb6fcf1f1(void) {
    /* Preserve exact baseline fixture from Stage 3/4:
     * seed=42, tick=10, entity 1 pos=(1.5, 2.25, 0) vel=(0.5, -0.25, 0),
     * entity 2 pos=(-3.0, 4.0, 1.0) vel=(0, 0, 0) -> MUST hash to 840640afb6fcf1f1. */
    evr_game_config_t cfg = {
        .seed = 42,
        .fixed_dt_sec = 1.0 / 60.0,
        .enforce_bounds = false,
        .max_speed = 0.0
    };
    evr_game_engine_t *eng = evr_game_engine_create(&cfg);
    assert(eng != NULL);

    /* Spawn in reverse ID order (2 then 1) to verify order-independent canonical hashing */
    evr_game_command_t spawn_b = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 2,
        .vec_a = {-3.0, 4.0, 1.0},
        .vec_b = {0.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "target"
    };
    evr_game_command_t spawn_a = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 1,
        .vec_a = {1.5, 2.25, 0.0},
        .vec_b = {0.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "agent"
    };

    uint32_t id_b = 0, id_a = 0;
    assert(evr_game_engine_execute(eng, &spawn_b, &id_b) == EVR_ABI_OK);
    assert(evr_game_engine_execute(eng, &spawn_a, &id_a) == EVR_ABI_OK);
    assert(id_b == 2 && id_a == 1);

    assert(evr_game_engine_step(eng, 10) == EVR_ABI_OK);

    evr_game_command_t set_vel_a = {
        .type = EVR_CMD_SET_VELOCITY,
        .entity_id = 1,
        .vec_a = {0.5, -0.25, 0.0}
    };
    assert(evr_game_engine_execute(eng, &set_vel_a, NULL) == EVR_ABI_OK);

    evr_game_state_t st;
    assert(evr_game_engine_get_state(eng, &st) == EVR_ABI_OK);
    assert(st.tick == 10);
    assert(st.entity_count == 2);
    /* Entities must be returned in canonical ascending ID order regardless of spawn order */
    assert(st.entities[0].id == 1);
    assert(st.entities[1].id == 2);
    assert(st.state_hash == UINT64_C(0x840640afb6fcf1f1));
    assert(st.commands_accepted == 3);
    assert(st.commands_rejected == 0);

    char json[512];
    assert(evr_game_engine_emit_trace_json(eng, -1.0, -1, json, sizeof(json)) == EVR_ABI_OK);
    assert(strstr(json, "\"state_hash\":\"840640afb6fcf1f1\"") != NULL);
    assert(strstr(json, "\"step_us\":null") != NULL);
    assert(strstr(json, "\"memory_used_bytes\":null") != NULL);

    evr_game_engine_destroy(eng);
}

static void test_command_validation_and_authoritative_bounds(void) {
    evr_game_config_t cfg = {
        .seed = 77,
        .fixed_dt_sec = 0.5,
        .enforce_bounds = true,
        .world_min_x = 0.0,
        .world_min_y = 0.0,
        .world_max_x = 10.0,
        .world_max_y = 10.0,
        .max_speed = 5.0
    };
    evr_game_engine_t *eng = evr_game_engine_create(&cfg);
    assert(eng != NULL);

    /* Reject out-of-bounds spawn */
    evr_game_command_t oob = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 1,
        .vec_a = {15.0, 2.0, 0.0},
        .vec_b = {0.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "oob"
    };
    assert(evr_game_engine_execute(eng, &oob, NULL) == EVR_ABI_ERR_OUT_OF_BOUNDS);

    /* Reject NaN */
    evr_game_command_t nan_cmd = oob;
    nan_cmd.vec_a.x = NAN;
    assert(evr_game_engine_execute(eng, &nan_cmd, NULL) == EVR_ABI_ERR_NON_FINITE);

    /* Reject excessive speed */
    evr_game_command_t fast_spawn = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 1,
        .vec_a = {5.0, 5.0, 0.0},
        .vec_b = {10.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "fast"
    };
    assert(evr_game_engine_execute(eng, &fast_spawn, NULL) == EVR_ABI_ERR_SPEED_LIMIT);

    /* Reject unknown command type */
    evr_game_command_t bad_type = {.type = (evr_game_command_type_t)99};
    assert(evr_game_engine_execute(eng, &bad_type, NULL) == EVR_ABI_ERR_INVALID_COMMAND);

    /* Valid spawn */
    evr_game_command_t ok_spawn = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 10,
        .vec_a = {8.0, 5.0, 0.0},
        .vec_b = {4.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "agent"
    };
    assert(evr_game_engine_execute(eng, &ok_spawn, NULL) == EVR_ABI_OK);

    /* Reject duplicate entity ID */
    assert(evr_game_engine_execute(eng, &ok_spawn, NULL) == EVR_ABI_ERR_DUPLICATE_ENTITY);

    /* Reject velocity command on nonexistent entity */
    evr_game_command_t missing_vel = {
        .type = EVR_CMD_SET_VELOCITY,
        .entity_id = 999,
        .vec_a = {1.0, 0.0, 0.0}
    };
    assert(evr_game_engine_execute(eng, &missing_vel, NULL) == EVR_ABI_ERR_ENTITY_NOT_FOUND);

    /* Step 2 ticks at dt=0.5, vel_x=4.0: 8 -> 10 -> clamped at 10 with vel_x zeroed */
    assert(evr_game_engine_step(eng, 2) == EVR_ABI_OK);
    evr_game_state_t st;
    assert(evr_game_engine_get_state(eng, &st) == EVR_ABI_OK);
    assert(st.entity_count == 1);
    assert(fabs(st.entities[0].pos.x - 10.0) < 1e-9);
    assert(fabs(st.entities[0].vel.x - 0.0) < 1e-9);
    assert(st.commands_accepted == 1);
    assert(st.commands_rejected == 6);

    /* Apply impulse + stop + despawn */
    evr_game_command_t imp = {.type = EVR_CMD_APPLY_IMPULSE, .entity_id = 10, .vec_a = {-2.0, 1.0, 0.0}};
    assert(evr_game_engine_execute(eng, &imp, NULL) == EVR_ABI_OK);
    evr_game_command_t stop = {.type = EVR_CMD_STOP_ENTITY, .entity_id = 10};
    assert(evr_game_engine_execute(eng, &stop, NULL) == EVR_ABI_OK);
    evr_game_command_t despawn = {.type = EVR_CMD_DESPAWN_ENTITY, .entity_id = 10};
    assert(evr_game_engine_execute(eng, &despawn, NULL) == EVR_ABI_OK);
    assert(evr_game_engine_execute(eng, &despawn, NULL) == EVR_ABI_ERR_ENTITY_NOT_FOUND);

    evr_game_engine_destroy(eng);
}

static void test_stage8_temporal_and_perception_abi(void) {
    evr_game_config_t cfg = {
        .seed = 808,
        .fixed_dt_sec = 0.01, /* 10 ms clean step */
        .enforce_bounds = false,
        .max_speed = 10.0
    };
    evr_game_engine_t *eng = evr_game_engine_create(&cfg);
    assert(eng != NULL);

    evr_game_command_t s1 = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 1,
        .vec_a = {0.0, 0.0, 0.0},
        .vec_b = {1.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "obs"
    };
    evr_game_command_t s2 = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 2,
        .vec_a = {4.0, 0.0, 0.0},
        .vec_b = {0.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "near"
    };
    evr_game_command_t s3 = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 3,
        .vec_a = {50.0, 0.0, 0.0},
        .vec_b = {0.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "far"
    };
    assert(evr_game_engine_execute(eng, &s1, NULL) == EVR_ABI_OK);
    assert(evr_game_engine_execute(eng, &s2, NULL) == EVR_ABI_OK);
    assert(evr_game_engine_execute(eng, &s3, NULL) == EVR_ABI_OK);

    /* Advance 60 ms -> 6 master ticks: Physics=6, Perception=3, AI=1 */
    evr_temporal_step_report_t rep;
    assert(evr_game_engine_advance_temporal(eng, 60000, &rep) == EVR_ABI_OK);
    assert(rep.master_ticks_executed == 6);
    assert(rep.subsystem_ticks[EVR_CLOCK_PHYSICS] == 6);
    assert(rep.subsystem_ticks[EVR_CLOCK_PERCEPTION] == 3);
    assert(rep.subsystem_ticks[EVR_CLOCK_AI] == 1);

    /* Pause physics only -> master clock advances, world tick does NOT */
    assert(evr_game_engine_set_subsystem_paused(eng, EVR_CLOCK_PHYSICS, true) == EVR_ABI_OK);
    assert(evr_game_engine_advance_temporal(eng, 20000, &rep) == EVR_ABI_OK);
    assert(rep.master_ticks_executed == 2);
    assert(rep.subsystem_ticks[EVR_CLOCK_PHYSICS] == 0);
    assert(rep.subsystem_skipped[EVR_CLOCK_PHYSICS] == 2);
    assert(rep.subsystem_ticks[EVR_CLOCK_PERCEPTION] == 1);

    evr_game_state_t st;
    assert(evr_game_engine_get_state(eng, &st) == EVR_ABI_OK);
    assert(st.tick == 6); /* physics stayed paused at tick 6 */

    /* Read-only perception sees near(2) but NOT far(3) */
    evr_sensor_profile_t prof = evr_sensor_default_profile();
    prof.max_range = 10.0;
    evr_observation_t obs;
    assert(evr_game_engine_perceive(eng, 1, &prof, &obs) == EVR_ABI_OK);
    assert(obs.count == 1);
    assert(obs.entities[0].id == 2);

    evr_game_engine_destroy(eng);
}

static void test_stage9_action_proposal_policy_and_ledger_abi(void) {
    evr_game_config_t cfg = {
        .seed = 909,
        .fixed_dt_sec = 0.01,
        .enforce_bounds = true,
        .world_min_x = 0.0,
        .world_min_y = 0.0,
        .world_max_x = 20.0,
        .world_max_y = 20.0,
        .max_speed = 3.0
    };
    evr_game_engine_t *eng = evr_game_engine_create(&cfg);
    assert(eng != NULL);

    evr_game_command_t s1 = {
        .type = EVR_CMD_SPAWN_ENTITY,
        .entity_id = 1,
        .vec_a = {2.0, 2.0, 0.0},
        .vec_b = {0.0, 0.0, 0.0},
        .half_extents = {0.5, 0.5, 0.5},
        .tag = "actor"
    };
    assert(evr_game_engine_execute(eng, &s1, NULL) == EVR_ABI_OK);

    evr_action_policy_t pol = evr_action_default_policy();
    pol.allowed_command_mask = (1u << EVR_CMD_SET_VELOCITY) | (1u << EVR_CMD_STOP_ENTITY);
    pol.min_ticks_between_actions = 3;
    pol.require_actor_match = true;
    assert(evr_game_engine_set_action_policy(eng, &pol) == EVR_ABI_OK);

    /* Proposal 1 (tick 1): valid SET_VELOCITY */
    evr_action_proposal_t p1 = {
        .actor_id = 1,
        .scheduled_master_tick = 1,
        .command_type = EVR_CMD_SET_VELOCITY,
        .target_entity_id = 1,
        .vec_a = {2.0, 0.0, 0.0},
        .planner_tag = "nova",
        .rationale_hash = 0x1111
    };
    /* Proposal 2 (tick 2): rate-limited */
    evr_action_proposal_t p2 = p1;
    p2.scheduled_master_tick = 2;
    p2.rationale_hash = 0x2222;
    /* Proposal 3 (tick 4): exceeds speed limit (10.0 > 3.0) -> DENIED_VALIDATION */
    evr_action_proposal_t p3 = p1;
    p3.scheduled_master_tick = 4;
    p3.vec_a.x = 10.0;
    p3.rationale_hash = 0x3333;

    uint64_t id1 = 0, id2 = 0, id3 = 0;
    assert(evr_game_engine_submit_proposal(eng, &p1, &id1, NULL) == EVR_ABI_OK);
    assert(evr_game_engine_submit_proposal(eng, &p2, &id2, NULL) == EVR_ABI_OK);
    assert(evr_game_engine_submit_proposal(eng, &p3, &id3, NULL) == EVR_ABI_OK);
    assert(id1 == 1 && id2 == 2 && id3 == 3);

    evr_temporal_step_report_t rep;
    assert(evr_game_engine_advance_temporal(eng, 40000, &rep) == EVR_ABI_OK);
    assert(rep.master_ticks_executed == 4);

    evr_action_record_t recs[8];
    uint32_t count = 0;
    uint64_t ledger_hash = 0;
    assert(evr_game_engine_get_action_ledger(eng, recs, 8, &count, &ledger_hash) == EVR_ABI_OK);
    assert(count == 3);
    assert(ledger_hash != 0);
    assert(recs[0].outcome == EVR_ACTION_ACCEPTED);
    assert(recs[0].pre_state_hash != recs[0].post_state_hash);
    assert(recs[1].outcome == EVR_ACTION_DENIED_RATE_LIMIT);
    assert(recs[1].pre_state_hash == recs[1].post_state_hash);
    assert(recs[2].outcome == EVR_ACTION_DENIED_VALIDATION);
    assert(recs[2].validation_status == EVR_ABI_ERR_SPEED_LIMIT);
    assert(recs[2].pre_state_hash == recs[2].post_state_hash);

    evr_game_engine_destroy(eng);
}

int main(void) {
    test_lifecycle_and_invalid_configs();
    test_regression_fixture_840640afb6fcf1f1();
    test_command_validation_and_authoritative_bounds();
    test_stage8_temporal_and_perception_abi();
    test_stage9_action_proposal_policy_and_ledger_abi();
    printf("EVR_GAME_ABI_C17_TESTS: ALL PASSED (BASELINE_FIXTURE=840640afb6fcf1f1)\n");
    return 0;
}
