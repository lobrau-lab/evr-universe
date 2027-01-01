#include "evr_engine/action_schedule.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint64_t state_val;
    int32_t fail_on_cmd;
} mock_ctx_t;

static int32_t mock_exec(void *ctx, const evr_action_proposal_t *p) {
    mock_ctx_t *m = (mock_ctx_t *)ctx;
    if ((int32_t)p->command_type == m->fail_on_cmd) return -5;
    m->state_val = (m->state_val * 31u) + p->proposal_id + p->actor_id;
    return 0;
}

static uint64_t mock_hash(const void *ctx) {
    const mock_ctx_t *m = (const mock_ctx_t *)ctx;
    return m->state_val;
}

static void test_policy_rate_limit_and_canonical_order(void) {
    evr_action_policy_t pol = evr_action_default_policy();
    pol.allowed_command_mask = (1u << 3u) | (1u << 5u); /* Allow SET_VELOCITY(3) and STOP(5) only */
    pol.min_ticks_between_actions = 4;
    pol.require_actor_match = true;

    evr_action_scheduler_t sched;
    evr_action_scheduler_init(&sched, &pol);

    mock_ctx_t ctx = {.state_val = 100, .fail_on_cmd = 99};

    /* Submit actor 2 then actor 1 for tick 5 -> must resolve actor 1 BEFORE actor 2 */
    evr_action_proposal_t p2 = {.actor_id = 2, .scheduled_master_tick = 5, .command_type = 3, .target_entity_id = 2, .planner_tag = "nova"};
    evr_action_proposal_t p1 = {.actor_id = 1, .scheduled_master_tick = 5, .command_type = 3, .target_entity_id = 1, .planner_tag = "nova"};
    /* Disallowed command type (2 = DESPAWN) */
    evr_action_proposal_t p_bad_cmd = {.actor_id = 3, .scheduled_master_tick = 5, .command_type = 2, .target_entity_id = 3};
    /* Actor mismatch (actor 1 trying to command entity 2) */
    evr_action_proposal_t p_hijack = {.actor_id = 1, .scheduled_master_tick = 5, .command_type = 3, .target_entity_id = 2};
    /* Rate-limited second action for actor 1 at tick 7 (5 + 2 < 4) */
    evr_action_proposal_t p_fast = {.actor_id = 1, .scheduled_master_tick = 7, .command_type = 5, .target_entity_id = 1};
    /* Allowed second action for actor 1 at tick 9 (5 + 4 >= 4) */
    evr_action_proposal_t p_ok2 = {.actor_id = 1, .scheduled_master_tick = 9, .command_type = 5, .target_entity_id = 1};
    /* Expired proposal (scheduled at tick 3, resolved at tick 5) */
    evr_action_proposal_t p_old = {.actor_id = 4, .scheduled_master_tick = 3, .command_type = 3, .target_entity_id = 4};

    assert(evr_action_scheduler_submit(&sched, &p2, 1, 100, NULL) == EVR_ACTION_ACCEPTED);
    assert(evr_action_scheduler_submit(&sched, &p1, 1, 100, NULL) == EVR_ACTION_ACCEPTED);
    assert(evr_action_scheduler_submit(&sched, &p_bad_cmd, 1, 100, NULL) == EVR_ACTION_ACCEPTED);
    assert(evr_action_scheduler_submit(&sched, &p_hijack, 1, 100, NULL) == EVR_ACTION_ACCEPTED);
    assert(evr_action_scheduler_submit(&sched, &p_fast, 1, 100, NULL) == EVR_ACTION_ACCEPTED);
    assert(evr_action_scheduler_submit(&sched, &p_ok2, 1, 100, NULL) == EVR_ACTION_ACCEPTED);
    assert(evr_action_scheduler_submit(&sched, &p_old, 1, 100, NULL) == EVR_ACTION_ACCEPTED);

    uint32_t resolved5 = evr_action_scheduler_resolve_tick(&sched, 5, &ctx, mock_exec, mock_hash);
    assert(resolved5 == 5);
    /* Order at tick 5: expired(tick 3), then tick 5 sorted by actor_id (1 valid, 1 hijack, 2 valid, 3 bad_cmd) */
    assert(sched.ledger[0].outcome == EVR_ACTION_DENIED_EXPIRED);
    assert(sched.ledger[0].pre_state_hash == sched.ledger[0].post_state_hash);
    assert(sched.ledger[1].actor_id == 1 && sched.ledger[1].outcome == EVR_ACTION_ACCEPTED);
    assert(sched.ledger[1].pre_state_hash != sched.ledger[1].post_state_hash);
    assert(sched.ledger[2].actor_id == 1 && sched.ledger[2].outcome == EVR_ACTION_DENIED_POLICY);
    assert(sched.ledger[2].pre_state_hash == sched.ledger[2].post_state_hash);
    assert(sched.ledger[3].actor_id == 2 && sched.ledger[3].outcome == EVR_ACTION_ACCEPTED);
    assert(sched.ledger[4].actor_id == 3 && sched.ledger[4].outcome == EVR_ACTION_DENIED_POLICY);

    /* Tick 7: actor 1 rate-limited */
    assert(evr_action_scheduler_resolve_tick(&sched, 7, &ctx, mock_exec, mock_hash) == 1);
    assert(sched.ledger[5].outcome == EVR_ACTION_DENIED_RATE_LIMIT);
    assert(sched.ledger[5].pre_state_hash == sched.ledger[5].post_state_hash);

    /* Tick 9: actor 1 allowed again */
    assert(evr_action_scheduler_resolve_tick(&sched, 9, &ctx, mock_exec, mock_hash) == 1);
    assert(sched.ledger[6].outcome == EVR_ACTION_ACCEPTED);
    assert(evr_action_ledger_hash(&sched) != 0);
}

int main(void) {
    test_policy_rate_limit_and_canonical_order();
    printf("EVR_ACTION_SCHEDULE_C17_TESTS: ALL PASSED\n");
    return 0;
}
