#ifndef EVR_ACTION_SCHEDULE_H
#define EVR_ACTION_SCHEDULE_H

#include "evr_engine/engine.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EVR_ACTION_QUEUE_CAPACITY  256u
#define EVR_ACTION_LEDGER_CAPACITY 512u
#define EVR_ACTION_MAX_ACTORS      128u

typedef enum {
    EVR_ACTION_ACCEPTED          = 0,
    EVR_ACTION_DENIED_POLICY     = 1,
    EVR_ACTION_DENIED_RATE_LIMIT = 2,
    EVR_ACTION_DENIED_VALIDATION = 3,
    EVR_ACTION_DENIED_EXPIRED    = 4,
    EVR_ACTION_DENIED_QUEUE_FULL = 5
} evr_action_outcome_t;

typedef struct {
    uint32_t allowed_command_mask;    /* Bitmask of (1u << command_type); 0xFFFFFFFFu = all */
    uint32_t min_ticks_between_actions; /* Rate limit per actor_id in master ticks (0 = unlimited) */
    uint32_t max_pending_per_actor;   /* Max queued proposals per actor (0 = queue capacity) */
    bool require_actor_match;         /* Require target entity_id == actor_id for entity commands */
} evr_action_policy_t;

typedef struct {
    uint64_t proposal_id;           /* 0 => auto-assigned monotonically by scheduler */
    uint32_t actor_id;
    uint64_t scheduled_master_tick; /* Master tick at which this proposal should resolve */
    uint32_t command_type;          /* Matches evr_game_command_type_t */
    uint32_t target_entity_id;
    evr_vec3_t vec_a;
    evr_vec3_t vec_b;
    evr_vec3_t half_extents;
    char tag[32];
    char planner_tag[32];
    uint64_t rationale_hash;
} evr_action_proposal_t;

typedef struct {
    uint64_t proposal_id;
    uint32_t actor_id;
    uint64_t scheduled_master_tick;
    uint64_t resolved_master_tick;
    uint32_t command_type;
    evr_action_outcome_t outcome;
    int32_t validation_status;
    uint64_t pre_state_hash;
    uint64_t post_state_hash;
    uint64_t rationale_hash;
    char planner_tag[32];
} evr_action_record_t;

typedef struct {
    uint32_t actor_id;
    bool has_accepted;
    uint64_t last_accepted_tick;
} evr_actor_rate_state_t;

typedef struct {
    evr_action_policy_t policy;
    uint64_t next_proposal_id;
    uint32_t queue_count;
    evr_action_proposal_t queue[EVR_ACTION_QUEUE_CAPACITY];
    uint32_t ledger_count;
    uint64_t total_records_emitted;
    evr_action_record_t ledger[EVR_ACTION_LEDGER_CAPACITY];
    uint32_t actor_state_count;
    evr_actor_rate_state_t actor_states[EVR_ACTION_MAX_ACTORS];
} evr_action_scheduler_t;

typedef int32_t (*evr_action_exec_fn)(
    void *ctx,
    const evr_action_proposal_t *proposal
);

typedef uint64_t (*evr_action_hash_fn)(const void *ctx);

evr_action_policy_t evr_action_default_policy(void);

void evr_action_scheduler_init(
    evr_action_scheduler_t *sched,
    const evr_action_policy_t *policy
);

void evr_action_scheduler_set_policy(
    evr_action_scheduler_t *sched,
    const evr_action_policy_t *policy
);

/* Enqueue a proposal for future (or current) master tick.
 * Rejects immediately (recording DENIED_QUEUE_FULL) if queue or per-actor cap is full. */
evr_action_outcome_t evr_action_scheduler_submit(
    evr_action_scheduler_t *sched,
    const evr_action_proposal_t *proposal,
    uint64_t current_master_tick,
    uint64_t current_state_hash,
    uint64_t *out_proposal_id
);

/* Deterministically resolve all due proposals (scheduled_master_tick <= current_master_tick)
 * in canonical order: (scheduled_master_tick ASC, actor_id ASC, proposal_id ASC). */
uint32_t evr_action_scheduler_resolve_tick(
    evr_action_scheduler_t *sched,
    uint64_t current_master_tick,
    void *exec_ctx,
    evr_action_exec_fn exec_fn,
    evr_action_hash_fn hash_fn
);

/* Canonical FNV-1a-64 hash over the entire evidence ledger for bit-for-bit replay verification. */
uint64_t evr_action_ledger_hash(const evr_action_scheduler_t *sched);

#ifdef __cplusplus
}
#endif

#endif /* EVR_ACTION_SCHEDULE_H */
