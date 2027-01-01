#include "evr_engine/action_schedule.h"

#include <stdlib.h>
#include <string.h>

evr_action_policy_t evr_action_default_policy(void) {
    evr_action_policy_t p;
    memset(&p, 0, sizeof(p));
    p.allowed_command_mask = 0xFFFFFFFFu;
    p.min_ticks_between_actions = 0;
    p.max_pending_per_actor = 0;
    p.require_actor_match = false;
    return p;
}

void evr_action_scheduler_init(
    evr_action_scheduler_t *sched,
    const evr_action_policy_t *policy
) {
    if (!sched) return;
    memset(sched, 0, sizeof(*sched));
    sched->policy = policy ? *policy : evr_action_default_policy();
    sched->next_proposal_id = 1;
}

void evr_action_scheduler_set_policy(
    evr_action_scheduler_t *sched,
    const evr_action_policy_t *policy
) {
    if (!sched || !policy) return;
    sched->policy = *policy;
}

static void record_outcome(
    evr_action_scheduler_t *sched,
    const evr_action_proposal_t *p,
    uint64_t resolved_tick,
    evr_action_outcome_t outcome,
    int32_t validation_status,
    uint64_t pre_hash,
    uint64_t post_hash
) {
    sched->total_records_emitted++;
    if (sched->ledger_count >= EVR_ACTION_LEDGER_CAPACITY) {
        return;
    }
    evr_action_record_t *rec = &sched->ledger[sched->ledger_count++];
    memset(rec, 0, sizeof(*rec));
    rec->proposal_id = p->proposal_id;
    rec->actor_id = p->actor_id;
    rec->scheduled_master_tick = p->scheduled_master_tick;
    rec->resolved_master_tick = resolved_tick;
    rec->command_type = p->command_type;
    rec->outcome = outcome;
    rec->validation_status = validation_status;
    rec->pre_state_hash = pre_hash;
    rec->post_state_hash = post_hash;
    rec->rationale_hash = p->rationale_hash;
    memcpy(rec->planner_tag, p->planner_tag, sizeof(rec->planner_tag));
    rec->planner_tag[sizeof(rec->planner_tag) - 1] = '\0';
}

evr_action_outcome_t evr_action_scheduler_submit(
    evr_action_scheduler_t *sched,
    const evr_action_proposal_t *proposal,
    uint64_t current_master_tick,
    uint64_t current_state_hash,
    uint64_t *out_proposal_id
) {
    if (!sched || !proposal) return EVR_ACTION_DENIED_VALIDATION;

    evr_action_proposal_t copy = *proposal;
    if (copy.proposal_id == 0) {
        copy.proposal_id = sched->next_proposal_id++;
    } else if (copy.proposal_id >= sched->next_proposal_id) {
        sched->next_proposal_id = copy.proposal_id + 1;
    }
    copy.tag[sizeof(copy.tag) - 1] = '\0';
    copy.planner_tag[sizeof(copy.planner_tag) - 1] = '\0';
    if (out_proposal_id) *out_proposal_id = copy.proposal_id;

    if (sched->queue_count >= EVR_ACTION_QUEUE_CAPACITY) {
        record_outcome(sched, &copy, current_master_tick, EVR_ACTION_DENIED_QUEUE_FULL, -1,
                       current_state_hash, current_state_hash);
        return EVR_ACTION_DENIED_QUEUE_FULL;
    }

    if (sched->policy.max_pending_per_actor > 0) {
        uint32_t pending = 0;
        for (uint32_t i = 0; i < sched->queue_count; i++) {
            if (sched->queue[i].actor_id == copy.actor_id) pending++;
        }
        if (pending >= sched->policy.max_pending_per_actor) {
            record_outcome(sched, &copy, current_master_tick, EVR_ACTION_DENIED_QUEUE_FULL, -1,
                           current_state_hash, current_state_hash);
            return EVR_ACTION_DENIED_QUEUE_FULL;
        }
    }

    sched->queue[sched->queue_count++] = copy;
    return EVR_ACTION_ACCEPTED;
}

static evr_actor_rate_state_t *find_or_create_actor_state(
    evr_action_scheduler_t *sched,
    uint32_t actor_id
) {
    for (uint32_t i = 0; i < sched->actor_state_count; i++) {
        if (sched->actor_states[i].actor_id == actor_id) {
            return &sched->actor_states[i];
        }
    }
    if (sched->actor_state_count >= EVR_ACTION_MAX_ACTORS) return NULL;
    evr_actor_rate_state_t *st = &sched->actor_states[sched->actor_state_count++];
    st->actor_id = actor_id;
    st->has_accepted = false;
    st->last_accepted_tick = 0;
    return st;
}

static int cmp_proposals_canonical(const void *a, const void *b) {
    const evr_action_proposal_t *pa = (const evr_action_proposal_t *)a;
    const evr_action_proposal_t *pb = (const evr_action_proposal_t *)b;
    if (pa->scheduled_master_tick < pb->scheduled_master_tick) return -1;
    if (pa->scheduled_master_tick > pb->scheduled_master_tick) return 1;
    if (pa->actor_id < pb->actor_id) return -1;
    if (pa->actor_id > pb->actor_id) return 1;
    if (pa->proposal_id < pb->proposal_id) return -1;
    if (pa->proposal_id > pb->proposal_id) return 1;
    return 0;
}

uint32_t evr_action_scheduler_resolve_tick(
    evr_action_scheduler_t *sched,
    uint64_t current_master_tick,
    void *exec_ctx,
    evr_action_exec_fn exec_fn,
    evr_action_hash_fn hash_fn
) {
    if (!sched || !exec_fn || !hash_fn) return 0;

    evr_action_proposal_t due[EVR_ACTION_QUEUE_CAPACITY];
    uint32_t due_n = 0;
    uint32_t remain_n = 0;

    for (uint32_t i = 0; i < sched->queue_count; i++) {
        if (sched->queue[i].scheduled_master_tick <= current_master_tick) {
            due[due_n++] = sched->queue[i];
        } else {
            sched->queue[remain_n++] = sched->queue[i];
        }
    }
    sched->queue_count = remain_n;

    if (due_n == 0) return 0;
    qsort(due, due_n, sizeof(due[0]), cmp_proposals_canonical);

    for (uint32_t i = 0; i < due_n; i++) {
        const evr_action_proposal_t *p = &due[i];
        uint64_t pre_hash = hash_fn(exec_ctx);

        /* 1. Expired check */
        if (p->scheduled_master_tick < current_master_tick) {
            record_outcome(sched, p, current_master_tick, EVR_ACTION_DENIED_EXPIRED, -1,
                           pre_hash, pre_hash);
            continue;
        }

        /* 2. Command policy mask check */
        bool cmd_allowed = (p->command_type < 32u) &&
                           ((sched->policy.allowed_command_mask & (1u << p->command_type)) != 0u);
        if (!cmd_allowed) {
            record_outcome(sched, p, current_master_tick, EVR_ACTION_DENIED_POLICY, -1,
                           pre_hash, pre_hash);
            continue;
        }

        /* 3. Actor ownership match check (if enabled, non-spawn command must target actor_id) */
        if (sched->policy.require_actor_match &&
            p->command_type != 1u &&
            p->target_entity_id != p->actor_id) {
            record_outcome(sched, p, current_master_tick, EVR_ACTION_DENIED_POLICY, -1,
                           pre_hash, pre_hash);
            continue;
        }

        /* 4. Per-actor rate limit check */
        evr_actor_rate_state_t *rate = find_or_create_actor_state(sched, p->actor_id);
        if (sched->policy.min_ticks_between_actions > 0 && rate && rate->has_accepted) {
            uint64_t elapsed = current_master_tick - rate->last_accepted_tick;
            if (elapsed < (uint64_t)sched->policy.min_ticks_between_actions) {
                record_outcome(sched, p, current_master_tick, EVR_ACTION_DENIED_RATE_LIMIT, -1,
                               pre_hash, pre_hash);
                continue;
            }
        }

        /* 5. Authoritative execution + validation */
        int32_t status = exec_fn(exec_ctx, p);
        uint64_t post_hash = hash_fn(exec_ctx);
        if (status == 0) {
            if (rate) {
                rate->has_accepted = true;
                rate->last_accepted_tick = current_master_tick;
            }
            record_outcome(sched, p, current_master_tick, EVR_ACTION_ACCEPTED, status,
                           pre_hash, post_hash);
        } else {
            record_outcome(sched, p, current_master_tick, EVR_ACTION_DENIED_VALIDATION, status,
                           pre_hash, post_hash);
        }
    }

    return due_n;
}

static void fnv_mix_u64(uint64_t *h, uint64_t val, int bytes) {
    const uint64_t prime = UINT64_C(0x00000100000001b3);
    for (int i = 0; i < bytes; i++) {
        *h ^= (val >> (i * 8)) & 0xffu;
        *h *= prime;
    }
}

uint64_t evr_action_ledger_hash(const evr_action_scheduler_t *sched) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    if (!sched) return h;
    fnv_mix_u64(&h, sched->ledger_count, 4);
    for (uint32_t i = 0; i < sched->ledger_count; i++) {
        const evr_action_record_t *r = &sched->ledger[i];
        fnv_mix_u64(&h, r->proposal_id, 8);
        fnv_mix_u64(&h, r->actor_id, 4);
        fnv_mix_u64(&h, r->scheduled_master_tick, 8);
        fnv_mix_u64(&h, r->resolved_master_tick, 8);
        fnv_mix_u64(&h, r->command_type, 4);
        fnv_mix_u64(&h, (uint64_t)r->outcome, 4);
        fnv_mix_u64(&h, r->pre_state_hash, 8);
        fnv_mix_u64(&h, r->post_state_hash, 8);
        fnv_mix_u64(&h, r->rationale_hash, 8);
    }
    return h;
}
