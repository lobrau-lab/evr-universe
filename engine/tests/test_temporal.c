#include "evr_engine/temporal.h"

#include <assert.h>
#include <stdio.h>

static void test_integer_divisors_at_60hz(void) {
    evr_temporal_config_t cfg = evr_temporal_default_config();
    cfg.fixed_step_us = 10000; /* 10 ms clean step for exact math */
    cfg.max_steps_per_call = 10000;

    evr_temporal_bank_t bank;
    assert(evr_temporal_init(&bank, &cfg));

    evr_temporal_step_report_t rep;
    assert(evr_temporal_advance(&bank, 6000 * 10000LL, &rep));
    assert(rep.master_ticks_executed == 6000);
    assert(bank.master_tick == 6000);
    assert(bank.clocks[EVR_CLOCK_PHYSICS].ticks_executed == 6000);
    assert(bank.clocks[EVR_CLOCK_PERCEPTION].ticks_executed == 3000);
    assert(bank.clocks[EVR_CLOCK_AI].ticks_executed == 1000);
    assert(bank.clocks[EVR_CLOCK_ENVIRONMENT].ticks_executed == 1);
    assert(bank.simulated_time_us == 6000 * 10000LL);
}

static void test_time_dilation_and_replay_audit(void) {
    evr_temporal_config_t cfg = evr_temporal_default_config();
    cfg.fixed_step_us = 10000;
    cfg.max_steps_per_call = 100;

    evr_temporal_bank_t bank;
    assert(evr_temporal_init(&bank, &cfg));

    /* Half speed (0.5x): 60 ms wall -> 30 ms sim -> 3 master ticks */
    assert(evr_temporal_set_time_scale_ppm(&bank, 500000));
    evr_temporal_step_report_t rep;
    assert(evr_temporal_advance(&bank, 60000, &rep));
    assert(rep.scaled_input_us == 30000);
    assert(rep.master_ticks_executed == 3);
    assert(bank.clocks[EVR_CLOCK_PHYSICS].ticks_executed == 3);
    assert(bank.clocks[EVR_CLOCK_PERCEPTION].ticks_executed == 1); /* tick 2 */
    assert(bank.clocks[EVR_CLOCK_AI].ticks_executed == 0);

    /* Double speed (2.0x): 15 ms wall -> 30 ms sim -> 3 more master ticks (total 6) */
    assert(evr_temporal_set_time_scale_ppm(&bank, 2000000));
    assert(evr_temporal_advance(&bank, 15000, &rep));
    assert(rep.master_ticks_executed == 3);
    assert(bank.master_tick == 6);
    assert(bank.clocks[EVR_CLOCK_AI].ticks_executed == 1); /* tick 6 */

    /* Audit log recorded both scale transitions at exact master ticks */
    assert(bank.scale_event_count == 2);
    assert(bank.scale_events[0].at_master_tick == 0);
    assert(bank.scale_events[0].old_scale_ppm == 1000000);
    assert(bank.scale_events[0].new_scale_ppm == 500000);
    assert(bank.scale_events[1].at_master_tick == 3);
    assert(bank.scale_events[1].new_scale_ppm == 2000000);
}

static void test_pause_isolation_and_overflow_policies(void) {
    evr_temporal_config_t cfg = evr_temporal_default_config();
    cfg.fixed_step_us = 10000;
    cfg.max_steps_per_call = 4;
    cfg.overflow_policy = EVR_OVERFLOW_DEFER;

    evr_temporal_bank_t bank;
    assert(evr_temporal_init(&bank, &cfg));

    /* Pause AI only: physics & perception must keep running */
    assert(evr_temporal_set_paused(&bank, EVR_CLOCK_AI, true));

    /* 60 ms wall with max_steps_per_call=4 -> executes 4, defers 20 ms */
    evr_temporal_step_report_t rep;
    assert(evr_temporal_advance(&bank, 60000, &rep));
    assert(rep.master_ticks_executed == 4);
    assert(rep.deferred_budget_us == 20000);
    assert(rep.clamped_budget_us == 0);

    /* Next call with 0 wall_dt drains deferred 20 ms -> ticks 5 & 6; AI skipped at tick 6 */
    assert(evr_temporal_advance(&bank, 0, &rep));
    assert(rep.master_ticks_executed == 2);
    assert(bank.master_tick == 6);
    assert(bank.clocks[EVR_CLOCK_PHYSICS].ticks_executed == 6);
    assert(bank.clocks[EVR_CLOCK_PERCEPTION].ticks_executed == 3);
    assert(bank.clocks[EVR_CLOCK_AI].ticks_executed == 0);
    assert(bank.clocks[EVR_CLOCK_AI].skipped_ticks == 1);

    /* Explicit clamp-and-record policy never silently drops time */
    cfg.overflow_policy = EVR_OVERFLOW_CLAMP_AND_RECORD;
    assert(evr_temporal_init(&bank, &cfg));
    assert(evr_temporal_advance(&bank, 75000, &rep));
    assert(rep.master_ticks_executed == 4);
    assert(rep.clamped_budget_us == 30000);
    assert(bank.total_clamped_us == 30000);
    assert(bank.pending_budget_us == 5000);
}

int main(void) {
    test_integer_divisors_at_60hz();
    test_time_dilation_and_replay_audit();
    test_pause_isolation_and_overflow_policies();
    printf("EVR_TEMPORAL_C17_TESTS: ALL PASSED\n");
    return 0;
}
