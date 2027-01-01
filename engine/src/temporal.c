#include "evr_engine/temporal.h"

#include <string.h>

evr_temporal_config_t evr_temporal_default_config(void) {
    evr_temporal_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.fixed_step_us = 16667; /* ~60 Hz */
    cfg.max_steps_per_call = 8;
    cfg.overflow_policy = EVR_OVERFLOW_DEFER;
    cfg.divisors[EVR_CLOCK_PHYSICS] = 1;
    cfg.divisors[EVR_CLOCK_ENVIRONMENT] = 6000;
    cfg.divisors[EVR_CLOCK_PERCEPTION] = 2;
    cfg.divisors[EVR_CLOCK_AI] = 6;
    return cfg;
}

bool evr_temporal_init(evr_temporal_bank_t *bank, const evr_temporal_config_t *config) {
    if (!bank || !config) return false;
    if (config->fixed_step_us <= 0) return false;
    if (config->max_steps_per_call == 0) return false;
    for (int i = 0; i < EVR_CLOCK_COUNT; i++) {
        if (config->divisors[i] == 0) return false;
    }

    memset(bank, 0, sizeof(*bank));
    bank->fixed_step_us = config->fixed_step_us;
    bank->max_steps_per_call = config->max_steps_per_call;
    bank->overflow_policy = config->overflow_policy;
    bank->time_scale_ppm = EVR_TIME_SCALE_ONE_PPM;
    for (int i = 0; i < EVR_CLOCK_COUNT; i++) {
        bank->clocks[i].tick_divisor = config->divisors[i];
    }
    return true;
}

bool evr_temporal_set_time_scale_ppm(evr_temporal_bank_t *bank, uint32_t new_scale_ppm) {
    if (!bank) return false;
    uint32_t old_ppm = bank->time_scale_ppm;
    if (old_ppm == new_scale_ppm) return true;
    bank->time_scale_ppm = new_scale_ppm;
    if (bank->scale_event_count < EVR_MAX_SCALE_HISTORY) {
        evr_time_scale_event_t *ev = &bank->scale_events[bank->scale_event_count++];
        ev->at_master_tick = bank->master_tick;
        ev->old_scale_ppm = old_ppm;
        ev->new_scale_ppm = new_scale_ppm;
    }
    return true;
}

bool evr_temporal_set_paused(evr_temporal_bank_t *bank, evr_clock_id_t clock_id, bool paused) {
    if (!bank) return false;
    if ((int)clock_id < 0 || (int)clock_id >= EVR_CLOCK_COUNT) return false;
    bank->clocks[clock_id].paused = paused;
    return true;
}

bool evr_temporal_step_master_tick(
    evr_temporal_bank_t *bank,
    bool fired[EVR_CLOCK_COUNT]
) {
    if (!bank) return false;
    bank->master_tick++;
    bank->simulated_time_us += bank->fixed_step_us;

    /* Canonical dispatch order: PHYSICS -> ENVIRONMENT -> PERCEPTION -> AI */
    for (int i = 0; i < EVR_CLOCK_COUNT; i++) {
        evr_subsystem_clock_t *c = &bank->clocks[i];
        bool due = (bank->master_tick % c->tick_divisor) == 0;
        if (due) {
            if (c->paused) {
                c->skipped_ticks++;
                if (fired) fired[i] = false;
            } else {
                c->ticks_executed++;
                if (fired) fired[i] = true;
            }
        } else {
            if (fired) fired[i] = false;
        }
    }
    return true;
}

bool evr_temporal_advance(
    evr_temporal_bank_t *bank,
    int64_t wall_dt_us,
    evr_temporal_step_report_t *out_report
) {
    if (!bank || wall_dt_us < 0) return false;

    evr_temporal_step_report_t rep;
    memset(&rep, 0, sizeof(rep));

    /* Exact integer rational scaling: (wall_dt_us * time_scale_ppm) / 1_000_000 */
    __int128 prod = (__int128)wall_dt_us * (__int128)bank->time_scale_ppm;
    int64_t scaled_us = (int64_t)(prod / (__int128)EVR_TIME_SCALE_ONE_PPM);
    rep.scaled_input_us = scaled_us;

    bank->pending_budget_us += scaled_us;

    uint32_t steps = 0;
    while (bank->pending_budget_us >= bank->fixed_step_us && steps < bank->max_steps_per_call) {
        bool fired[EVR_CLOCK_COUNT];
        evr_temporal_step_master_tick(bank, fired);
        bank->pending_budget_us -= bank->fixed_step_us;
        steps++;

        for (int i = 0; i < EVR_CLOCK_COUNT; i++) {
            if (fired[i]) {
                rep.subsystem_ticks[i]++;
            } else if ((bank->master_tick % bank->clocks[i].tick_divisor) == 0 &&
                       bank->clocks[i].paused) {
                rep.subsystem_skipped[i]++;
            }
        }
    }
    rep.master_ticks_executed = steps;

    if (bank->pending_budget_us >= bank->fixed_step_us) {
        if (bank->overflow_policy == EVR_OVERFLOW_DEFER) {
            rep.deferred_budget_us = bank->pending_budget_us;
        } else {
            /* EVR_OVERFLOW_CLAMP_AND_RECORD: keep sub-step remainder, explicitly record clamped surplus */
            int64_t remainder = bank->pending_budget_us % bank->fixed_step_us;
            int64_t clamped = bank->pending_budget_us - remainder;
            bank->pending_budget_us = remainder;
            bank->total_clamped_us += clamped;
            rep.clamped_budget_us = clamped;
        }
    }

    if (out_report) *out_report = rep;
    return true;
}
