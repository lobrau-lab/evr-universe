#ifndef EVR_TEMPORAL_H
#define EVR_TEMPORAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EVR_TIME_SCALE_ONE_PPM   1000000u
#define EVR_MAX_SCALE_HISTORY    64u

typedef enum {
    EVR_CLOCK_PHYSICS     = 0,
    EVR_CLOCK_ENVIRONMENT = 1,
    EVR_CLOCK_PERCEPTION  = 2,
    EVR_CLOCK_AI          = 3,
    EVR_CLOCK_COUNT       = 4
} evr_clock_id_t;

/* Explicit spiral-of-death overflow policy (never silently drops time). */
typedef enum {
    EVR_OVERFLOW_DEFER            = 0, /* Carry excess budget forward into pending_budget_us */
    EVR_OVERFLOW_CLAMP_AND_RECORD = 1  /* Clamp excess budget and record exact clamped_budget_us */
} evr_overflow_policy_t;

typedef struct {
    uint32_t tick_divisor;   /* Subsystem fires on master tick T iff !paused && (T % tick_divisor == 0) */
    uint64_t ticks_executed; /* Total ticks this subsystem has executed */
    uint64_t skipped_ticks;  /* Scheduled ticks bypassed while this subsystem was paused */
    bool paused;             /* Explicit per-subsystem pause; does not affect other subsystems */
} evr_subsystem_clock_t;

typedef struct {
    uint64_t at_master_tick;
    uint32_t old_scale_ppm;
    uint32_t new_scale_ppm;
} evr_time_scale_event_t;

typedef struct {
    int64_t fixed_step_us;        /* Canonical master step in microseconds (e.g. 16667 for ~60 Hz) */
    uint32_t max_steps_per_call;  /* Cap per evr_temporal_advance call (e.g. 8) */
    evr_overflow_policy_t overflow_policy;
    uint32_t divisors[EVR_CLOCK_COUNT]; /* Integer divisors: e.g. {1, 6000, 2, 6} */
} evr_temporal_config_t;

typedef struct {
    uint64_t master_tick;
    int64_t fixed_step_us;
    int64_t simulated_time_us;
    int64_t pending_budget_us;
    int64_t total_clamped_us;
    uint32_t time_scale_ppm;      /* Rational scale: time_scale_ppm / 1_000_000 */
    uint32_t max_steps_per_call;
    evr_overflow_policy_t overflow_policy;
    evr_subsystem_clock_t clocks[EVR_CLOCK_COUNT];
    uint32_t scale_event_count;
    evr_time_scale_event_t scale_events[EVR_MAX_SCALE_HISTORY];
} evr_temporal_bank_t;

typedef struct {
    uint32_t master_ticks_executed;
    uint32_t subsystem_ticks[EVR_CLOCK_COUNT];
    uint32_t subsystem_skipped[EVR_CLOCK_COUNT];
    int64_t scaled_input_us;
    int64_t deferred_budget_us;
    int64_t clamped_budget_us;
} evr_temporal_step_report_t;

/* Canonical default config at 60 Hz: Physics=1, Env=6000 (0.01 Hz), Perception=2 (30 Hz), AI=6 (10 Hz). */
evr_temporal_config_t evr_temporal_default_config(void);

bool evr_temporal_init(evr_temporal_bank_t *bank, const evr_temporal_config_t *config);

/* Change time dilation scale (0 = dilated freeze, 1_000_000 = 1.0x, 2_000_000 = 2.0x).
 * Recorded in bank->scale_events for deterministic replay evidence. */
bool evr_temporal_set_time_scale_ppm(evr_temporal_bank_t *bank, uint32_t new_scale_ppm);

/* Pause or resume a single subsystem without affecting any other subsystem. */
bool evr_temporal_set_paused(evr_temporal_bank_t *bank, evr_clock_id_t clock_id, bool paused);

/* Advance the master timeline by wall_dt_us microseconds using integer arithmetic.
 * Dispatches subsystems in canonical order: PHYSICS -> ENVIRONMENT -> PERCEPTION -> AI. */
bool evr_temporal_advance(
    evr_temporal_bank_t *bank,
    int64_t wall_dt_us,
    evr_temporal_step_report_t *out_report
);

/* Execute exactly one canonical master tick directly (used by deterministic fixed-step callers). */
bool evr_temporal_step_master_tick(
    evr_temporal_bank_t *bank,
    bool fired[EVR_CLOCK_COUNT]
);

#ifdef __cplusplus
}
#endif

#endif /* EVR_TEMPORAL_H */
