#include "evr_engine/perception.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

evr_sensor_profile_t evr_sensor_default_profile(void) {
    evr_sensor_profile_t p;
    memset(&p, 0, sizeof(p));
    p.max_range = 20.0;
    p.fov_radians = 2.0 * M_PI;
    p.facing_x = 1.0;
    p.facing_y = 0.0;
    p.spatial_quantization = 0.0;
    p.min_detectable_speed = 0.0;
    p.max_observations = EVR_MAX_OBSERVATIONS;
    p.include_self = false;
    return p;
}

static bool profile_is_valid(const evr_sensor_profile_t *p) {
    if (!p) return false;
    if (!isfinite(p->max_range) || p->max_range < 0.0) return false;
    if (!isfinite(p->fov_radians) || p->fov_radians <= 0.0) return false;
    if (!isfinite(p->facing_x) || !isfinite(p->facing_y)) return false;
    if (!isfinite(p->spatial_quantization) || p->spatial_quantization < 0.0) return false;
    if (!isfinite(p->min_detectable_speed) || p->min_detectable_speed < 0.0) return false;
    return true;
}

static double quantize_coord(double v, double step) {
    if (step <= 0.0) return v;
    long long bucket = llround(v / step);
    double q = (double)bucket * step;
    return q == 0.0 ? 0.0 : q;
}

typedef struct {
    const evr_entity_t *entity;
    double dist_sq;
} perception_candidate_t;

static int cmp_candidates(const void *a, const void *b) {
    const perception_candidate_t *ca = (const perception_candidate_t *)a;
    const perception_candidate_t *cb = (const perception_candidate_t *)b;
    double diff = ca->dist_sq - cb->dist_sq;
    if (diff < -1e-12) return -1;
    if (diff > 1e-12) return 1;
    if (ca->entity->id < cb->entity->id) return -1;
    if (ca->entity->id > cb->entity->id) return 1;
    return 0;
}

bool evr_perceive_world(
    const evr_sim_world_t *world,
    uint32_t observer_id,
    const evr_sensor_profile_t *profile,
    evr_observation_t *out_obs
) {
    if (!world || !out_obs || !profile_is_valid(profile)) return false;

    const evr_entity_t *observer = NULL;
    for (uint32_t i = 0; i < world->count; i++) {
        if (world->entities[i].active && world->entities[i].id == observer_id) {
            observer = &world->entities[i];
            break;
        }
    }
    if (!observer) return false;

    /* Determine normalized 2D facing vector */
    double fx = profile->facing_x;
    double fy = profile->facing_y;
    double flen = sqrt(fx * fx + fy * fy);
    if (flen <= 1e-12) {
        double vlen = sqrt(observer->vel.x * observer->vel.x + observer->vel.y * observer->vel.y);
        if (vlen > 1e-12) {
            fx = observer->vel.x / vlen;
            fy = observer->vel.y / vlen;
        } else {
            fx = 1.0;
            fy = 0.0;
        }
    } else {
        fx /= flen;
        fy /= flen;
    }

    const bool check_fov = profile->fov_radians < (2.0 * M_PI - 1e-9);
    const double cos_half_fov = check_fov ? cos(profile->fov_radians * 0.5) : -1.0;
    const double max_range_sq = profile->max_range * profile->max_range + 1e-12;
    const double min_speed_sq = profile->min_detectable_speed * profile->min_detectable_speed;

    perception_candidate_t candidates[EVR_ECS_MAX_ENTITIES];
    uint32_t cand_n = 0;

    for (uint32_t i = 0; i < world->count; i++) {
        const evr_entity_t *e = &world->entities[i];
        if (!e->active) continue;
        if (!profile->include_self && e->id == observer_id) continue;

        double dx = e->pos.x - observer->pos.x;
        double dy = e->pos.y - observer->pos.y;
        double dz = e->pos.z - observer->pos.z;
        double dist_sq = dx * dx + dy * dy + dz * dz;
        if (dist_sq > max_range_sq) continue;

        /* Speed threshold strictly uses authoritative target velocity */
        if (profile->min_detectable_speed > 0.0) {
            double vel_sq = e->vel.x * e->vel.x + e->vel.y * e->vel.y + e->vel.z * e->vel.z;
            if (vel_sq + 1e-12 < min_speed_sq) continue;
        }

        /* 2D FOV cone check (inclusive boundary) */
        if (check_fov && dist_sq > 1e-24) {
            double d2 = sqrt(dx * dx + dy * dy);
            if (d2 > 1e-12) {
                double dot = (dx / d2) * fx + (dy / d2) * fy;
                if (dot + 1e-12 < cos_half_fov) continue;
            }
        }

        candidates[cand_n].entity = e;
        candidates[cand_n].dist_sq = dist_sq;
        cand_n++;
    }

    qsort(candidates, cand_n, sizeof(candidates[0]), cmp_candidates);

    uint32_t cap = profile->max_observations;
    if (cap == 0 || cap > EVR_MAX_OBSERVATIONS) cap = EVR_MAX_OBSERVATIONS;

    memset(out_obs, 0, sizeof(*out_obs));
    out_obs->observer_id = observer_id;
    out_obs->world_tick = world->tick;
    out_obs->world_state_hash = evr_sim_state_hash(world);
    out_obs->total_detected = cand_n;
    out_obs->count = cand_n < cap ? cand_n : cap;
    out_obs->truncated_count = cand_n > cap ? (cand_n - cap) : 0;

    for (uint32_t i = 0; i < out_obs->count; i++) {
        const evr_entity_t *e = candidates[i].entity;
        evr_observed_entity_t *dst = &out_obs->entities[i];
        dst->id = e->id;
        dst->pos.x = quantize_coord(e->pos.x, profile->spatial_quantization);
        dst->pos.y = quantize_coord(e->pos.y, profile->spatial_quantization);
        dst->pos.z = quantize_coord(e->pos.z, profile->spatial_quantization);
        dst->vel = e->vel;
        dst->distance = sqrt(candidates[i].dist_sq);
        memcpy(dst->tag, e->tag, sizeof(dst->tag));
    }

    return true;
}
