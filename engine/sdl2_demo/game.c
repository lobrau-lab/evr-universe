#include "engine.h"

static texture_t* tex_player;
static texture_t* tex_enemy;
static texture_t* tex_bullet;

static texture_t* make_solid(int w, int h, color c) {
    SDL_Surface* s = SDL_CreateRGBSurfaceWithFormat(0, w, h, 32, SDL_PIXELFORMAT_RGBA32);
    SDL_FillRect(s, NULL, SDL_MapRGBA(s->format, c.r, c.g, c.b, c.a));
    return asset_texture_from_surface(s);
}

typedef struct {
    entity_t player;
    int      score;
    int      wave;
    float    spawn_timer;
    bool     game_over;
} game_state_t;
static game_state_t gs;

static entity_t spawn_player(vec2 p) {
    entity_t e = entity_create(C_TRANSFORM|C_VELOCITY|C_SPRITE|C_COLLIDER|C_HEALTH|C_PLAYER);
    g_world.pos[e] = p;
    g_world.sprite_tex[e] = tex_player;
    g_world.scale[e] = 1.0f;
    g_world.collider_half[e] = V2(18, 18);
    g_world.hp[e] = g_world.max_hp[e] = 100;
    return e;
}

static entity_t spawn_enemy(vec2 p) {
    entity_t e = entity_create(C_TRANSFORM|C_VELOCITY|C_SPRITE|C_COLLIDER|C_HEALTH|C_ENEMY|C_AI);
    g_world.pos[e] = p;
    g_world.sprite_tex[e] = tex_enemy;
    g_world.scale[e] = 1.0f;
    g_world.collider_half[e] = V2(18, 18);
    g_world.hp[e] = g_world.max_hp[e] = 30;
    g_world.ai_target[e] = gs.player;
    return e;
}

static entity_t spawn_bullet(vec2 p, vec2 dir) {
    entity_t e = entity_create(C_TRANSFORM|C_VELOCITY|C_SPRITE|C_COLLIDER|C_LIFETIME|C_BULLET);
    g_world.pos[e] = p;
    g_world.vel[e] = v2_mul(v2_norm(dir), 700.0f);
    g_world.sprite_tex[e] = tex_bullet;
    g_world.scale[e] = 1.0f;
    g_world.collider_half[e] = V2(5, 5);
    g_world.lifetime[e] = 1.5f;
    g_world.bullet_damage[e] = 15.0f;
    return e;
}

static vec2 random_edge(void) {
    int side = rand() % 4;
    float W = g_camera.viewport.x * 0.7f, H = g_camera.viewport.y * 0.7f;
    vec2 c = g_camera.pos;
    if (side == 0) return V2(c.x - W, c.y + (float)(rand()%1000)/1000.0f*H*2 - H);
    if (side == 1) return V2(c.x + W, c.y + (float)(rand()%1000)/1000.0f*H*2 - H);
    if (side == 2) return V2(c.x + (float)(rand()%1000)/1000.0f*W*2 - W, c.y - H);
    return V2(c.x + (float)(rand()%1000)/1000.0f*W*2 - W, c.y + H);
}

void game_init(void) {
    memset(&gs, 0, sizeof(gs));
    entity_clear_all();
    tex_player = make_solid(40, 40, COLOR(80, 160, 255, 255));
    tex_enemy  = make_solid(40, 40, COLOR(255, 90, 90, 255));
    tex_bullet = make_solid(10, 10, COLOR(255, 230, 100, 255));
    g_camera.pos = V2(0, 0);
    g_camera.zoom = 1.0f;
    gs.player = spawn_player(V2(0, 0));
    gs.wave = 1;
    gs.spawn_timer = 0.5f;
}

static void on_collision(entity_t a, entity_t b) {
    bool a_bullet = entity_has(a, C_BULLET), b_bullet = entity_has(b, C_BULLET);
    bool a_enemy  = entity_has(a, C_ENEMY),  b_enemy  = entity_has(b, C_ENEMY);
    bool a_player = entity_has(a, C_PLAYER), b_player = entity_has(b, C_PLAYER);

    if ((a_bullet && b_enemy) || (b_bullet && a_enemy)) {
        entity_t bl = a_bullet ? a : b;
        entity_t en = a_enemy ? a : b;
        g_world.hp[en] -= g_world.bullet_damage[bl];
        particles_burst(g_world.pos[en], 8, COLOR(255,200,80,255), 200, 0.4f);
        entity_destroy(bl);
        if (g_world.hp[en] <= 0) {
            particles_burst(g_world.pos[en], 20, COLOR(255,90,90,255), 300, 0.6f);
            entity_destroy(en);
            gs.score += 10;
        }
    }
    if ((a_enemy && b_player) || (b_enemy && a_player)) {
        entity_t en = a_enemy ? a : b;
        entity_t pl = a_player ? a : b;
        if (g_world.hp[pl] > 0 && g_world.hp[en] > 0) {
            g_world.hp[pl] -= 20;
            particles_burst(g_world.pos[pl], 12, COLOR(255,140,140,255), 250, 0.5f);
            entity_destroy(en);
            camera_shake(0.5f, 0.2f);
            if (g_world.hp[pl] <= 0) {
                particles_burst(g_world.pos[pl], 40, COLOR(100,160,255,255), 400, 0.8f);
                entity_destroy(pl);
                gs.game_over = true;
                camera_shake(1.0f, 0.5f);
            }
        }
    }
}

void game_update(float dt) {
    if (input_key_down(SDL_SCANCODE_ESCAPE)) engine_quit();
    if (gs.game_over) {
        if (input_key_down(SDL_SCANCODE_R)) { game_shutdown(); game_init(); }
        return;
    }

    entity_t p = gs.player;
    if (entity_alive(p)) {
        vec2 mv = V2(0, 0);
        if (input_key(SDL_SCANCODE_W) || input_key(SDL_SCANCODE_UP))    mv.y -= 1;
        if (input_key(SDL_SCANCODE_S) || input_key(SDL_SCANCODE_DOWN))  mv.y += 1;
        if (input_key(SDL_SCANCODE_A) || input_key(SDL_SCANCODE_LEFT))  mv.x -= 1;
        if (input_key(SDL_SCANCODE_D) || input_key(SDL_SCANCODE_RIGHT)) mv.x += 1;
        mv.x += g_input.pad_lx;
        mv.y += g_input.pad_ly;

        g_world.vel[p] = v2_mul(v2_norm(mv), 320.0f);
        vec2 aim = v2_sub(input_mouse_world(), g_world.pos[p]);
        g_world.rot[p] = atan2f(aim.y, aim.x);

        g_world.player_cooldown[p] -= dt;
        if ((input_mouse(SDL_BUTTON_LEFT) || input_key(SDL_SCANCODE_SPACE)) && g_world.player_cooldown[p] <= 0) {
            vec2 dir = v2_norm(aim);
            if (v2_len(dir) < 0.1f) dir = V2(1, 0);
            spawn_bullet(v2_add(g_world.pos[p], v2_mul(dir, 30)), dir);
            g_world.player_cooldown[p] = 0.15f;
            camera_shake(0.15f, 0.05f);
        }
        g_camera.pos = v2_add(g_camera.pos, v2_mul(v2_sub(g_world.pos[p], g_camera.pos), 5.0f * dt));
    }

    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!entity_alive(i) || !(g_world.mask[i] & C_AI)) continue;
        if (entity_alive(gs.player)) {
            vec2 dir = v2_norm(v2_sub(g_world.pos[gs.player], g_world.pos[i]));
            g_world.vel[i] = v2_mul(dir, 110.0f + (float)gs.wave * 15.0f);
            g_world.rot[i] = atan2f(dir.y, dir.x);
        } else {
            g_world.vel[i] = V2(0, 0);
        }
    }

    gs.spawn_timer -= dt;
    if (gs.spawn_timer <= 0) {
        int n = 1 + gs.wave / 2;
        for (int i = 0; i < n; i++) spawn_enemy(random_edge());
        gs.spawn_timer = 2.5f / (1.0f + (float)gs.wave * 0.15f);
        gs.wave++;
    }

    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!entity_alive(i) || !(g_world.mask[i] & C_LIFETIME) || (g_world.mask[i] & C_PARTICLE)) continue;
        g_world.lifetime[i] -= dt;
        if (g_world.lifetime[i] <= 0) entity_destroy(i);
    }

    physics_update(dt);
    physics_resolve_collisions(on_collision);
    particles_update(dt);
}

void game_render(void) {
    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!entity_alive(i) || !(g_world.mask[i] & C_SPRITE)) continue;
        texture_t* tex = g_world.sprite_tex[i];
        vec2 pos = g_world.pos[i];
        float sc = g_world.scale[i];
        if (tex) {
            rect* src = (g_world.sprite_src[i].w > 0) ? &g_world.sprite_src[i] : NULL;
            renderer_draw_sprite(tex, pos, V2(sc, sc), g_world.rot[i], src, g_world.sprite_tint[i], g_world.sprite_flip[i]);
        } else {
            float s = sc * 2.0f;
            renderer_draw_rect(RECT(pos.x - s, pos.y - s, s*2, s*2), g_world.sprite_tint[i]);
        }
    }

    /* Screen-space HUD (fixed: direct screen coords, not world_to_screen) */
    char title[128];
    snprintf(title, sizeof(title), "EVR SDL2 Arena Shooter | SCORE: %d | WAVE: %d", gs.score, gs.wave);
    SDL_SetWindowTitle(g_window, title);

    if (entity_alive(gs.player)) {
        float hp = clampf(g_world.hp[gs.player], 0, g_world.max_hp[gs.player]);
        rect bar = RECT(g_camera.viewport.x - 260, 20, 240, 24);
        renderer_draw_screen_rect(bar, COLOR(60, 20, 20, 255));
        renderer_draw_screen_rect(RECT(bar.x, bar.y, bar.w * (hp / g_world.max_hp[gs.player]), bar.h), COLOR(220, 60, 60, 255));
        renderer_draw_screen_rect_outline(bar, COLOR(255, 255, 255, 255), 2);
    }

    if (gs.game_over) {
        vec2 c = V2(g_camera.viewport.x * 0.5f, g_camera.viewport.y * 0.5f);
        renderer_draw_screen_rect(RECT(0, 0, g_camera.viewport.x, g_camera.viewport.y), COLOR(0, 0, 0, 180));
        ui_result_t r = ui_button(RECT(c.x - 110, c.y + 60, 220, 60), "RESTART");
        if (r.clicked) { game_shutdown(); game_init(); }
    }
}

void game_shutdown(void) {
    if (tex_player) { SDL_DestroyTexture(tex_player->tex); free(tex_player); tex_player = NULL; }
    if (tex_enemy)  { SDL_DestroyTexture(tex_enemy->tex);  free(tex_enemy);  tex_enemy = NULL; }
    if (tex_bullet) { SDL_DestroyTexture(tex_bullet->tex); free(tex_bullet); tex_bullet = NULL; }
}
