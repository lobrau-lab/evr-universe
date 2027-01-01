#ifndef SDL2_DEMO_ENGINE_H
#define SDL2_DEMO_ENGINE_H

#include <SDL2/SDL.h>
#ifdef EVR_HAS_SDL_IMAGE
#include <SDL2/SDL_image.h>
#endif
#ifdef EVR_HAS_SDL_MIXER
#include <SDL2/SDL_mixer.h>
#endif
#ifdef EVR_HAS_SDL_TTF
#include <SDL2/SDL_ttf.h>
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================
 *  MATH
 * ============================================================ */
typedef struct { float x, y; } vec2;
typedef struct { float x, y, w, h; } rect;
typedef struct { uint8_t r, g, b, a; } color;

#define V2(x,y)          ((vec2){(x),(y)})
#define RECT(x,y,w,h)    ((rect){(x),(y),(w),(h)})
#define COLOR(r,g,b,a)   ((color){(r),(g),(b),(a)})

static inline vec2  v2_add(vec2 a, vec2 b) { return V2(a.x+b.x, a.y+b.y); }
static inline vec2  v2_sub(vec2 a, vec2 b) { return V2(a.x-b.x, a.y-b.y); }
static inline vec2  v2_mul(vec2 a, float s) { return V2(a.x*s, a.y*s); }
static inline float v2_len(vec2 a) { return sqrtf(a.x*a.x + a.y*a.y); }
static inline float v2_dist(vec2 a, vec2 b) { return v2_len(v2_sub(a,b)); }
static inline vec2  v2_norm(vec2 a) { float l = v2_len(a); return l > 1e-4f ? v2_mul(a, 1.0f/l) : V2(0,0); }
static inline float v2_dot(vec2 a, vec2 b) { return a.x*b.x + a.y*b.y; }
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline float lerpf(float a, float b, float t) { return a + (b-a)*t; }
static inline bool  rect_overlap(rect a, rect b) {
    return a.x < b.x+b.w && a.x+a.w > b.x && a.y < b.y+b.h && a.y+a.h > b.y;
}

/* ============================================================
 *  ENGINE CORE (renamed from POSIX time_t -> engine_time_t)
 * ============================================================ */
typedef struct { float dt, time; uint64_t frame; } engine_time_t;
extern engine_time_t g_time;
extern SDL_Renderer* g_renderer;
extern SDL_Window*   g_window;

bool engine_init(const char* title, int w, int h, bool vsync);
void engine_shutdown(void);
bool engine_running(void);
void engine_begin_frame(void);
void engine_end_frame(void);
void engine_quit(void);

/* ============================================================
 *  RENDERER
 * ============================================================ */
typedef struct { SDL_Texture* tex; int w, h; } texture_t;
typedef struct {
    vec2  pos; float zoom; float rot;
    vec2  viewport; float shake, shake_t;
} camera_t;
extern camera_t g_camera;
extern color    g_clear_color;

void renderer_begin(void);
void renderer_end(void);
void renderer_draw_sprite(texture_t* tex, vec2 pos, vec2 scale, float rot,
                          rect* src, color tint, bool flip_x);
void renderer_draw_rect(rect r, color c);
void renderer_draw_screen_rect(rect r, color c);
void renderer_draw_screen_rect_outline(rect r, color c, float thickness);
void renderer_draw_line(vec2 a, vec2 b, color c);
void renderer_draw_text(const char* text, vec2 pos, float size, color c);
vec2 renderer_text_size(const char* text, float size);
vec2 world_to_screen(vec2 w);
vec2 screen_to_world(vec2 s);
void camera_shake(float amount, float duration);

/* ============================================================
 *  INPUT
 * ============================================================ */
typedef struct {
    bool keys[SDL_NUM_SCANCODES];
    bool keys_pressed[SDL_NUM_SCANCODES];
    bool keys_released[SDL_NUM_SCANCODES];
    bool mouse[3], mouse_pressed[3], mouse_released[3];
    vec2 mouse_pos, mouse_delta;
    float mouse_wheel;
    vec2 mouse_world;
    float pad_lx, pad_ly, pad_rx, pad_ry;
    bool pad_a, pad_b, pad_x, pad_y, pad_start;
} input_t;
extern input_t g_input;

bool input_key(int sc);
bool input_key_down(int sc);
bool input_key_up(int sc);
bool input_mouse(int b);
bool input_mouse_down(int b);
vec2 input_mouse_screen(void);
vec2 input_mouse_world(void);

/* ============================================================
 *  ASSETS
 * ============================================================ */
texture_t* asset_texture_from_surface(SDL_Surface* s);
#ifdef EVR_HAS_SDL_IMAGE
texture_t* asset_texture(const char* path);
#endif
#ifdef EVR_HAS_SDL_MIXER
Mix_Chunk* asset_sound(const char* path);
void audio_play(Mix_Chunk* chunk, float volume, int loops);
void audio_play_music(const char* path, float volume);
void audio_stop_music(void);
#endif
void assets_clear(void);

/* ============================================================
 *  ECS
 * ============================================================ */
#define MAX_ENTITIES 4096
typedef uint32_t entity_t;
#define ENTITY_NULL 0u

typedef enum {
    C_TRANSFORM = 1<<0, C_VELOCITY = 1<<1, C_SPRITE   = 1<<2,
    C_COLLIDER  = 1<<3, C_HEALTH   = 1<<4, C_LIFETIME = 1<<5,
    C_ANIM      = 1<<6, C_PLAYER   = 1<<7, C_ENEMY    = 1<<8,
    C_BULLET    = 1<<9, C_PARTICLE = 1<<10, C_AI      = 1<<11,
} comp_mask;

typedef struct {
    uint32_t mask[MAX_ENTITIES];
    bool     alive[MAX_ENTITIES];
    uint32_t count;

    vec2  pos[MAX_ENTITIES], vel[MAX_ENTITIES];
    float rot[MAX_ENTITIES], scale[MAX_ENTITIES];

    texture_t* sprite_tex[MAX_ENTITIES];
    rect       sprite_src[MAX_ENTITIES];
    color      sprite_tint[MAX_ENTITIES];
    bool       sprite_flip[MAX_ENTITIES];

    vec2 collider_half[MAX_ENTITIES], collider_offset[MAX_ENTITIES];
    float hp[MAX_ENTITIES], max_hp[MAX_ENTITIES];
    float lifetime[MAX_ENTITIES];

    int   anim_frame[MAX_ENTITIES], anim_frames[MAX_ENTITIES], anim_cols[MAX_ENTITIES];
    float anim_timer[MAX_ENTITIES], anim_speed[MAX_ENTITIES];

    float  ai_timer[MAX_ENTITIES];
    entity_t ai_target[MAX_ENTITIES];

    float player_cooldown[MAX_ENTITIES];
    float bullet_damage[MAX_ENTITIES];
} world_t;
extern world_t g_world;

entity_t entity_create(uint32_t mask);
void     entity_destroy(entity_t e);
void     entity_clear_all(void);
bool     entity_alive(entity_t e);
bool     entity_has(entity_t e, uint32_t mask);
rect     entity_get_rect(entity_t e);

/* ============================================================
 *  PHYSICS / PARTICLES / UI / SCENE
 * ============================================================ */
typedef void (*collision_cb)(entity_t a, entity_t b);
void physics_update(float dt);
void physics_resolve_collisions(collision_cb cb);

void particles_burst(vec2 pos, int count, color c, float speed, float life);
void particles_update(float dt);

typedef struct { bool hovered, clicked, held; } ui_result_t;
ui_result_t ui_button(rect r, const char* label);
void ui_label(vec2 pos, const char* text, float size, color c);

typedef struct scene_t {
    void (*init)(void);
    void (*update)(float dt);
    void (*render)(void);
    void (*shutdown)(void);
} scene_t;
void scene_set(scene_t* s);
scene_t* scene_current(void);

/* ============================================================
 *  GAME HOOKS
 * ============================================================ */
void game_init(void);
void game_update(float dt);
void game_render(void);
void game_shutdown(void);

#endif
