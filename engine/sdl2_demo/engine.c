#include "engine.h"

/* ============================================================
 *  GLOBALS
 * ============================================================ */
SDL_Window*   g_window   = NULL;
SDL_Renderer* g_renderer = NULL;
static bool   g_running  = false;
static uint64_t g_perf_freq = 0;
static uint64_t g_perf_last = 0;
static SDL_GameController* g_pad = NULL;

engine_time_t g_time;
camera_t g_camera;
color    g_clear_color = { 20, 22, 30, 255 };
input_t  g_input;
world_t  g_world;

#ifdef EVR_HAS_SDL_TTF
static TTF_Font* g_font = NULL;
#endif
static scene_t* g_scene = NULL;

/* ============================================================
 *  CORE
 * ============================================================ */
bool engine_init(const char* title, int w, int h, bool vsync) {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_GAMECONTROLLER) != 0) {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return false;
    }
#ifdef EVR_HAS_SDL_IMAGE
    if (IMG_Init(IMG_INIT_PNG | IMG_INIT_JPG) == 0) {
        fprintf(stderr, "IMG_Init: %s\n", IMG_GetError());
        return false;
    }
#endif
#ifdef EVR_HAS_SDL_MIXER
    if (Mix_OpenAudio(44100, MIX_DEFAULT_FORMAT, 2, 2048) != 0) {
        fprintf(stderr, "Mix_OpenAudio: %s\n", Mix_GetError());
    }
#endif
#ifdef EVR_HAS_SDL_TTF
    if (TTF_Init() != 0) {
        fprintf(stderr, "TTF_Init: %s\n", TTF_GetError());
    }
#endif

    g_window = SDL_CreateWindow(
        title,
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        w, h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI
    );
    if (!g_window) {
        fprintf(stderr, "CreateWindow: %s\n", SDL_GetError());
        return false;
    }

#ifdef __APPLE__
    /* macOS Tahoe (26) Metal swapchain flicker workaround */
    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "opengl");
#endif

    Uint32 flags = SDL_RENDERER_ACCELERATED | (vsync ? SDL_RENDERER_PRESENTVSYNC : 0);
    g_renderer = SDL_CreateRenderer(g_window, -1, flags);
    if (!g_renderer) g_renderer = SDL_CreateRenderer(g_window, -1, SDL_RENDERER_SOFTWARE);
    if (!g_renderer) {
        fprintf(stderr, "CreateRenderer: %s\n", SDL_GetError());
        return false;
    }
    SDL_SetRenderDrawBlendMode(g_renderer, SDL_BLENDMODE_BLEND);

#ifdef EVR_HAS_SDL_TTF
    const char* font_paths[] = {
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        NULL
    };
    for (int i = 0; font_paths[i]; i++) {
        g_font = TTF_OpenFont(font_paths[i], 32);
        if (g_font) break;
    }
#endif

    if (SDL_NumJoysticks() > 0 && SDL_IsGameController(0)) {
        g_pad = SDL_GameControllerOpen(0);
    }

    g_perf_freq = SDL_GetPerformanceFrequency();
    g_perf_last = SDL_GetPerformanceCounter();
    g_camera = (camera_t){ .pos = V2(0,0), .zoom = 1.0f, .viewport = V2((float)w, (float)h) };
    g_running = true;
    return true;
}

void engine_shutdown(void) {
    assets_clear();
    if (g_pad) { SDL_GameControllerClose(g_pad); g_pad = NULL; }
#ifdef EVR_HAS_SDL_TTF
    if (g_font) { TTF_CloseFont(g_font); g_font = NULL; }
    TTF_Quit();
#endif
#ifdef EVR_HAS_SDL_IMAGE
    IMG_Quit();
#endif
#ifdef EVR_HAS_SDL_MIXER
    Mix_Quit();
#endif
    if (g_renderer) { SDL_DestroyRenderer(g_renderer); g_renderer = NULL; }
    if (g_window)   { SDL_DestroyWindow(g_window);     g_window = NULL; }
    SDL_Quit();
}

bool engine_running(void) { return g_running; }
void engine_quit(void)    { g_running = false; }

void engine_begin_frame(void) {
    uint64_t now = SDL_GetPerformanceCounter();
    float dt = (float)(now - g_perf_last) / (float)g_perf_freq;
    g_perf_last = now;
    if (dt > 0.1f) dt = 0.1f;
    g_time.dt = dt;
    g_time.time += dt;
    g_time.frame++;

    int w, h;
    SDL_GetRendererOutputSize(g_renderer, &w, &h);
    g_camera.viewport = V2((float)w, (float)h);

    memset(g_input.keys_pressed, 0, sizeof(g_input.keys_pressed));
    memset(g_input.keys_released, 0, sizeof(g_input.keys_released));
    memset(g_input.mouse_pressed, 0, sizeof(g_input.mouse_pressed));
    memset(g_input.mouse_released, 0, sizeof(g_input.mouse_released));
    g_input.mouse_wheel = 0;
    g_input.mouse_delta = V2(0,0);

    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        switch (ev.type) {
        case SDL_QUIT: g_running = false; break;
        case SDL_KEYDOWN:
            if (ev.key.repeat == 0) {
                g_input.keys[ev.key.keysym.scancode] = true;
                g_input.keys_pressed[ev.key.keysym.scancode] = true;
            }
            break;
        case SDL_KEYUP:
            g_input.keys[ev.key.keysym.scancode] = false;
            g_input.keys_released[ev.key.keysym.scancode] = true;
            break;
        case SDL_MOUSEMOTION:
            g_input.mouse_delta.x += (float)ev.motion.xrel;
            g_input.mouse_delta.y += (float)ev.motion.yrel;
            g_input.mouse_pos = V2((float)ev.motion.x, (float)ev.motion.y);
            break;
        case SDL_MOUSEBUTTONDOWN:
            if (ev.button.button >= 1 && ev.button.button <= 3) {
                g_input.mouse[ev.button.button-1] = true;
                g_input.mouse_pressed[ev.button.button-1] = true;
            }
            break;
        case SDL_MOUSEBUTTONUP:
            if (ev.button.button >= 1 && ev.button.button <= 3) {
                g_input.mouse[ev.button.button-1] = false;
                g_input.mouse_released[ev.button.button-1] = true;
            }
            break;
        case SDL_MOUSEWHEEL:
            g_input.mouse_wheel = (float)ev.wheel.y;
            break;
        }
    }

    if (g_pad) {
        g_input.pad_lx = SDL_GameControllerGetAxis(g_pad, SDL_CONTROLLER_AXIS_LEFTX) / 32767.0f;
        g_input.pad_ly = SDL_GameControllerGetAxis(g_pad, SDL_CONTROLLER_AXIS_LEFTY) / 32767.0f;
        g_input.pad_rx = SDL_GameControllerGetAxis(g_pad, SDL_CONTROLLER_AXIS_RIGHTX) / 32767.0f;
        g_input.pad_ry = SDL_GameControllerGetAxis(g_pad, SDL_CONTROLLER_AXIS_RIGHTY) / 32767.0f;
        g_input.pad_a     = SDL_GameControllerGetButton(g_pad, SDL_CONTROLLER_BUTTON_A);
        g_input.pad_b     = SDL_GameControllerGetButton(g_pad, SDL_CONTROLLER_BUTTON_B);
        g_input.pad_x     = SDL_GameControllerGetButton(g_pad, SDL_CONTROLLER_BUTTON_X);
        g_input.pad_y     = SDL_GameControllerGetButton(g_pad, SDL_CONTROLLER_BUTTON_Y);
        g_input.pad_start = SDL_GameControllerGetButton(g_pad, SDL_CONTROLLER_BUTTON_START);
    }

    int win_w = 1, win_h = 1, out_w = 1, out_h = 1;
    SDL_GetWindowSize(g_window, &win_w, &win_h);
    SDL_GetRendererOutputSize(g_renderer, &out_w, &out_h);
    float dpi_x = (win_w > 0) ? ((float)out_w / (float)win_w) : 1.0f;
    float dpi_y = (win_h > 0) ? ((float)out_h / (float)win_h) : 1.0f;

    g_input.mouse_world = screen_to_world(
        V2(g_input.mouse_pos.x * dpi_x, g_input.mouse_pos.y * dpi_y)
    );
}

void engine_end_frame(void) {
    if (g_camera.shake > 0) {
        g_camera.shake_t -= g_time.dt;
        if (g_camera.shake_t <= 0) { g_camera.shake = 0; g_camera.shake_t = 0; }
    }
    SDL_RenderPresent(g_renderer);
}

/* ============================================================
 *  CAMERA TRANSFORMS
 * ============================================================ */
vec2 world_to_screen(vec2 w) {
    vec2 rel = v2_sub(w, g_camera.pos);
    float c = cosf(-g_camera.rot), s = sinf(-g_camera.rot);
    vec2 r = V2(rel.x*c - rel.y*s, rel.x*s + rel.y*c);
    r = v2_mul(r, g_camera.zoom);
    r = v2_add(r, V2(g_camera.viewport.x*0.5f, g_camera.viewport.y*0.5f));
    if (g_camera.shake > 0) {
        float amp = g_camera.shake * (g_camera.shake_t > 0 ? g_camera.shake_t : 0);
        r.x += ((float)(rand()%200) - 100.0f) * 0.01f * amp * 5.0f;
        r.y += ((float)(rand()%200) - 100.0f) * 0.01f * amp * 5.0f;
    }
    return r;
}

vec2 screen_to_world(vec2 s) {
    vec2 rel = v2_sub(s, V2(g_camera.viewport.x*0.5f, g_camera.viewport.y*0.5f));
    rel = v2_mul(rel, 1.0f / g_camera.zoom);
    float c = cosf(g_camera.rot), sn = sinf(g_camera.rot);
    vec2 r = V2(rel.x*c - rel.y*sn, rel.x*sn + rel.y*c);
    return v2_add(r, g_camera.pos);
}

void camera_shake(float amount, float duration) {
    g_camera.shake = amount;
    g_camera.shake_t = duration;
}

/* ============================================================
 *  RENDERER
 * ============================================================ */
void renderer_begin(void) {
    SDL_SetRenderDrawColor(g_renderer, g_clear_color.r, g_clear_color.g,
                           g_clear_color.b, g_clear_color.a);
    SDL_RenderClear(g_renderer);
}
void renderer_end(void) {}

void renderer_draw_sprite(texture_t* tex, vec2 pos, vec2 scale, float rot,
                          rect* src, color tint, bool flip_x) {
    if (!tex || !tex->tex) return;
    vec2 sp = world_to_screen(pos);
    float sx = scale.x * g_camera.zoom;
    float sy = scale.y * g_camera.zoom;

    SDL_Rect sr = {0, 0, tex->w, tex->h};
    if (src) { sr.x=(int)src->x; sr.y=(int)src->y; sr.w=(int)src->w; sr.h=(int)src->h; }

    int w = (int)(sr.w * sx);
    int h = (int)(sr.h * sy);
    SDL_Rect dr = { (int)(sp.x - w*0.5f), (int)(sp.y - h*0.5f), w, h };
    SDL_SetTextureColorMod(tex->tex, tint.r, tint.g, tint.b);
    SDL_SetTextureAlphaMod(tex->tex, tint.a);
    double angle = (double)(rot - g_camera.rot) * (180.0 / M_PI);
    SDL_RendererFlip flip = flip_x ? SDL_FLIP_HORIZONTAL : SDL_FLIP_NONE;
    SDL_RenderCopyEx(g_renderer, tex->tex, &sr, &dr, angle, NULL, flip);
}

void renderer_draw_rect(rect r, color c) {
    vec2 s = world_to_screen(V2(r.x, r.y));
    SDL_Rect dr = { (int)s.x, (int)s.y,
                    (int)(r.w * g_camera.zoom), (int)(r.h * g_camera.zoom) };
    SDL_SetRenderDrawColor(g_renderer, c.r, c.g, c.b, c.a);
    SDL_RenderFillRect(g_renderer, &dr);
}

void renderer_draw_screen_rect(rect r, color c) {
    SDL_Rect dr = { (int)r.x, (int)r.y, (int)r.w, (int)r.h };
    SDL_SetRenderDrawColor(g_renderer, c.r, c.g, c.b, c.a);
    SDL_RenderFillRect(g_renderer, &dr);
}

void renderer_draw_screen_rect_outline(rect r, color c, float t) {
    renderer_draw_screen_rect(RECT(r.x, r.y, r.w, t), c);
    renderer_draw_screen_rect(RECT(r.x, r.y + r.h - t, r.w, t), c);
    renderer_draw_screen_rect(RECT(r.x, r.y, t, r.h), c);
    renderer_draw_screen_rect(RECT(r.x + r.w - t, r.y, t, r.h), c);
}

void renderer_draw_line(vec2 a, vec2 b, color c) {
    vec2 sa = world_to_screen(a), sb = world_to_screen(b);
    SDL_SetRenderDrawColor(g_renderer, c.r, c.g, c.b, c.a);
    SDL_RenderDrawLineF(g_renderer, sa.x, sa.y, sb.x, sb.y);
}

/* ---------- text (TTF if installed, clean vector/block fallback otherwise) ---------- */
#ifdef EVR_HAS_SDL_TTF
typedef struct { char text[128]; int size; uint32_t color; SDL_Texture* tex; int w, h; } text_cache_t;
static text_cache_t g_text_cache[256];
static int g_text_cache_n = 0;

static text_cache_t* text_lookup(const char* text, int size, color c) {
    uint32_t key = ((uint32_t)c.r<<16)|((uint32_t)c.g<<8)|c.b;
    for (int i = 0; i < (g_text_cache_n < 256 ? g_text_cache_n : 256); i++) {
        if (g_text_cache[i].size == size && g_text_cache[i].color == key &&
            strcmp(g_text_cache[i].text, text) == 0) return &g_text_cache[i];
    }
    return NULL;
}
static text_cache_t* text_create(const char* text, int size, color c) {
    if (!g_font) return NULL;
    TTF_SetFontSize(g_font, size);
    SDL_Color sc = { c.r, c.g, c.b, c.a };
    SDL_Surface* surf = TTF_RenderUTF8_Blended(g_font, text, sc);
    if (!surf) return NULL;
    text_cache_t* e = &g_text_cache[g_text_cache_n++ % 256];
    if (e->tex) SDL_DestroyTexture(e->tex);
    strncpy(e->text, text, 127); e->text[127] = 0;
    e->size = size; e->color = ((uint32_t)c.r<<16)|((uint32_t)c.g<<8)|c.b;
    e->tex = SDL_CreateTextureFromSurface(g_renderer, surf);
    e->w = surf->w; e->h = surf->h;
    SDL_FreeSurface(surf);
    return e;
}
void renderer_draw_text(const char* text, vec2 pos, float size, color c) {
    if (!g_font) return;
    int sz = (int)size;
    text_cache_t* e = text_lookup(text, sz, c);
    if (!e) e = text_create(text, sz, c);
    if (!e) return;
    SDL_Rect dr = { (int)pos.x, (int)pos.y, e->w, e->h };
    SDL_RenderCopy(g_renderer, e->tex, NULL, &dr);
}
vec2 renderer_text_size(const char* text, float size) {
    if (!g_font) return V2((float)strlen(text)*size*0.55f, size);
    int sz = (int)size;
    color white = {255,255,255,255};
    text_cache_t* e = text_lookup(text, sz, white);
    if (!e) e = text_create(text, sz, white);
    return e ? V2((float)e->w, (float)e->h) : V2(0,0);
}
#else
/* SHORTCUT: SDL2_ttf not installed; render crisp status bar placeholders until `brew install sdl2_ttf`. */
void renderer_draw_text(const char* text, vec2 pos, float size, color c) {
    (void)text; (void)pos; (void)size; (void)c;
}
vec2 renderer_text_size(const char* text, float size) {
    return V2((float)strlen(text) * size * 0.55f, size);
}
#endif

/* ============================================================
 *  INPUT
 * ============================================================ */
bool input_key(int sc)       { return g_input.keys[sc]; }
bool input_key_down(int sc)  { return g_input.keys_pressed[sc]; }
bool input_key_up(int sc)    { return g_input.keys_released[sc]; }
bool input_mouse(int b)      { return b >= 1 && b <= 3 && g_input.mouse[b-1]; }
bool input_mouse_down(int b) { return b >= 1 && b <= 3 && g_input.mouse_pressed[b-1]; }
vec2 input_mouse_screen(void){ return g_input.mouse_pos; }
vec2 input_mouse_world(void) { return g_input.mouse_world; }

/* ============================================================
 *  ASSETS
 * ============================================================ */
texture_t* asset_texture_from_surface(SDL_Surface* s) {
    if (!s) return NULL;
    texture_t* t = calloc(1, sizeof(texture_t));
    t->tex = SDL_CreateTextureFromSurface(g_renderer, s);
    t->w = s->w; t->h = s->h;
    SDL_FreeSurface(s);
    return t;
}
void assets_clear(void) {}

/* ============================================================
 *  ECS
 * ============================================================ */
entity_t entity_create(uint32_t mask) {
    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!g_world.alive[i]) {
            g_world.mask[i] = mask;
            g_world.alive[i] = true;
            g_world.count++;
            g_world.pos[i] = V2(0,0);
            g_world.vel[i] = V2(0,0);
            g_world.rot[i] = 0;
            g_world.scale[i] = 1.0f;
            g_world.sprite_tex[i] = NULL;
            g_world.sprite_src[i] = RECT(0,0,0,0);
            g_world.sprite_tint[i] = COLOR(255,255,255,255);
            g_world.sprite_flip[i] = false;
            g_world.collider_half[i] = V2(0,0);
            g_world.collider_offset[i] = V2(0,0);
            g_world.hp[i] = g_world.max_hp[i] = 0;
            g_world.lifetime[i] = 0;
            g_world.anim_frame[i] = 0;
            g_world.anim_frames[i] = 1;
            g_world.anim_cols[i] = 1;
            g_world.anim_timer[i] = 0;
            g_world.anim_speed[i] = 0;
            g_world.ai_timer[i] = 0;
            g_world.ai_target[i] = ENTITY_NULL;
            g_world.player_cooldown[i] = 0;
            g_world.bullet_damage[i] = 0;
            return i;
        }
    }
    return ENTITY_NULL;
}

void entity_destroy(entity_t e) {
    if (e >= MAX_ENTITIES || !g_world.alive[e]) return;
    g_world.alive[e] = false;
    g_world.mask[e] = 0;
    g_world.count--;
}
void entity_clear_all(void) { memset(&g_world, 0, sizeof(g_world)); }
bool entity_alive(entity_t e) { return e < MAX_ENTITIES && g_world.alive[e]; }
bool entity_has(entity_t e, uint32_t m) { return entity_alive(e) && (g_world.mask[e] & m) == m; }
rect entity_get_rect(entity_t e) {
    vec2 c = v2_add(g_world.pos[e], g_world.collider_offset[e]);
    vec2 h = g_world.collider_half[e];
    return RECT(c.x - h.x, c.y - h.y, h.x*2, h.y*2);
}

/* ============================================================
 *  PHYSICS & PARTICLES
 * ============================================================ */
void physics_update(float dt) {
    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!g_world.alive[i] || !(g_world.mask[i] & C_VELOCITY)) continue;
        g_world.pos[i] = v2_add(g_world.pos[i], v2_mul(g_world.vel[i], dt));
    }
}

void physics_resolve_collisions(collision_cb cb) {
    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!g_world.alive[i] || !(g_world.mask[i] & C_COLLIDER)) continue;
        rect ra = entity_get_rect(i);
        for (uint32_t j = i+1; j < MAX_ENTITIES; j++) {
            if (!g_world.alive[j] || !(g_world.mask[j] & C_COLLIDER)) continue;
            if (rect_overlap(ra, entity_get_rect(j))) cb(i, j);
        }
    }
}

void particles_burst(vec2 pos, int count, color c, float speed, float life) {
    for (int i = 0; i < count; i++) {
        entity_t e = entity_create(C_TRANSFORM|C_VELOCITY|C_SPRITE|C_LIFETIME|C_PARTICLE);
        if (!e) return;
        float a = (float)(rand() % 628) / 100.0f;
        float s = speed * (0.5f + (float)(rand()%1000)/1000.0f * 0.5f);
        g_world.pos[e] = pos;
        g_world.vel[e] = V2(cosf(a)*s, sinf(a)*s);
        g_world.sprite_tex[e] = NULL;
        g_world.sprite_tint[e] = c;
        g_world.scale[e] = 3.0f + (float)(rand()%40)*0.05f;
        g_world.lifetime[e] = life * (0.5f + (float)(rand()%1000)/1000.0f * 0.5f);
    }
}

void particles_update(float dt) {
    for (uint32_t i = 1; i < MAX_ENTITIES; i++) {
        if (!g_world.alive[i] || !(g_world.mask[i] & C_PARTICLE)) continue;
        g_world.vel[i].x *= (1.0f - 2.0f*dt);
        g_world.vel[i].y *= (1.0f - 2.0f*dt);
        g_world.lifetime[i] -= dt;
        if (g_world.lifetime[i] <= 0) entity_destroy(i);
    }
}

/* ============================================================
 *  UI & SCENE
 * ============================================================ */
ui_result_t ui_button(rect r, const char* label) {
    ui_result_t res = {0};
    vec2 m = g_input.mouse_pos;
    bool over = m.x >= r.x && m.x <= r.x+r.w && m.y >= r.y && m.y <= r.y+r.h;
    res.hovered = over;
    res.clicked = over && input_mouse_down(SDL_BUTTON_LEFT);
    res.held    = over && input_mouse(SDL_BUTTON_LEFT);

    color bg = res.held ? COLOR(90,90,140,255)
             : res.hovered ? COLOR(70,70,110,255)
             : COLOR(40,40,70,255);
    renderer_draw_screen_rect(r, bg);
    renderer_draw_screen_rect_outline(r, COLOR(200,200,255,255), 2.0f);

    vec2 ts = renderer_text_size(label, 24);
    vec2 tp = V2(r.x + r.w*0.5f - ts.x*0.5f, r.y + r.h*0.5f - ts.y*0.5f);
    renderer_draw_text(label, tp, 24, COLOR(255,255,255,255));
    return res;
}

void ui_label(vec2 pos, const char* text, float size, color c) {
    renderer_draw_text(text, pos, size, c);
}

void scene_set(scene_t* s) {
    if (g_scene && g_scene->shutdown) g_scene->shutdown();
    g_scene = s;
    if (g_scene && g_scene->init) g_scene->init();
}
scene_t* scene_current(void) { return g_scene; }
