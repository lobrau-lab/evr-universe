#include "engine.h"

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    srand((unsigned)SDL_GetTicks());

    if (!engine_init("EVR SDL2 Arena Shooter", 1280, 720, true)) {
        return 1;
    }

    game_init();

    while (engine_running()) {
        engine_begin_frame();
        renderer_begin();
        game_update(g_time.dt);
        game_render();
        engine_end_frame();
    }

    game_shutdown();
    engine_shutdown();
    return 0;
}
