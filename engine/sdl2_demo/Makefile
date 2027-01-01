CC      ?= clang
SDL_CFLAGS := $(shell pkg-config --cflags sdl2)
SDL_LIBS   := $(shell pkg-config --libs sdl2)
HOMEBREW_LIB := $(shell brew --prefix 2>/dev/null)/lib
RPATH_FLAGS  :=
ifneq ($(wildcard $(HOMEBREW_LIB)),)
  RPATH_FLAGS := -Wl,-rpath,$(HOMEBREW_LIB)
endif

OPT_FLAGS :=
OPT_LIBS  :=
ifeq ($(shell pkg-config --exists SDL2_image && echo yes),yes)
  OPT_FLAGS += -DEVR_HAS_SDL_IMAGE $(shell pkg-config --cflags SDL2_image)
  OPT_LIBS  += $(shell pkg-config --libs SDL2_image)
endif
ifeq ($(shell pkg-config --exists SDL2_mixer && echo yes),yes)
  OPT_FLAGS += -DEVR_HAS_SDL_MIXER $(shell pkg-config --cflags SDL2_mixer)
  OPT_LIBS  += $(shell pkg-config --libs SDL2_mixer)
endif
ifeq ($(shell pkg-config --exists SDL2_ttf && echo yes),yes)
  OPT_FLAGS += -DEVR_HAS_SDL_TTF $(shell pkg-config --cflags SDL2_ttf)
  OPT_LIBS  += $(shell pkg-config --libs SDL2_ttf)
endif

CFLAGS  := -O2 -Wall -Wextra -Werror -std=c17 -I. $(SDL_CFLAGS) $(OPT_FLAGS)
LDFLAGS := $(SDL_LIBS) $(OPT_LIBS) -lm $(RPATH_FLAGS)

SRC := engine.c game.c main.c
OBJ := $(SRC:.c=.o)
OUT := arena_shooter

all: $(OUT)

$(OUT): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c engine.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(OUT)

.PHONY: all clean
