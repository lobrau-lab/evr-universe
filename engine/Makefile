CC ?= clang
CFLAGS ?= -std=c17 -O2 -Wall -Wextra -Werror -Iinclude
LDFLAGS ?= -lm

BUILD_DIR = build
LIB = $(BUILD_DIR)/libevr_engine.a
TEST_BIN = $(BUILD_DIR)/test_engine
TEST_ABI_BIN = $(BUILD_DIR)/test_game_abi

.PHONY: all test clean

all: $(LIB) $(TEST_BIN) $(TEST_ABI_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/engine.o: src/engine.c include/evr_engine/engine.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/engine.c -o $@

$(BUILD_DIR)/game_abi.o: src/game_abi.c include/evr_engine/game_abi.h include/evr_engine/engine.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/game_abi.c -o $@

$(LIB): $(BUILD_DIR)/engine.o $(BUILD_DIR)/game_abi.o
	ar rcs $@ $^

$(TEST_BIN): tests/test_engine.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_engine.c $(LIB) $(LDFLAGS) -o $@

$(TEST_ABI_BIN): tests/test_game_abi.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_game_abi.c $(LIB) $(LDFLAGS) -o $@

test: $(TEST_BIN) $(TEST_ABI_BIN)
	./$(TEST_BIN)
	./$(TEST_ABI_BIN)

clean:
	rm -rf $(BUILD_DIR)
