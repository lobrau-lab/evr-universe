CC ?= clang
CFLAGS ?= -std=c17 -O2 -Wall -Wextra -Werror -Iinclude
LDFLAGS ?= -lm

BUILD_DIR = build
LIB = $(BUILD_DIR)/libevr_engine.a
TEST_BIN = $(BUILD_DIR)/test_engine

.PHONY: all test clean

all: $(LIB) $(TEST_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/engine.o: src/engine.c include/evr_engine/engine.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/engine.c -o $@

$(LIB): $(BUILD_DIR)/engine.o
	ar rcs $@ $<

$(TEST_BIN): tests/test_engine.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_engine.c $(LIB) $(LDFLAGS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
