CC ?= clang
CFLAGS ?= -std=c17 -O2 -Wall -Wextra -Werror -Iinclude
LDFLAGS ?= -lm

BUILD_DIR = build
LIB = $(BUILD_DIR)/libevr_engine.a
TEST_BIN = $(BUILD_DIR)/test_engine
TEST_ABI_BIN = $(BUILD_DIR)/test_game_abi
TEST_TEMPORAL_BIN = $(BUILD_DIR)/test_temporal
TEST_PERCEPTION_BIN = $(BUILD_DIR)/test_perception
TEST_ACTION_BIN = $(BUILD_DIR)/test_action_schedule

.PHONY: all test clean

all: $(LIB) $(TEST_BIN) $(TEST_ABI_BIN) $(TEST_TEMPORAL_BIN) $(TEST_PERCEPTION_BIN) $(TEST_ACTION_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/engine.o: src/engine.c include/evr_engine/engine.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/engine.c -o $@

$(BUILD_DIR)/temporal.o: src/temporal.c include/evr_engine/temporal.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/temporal.c -o $@

$(BUILD_DIR)/perception.o: src/perception.c include/evr_engine/perception.h include/evr_engine/engine.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/perception.c -o $@

$(BUILD_DIR)/action_schedule.o: src/action_schedule.c include/evr_engine/action_schedule.h include/evr_engine/engine.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/action_schedule.c -o $@

$(BUILD_DIR)/game_abi.o: src/game_abi.c include/evr_engine/game_abi.h include/evr_engine/engine.h include/evr_engine/temporal.h include/evr_engine/perception.h include/evr_engine/action_schedule.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/game_abi.c -o $@

$(LIB): $(BUILD_DIR)/engine.o $(BUILD_DIR)/temporal.o $(BUILD_DIR)/perception.o $(BUILD_DIR)/action_schedule.o $(BUILD_DIR)/game_abi.o
	ar rcs $@ $^

$(TEST_BIN): tests/test_engine.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_engine.c $(LIB) $(LDFLAGS) -o $@

$(TEST_ABI_BIN): tests/test_game_abi.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_game_abi.c $(LIB) $(LDFLAGS) -o $@

$(TEST_TEMPORAL_BIN): tests/test_temporal.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_temporal.c $(LIB) $(LDFLAGS) -o $@

$(TEST_PERCEPTION_BIN): tests/test_perception.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_perception.c $(LIB) $(LDFLAGS) -o $@

$(TEST_ACTION_BIN): tests/test_action_schedule.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_action_schedule.c $(LIB) $(LDFLAGS) -o $@

test: $(TEST_BIN) $(TEST_ABI_BIN) $(TEST_TEMPORAL_BIN) $(TEST_PERCEPTION_BIN) $(TEST_ACTION_BIN)
	./$(TEST_BIN)
	./$(TEST_ABI_BIN)
	./$(TEST_TEMPORAL_BIN)
	./$(TEST_PERCEPTION_BIN)
	./$(TEST_ACTION_BIN)

clean:
	rm -rf $(BUILD_DIR)
