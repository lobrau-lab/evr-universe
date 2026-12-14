PYTHON ?= python3
CXX := clang++
METAL := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Werror -Wno-deprecated-declarations -fobjc-arc
FRAMEWORKS := -framework Accelerate -framework Foundation -framework Metal
METAL_AVAILABLE := $(shell xcrun -sdk macosx metal --version >/dev/null 2>&1 && echo yes)

.PHONY: all test clean

all: libevr.dylib shaders.metallib test_kernel

ifeq ($(METAL_AVAILABLE),yes)
shaders.air: shaders.metal
	$(METAL) -c $< -o $@

shaders.metallib: shaders.air
	$(METALLIB) $< -o $@
else
shaders.metallib:
	@echo "Metal compiler unavailable; native inference will use its Accelerate CPU fallback"
endif

libevr.dylib: kernel.mm evr_api.h evr_bin.h shaders.metallib
	$(CXX) $(CXXFLAGS) -dynamiclib kernel.mm -Wl,-install_name,@rpath/libevr.dylib -o $@ $(FRAMEWORKS)

test_kernel: test_kernel.cpp evr_api.h libevr.dylib
	$(CXX) $(CXXFLAGS) test_kernel.cpp -L. -levr -Wl,-rpath,@loader_path -o $@

test: all
	@set -e; trap 'rm -f test-fixture.evrbin test-fixture-i8.evrbin' EXIT; \
	PYTHONPATH=.. $(PYTHON) -m evr.make_test_model --output test-fixture.evrbin --int8-output test-fixture-i8.evrbin --force; \
	./test_kernel test-fixture.evrbin; \
	./test_kernel test-fixture-i8.evrbin test-fixture.evrbin

clean:
	rm -f libevr.dylib shaders.air shaders.metallib test_kernel test-fixture.evrbin test-fixture-i8.evrbin
