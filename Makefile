# Build nextwave:  make            (Debug)
#                  make CONFIG=Release
# The first run configures the build, which also installs everything in vcpkg.json.
CONFIG ?= Debug

all: build/CMakeCache.txt
	cmake --build build --config $(CONFIG)

build/CMakeCache.txt:
	cmake --preset x64-windows

.PHONY: all
