CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
SOURCES := $(wildcard src/*.cpp)
HEADERS := $(wildcard include/*.hpp)

build/gpusim: $(SOURCES) $(HEADERS)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude $(SOURCES) $(LDFLAGS) -o $@

.PHONY: test
test: build/gpusim
	python3 -m pytest tools/test_simulator.py
