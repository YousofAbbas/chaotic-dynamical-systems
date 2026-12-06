# Makefile for the Chaotic Dynamical Systems Engine.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS  ?=

SRC      := src/main.cpp
HEADERS  := $(wildcard include/chaos/*.hpp) include/chaos.hpp
TARGET   := chaos

.PHONY: all run clean visualize

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) all

visualize: run
	python3 visualize.py

clean:
	rm -f $(TARGET)
	rm -rf output

debug: CXXFLAGS := -std=c++17 -O0 -g -Wall -Wextra -Wpedantic -Iinclude
debug: $(TARGET)

.PHONY: snapshots
snapshots: $(TARGET)
	./$(TARGET) lorenz
	./$(TARGET) rossler
	./$(TARGET) pendulum
	python3 snapshots.py
