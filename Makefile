# SPDX-License-Identifier: Apache-2.0
CC      ?= gcc
CXX     ?= g++
PYTHON  ?= python3
BUILD   ?= build
CFLAGS  := -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Werror

.PHONY: all csrc test verify clean

all: csrc

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/kroq_ref.o: csrc/kroq_ref.c csrc/kroq_ref.h | $(BUILD)
	$(CC) $(CFLAGS) -Icsrc -c csrc/kroq_ref.c -o $@

$(BUILD)/test_kroq_ref: csrc/kroq_ref.c csrc/test_kroq_ref.c csrc/kroq_ref.h | $(BUILD)
	$(CC) $(CFLAGS) -Icsrc csrc/kroq_ref.c csrc/test_kroq_ref.c -lm -o $@

$(BUILD)/kroq_verify_cpp20: csrc/kroq_verify_cpp20.cpp $(BUILD)/kroq_ref.o csrc/kroq_ref.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -Icsrc csrc/kroq_verify_cpp20.cpp $(BUILD)/kroq_ref.o -lm -o $@

csrc: $(BUILD)/test_kroq_ref $(BUILD)/kroq_verify_cpp20

test: csrc
	./$(BUILD)/test_kroq_ref
	PYTHONPATH=python $(PYTHON) examples/verify_cpp20_roundtrip.py --verifier ./$(BUILD)/kroq_verify_cpp20
	PYTHONPATH=python $(PYTHON) examples/quickstart.py
	PYTHONPATH=python pytest -q tests/test_kroq.py
	$(PYTHON) eval/run_downstream_bench.py --self-test

verify:
	bash scripts/verify_all.sh

clean:
	rm -rf $(BUILD) .pytest_cache python/kroq/__pycache__ tests/__pycache__
