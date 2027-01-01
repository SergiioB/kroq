# SPDX-License-Identifier: Apache-2.0
CC       ?= gcc
CXX      ?= g++
PYTHON   ?= python3
BUILD    ?= build
CFLAGS   := -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Werror
TURBO_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror
OPENMP_FLAGS   ?= -fopenmp

HAVE_OPENSSL := $(shell printf '#include <openssl/evp.h>\nint main(){return 0;}\n' | $(CXX) -x c++ - -lcrypto -o /dev/null 2>/dev/null && echo 1 || echo 0)
OPENCL_LINK  := $(shell printf '#include <CL/cl.h>\nint main(){return 0;}\n' | $(CXX) -x c++ - -lOpenCL -o /dev/null 2>/dev/null && echo "-lOpenCL" || (printf '#include <CL/cl.h>\nint main(){return 0;}\n' | $(CXX) -x c++ - -l:libOpenCL.so.1 -o /dev/null 2>/dev/null && echo "-l:libOpenCL.so.1" || echo ""))
HAVE_OCLOC   := $(shell command -v ocloc >/dev/null 2>&1 && echo 1 || echo 0)

ifeq ($(HAVE_OPENSSL),1)
STAGE5_OPENSSL_FLAGS := -DKROQ_HAVE_OPENSSL=1
STAGE5_OPENSSL_LIBS  := -lcrypto
else
STAGE5_OPENSSL_FLAGS :=
STAGE5_OPENSSL_LIBS  :=
endif

.PHONY: all csrc turbo-native ocl-v4 test verify clean

all: csrc turbo-native

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/kroq_ref.o: csrc/kroq_ref.c csrc/kroq_ref.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -Icsrc -c csrc/kroq_ref.c -o $@

$(BUILD)/test_kroq_ref: csrc/kroq_ref.c csrc/test_kroq_ref.c csrc/kroq_ref.h | $(BUILD)
	$(CC) $(CFLAGS) -Icsrc csrc/kroq_ref.c csrc/test_kroq_ref.c -lm -o $@

$(BUILD)/kroq_verify_cpp20: csrc/kroq_verify_cpp20.cpp $(BUILD)/kroq_ref.o csrc/kroq_ref.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -Icsrc csrc/kroq_verify_cpp20.cpp $(BUILD)/kroq_ref.o -lm -o $@

$(BUILD)/libkroq_fwht16.so: csrc/kroq_fwht16.cpp | $(BUILD)
	$(CXX) $(TURBO_CXXFLAGS) -shared -fPIC $(OPENMP_FLAGS) csrc/kroq_fwht16.cpp -lm -o $@

$(BUILD)/libkroq_cpu_turbo_v2.so: csrc/kroq_cpu_turbo_v2.cpp | $(BUILD)
	$(CXX) $(TURBO_CXXFLAGS) -shared -fPIC $(OPENMP_FLAGS) csrc/kroq_cpu_turbo_v2.cpp -lm -o $@

$(BUILD)/stage5_turbo: csrc/stage5_turbo.cpp | $(BUILD)
	$(CXX) $(TURBO_CXXFLAGS) $(OPENMP_FLAGS) $(STAGE5_OPENSSL_FLAGS) csrc/stage5_turbo.cpp $(STAGE5_OPENSSL_LIBS) -lm -o $@

csrc: $(BUILD)/test_kroq_ref $(BUILD)/kroq_verify_cpp20

turbo-native: $(BUILD)/libkroq_fwht16.so $(BUILD)/libkroq_cpu_turbo_v2.so $(BUILD)/stage5_turbo

ocl-v4: $(BUILD)/kroq_ref.o | $(BUILD)
ifneq ($(OPENCL_LINK),)
ifeq ($(HAVE_OCLOC),1)
	mkdir -p $(BUILD)/ocl_v4_bins
	@for KB in 256 512 1024; do \
	  for INLINE in 1 2 0; do \
	    case "$$INLINE" in 1) TAG="k$${KB}_inline";; 2) TAG="k$${KB}_inlinecubic";; *) TAG="k$${KB}_lut";; esac; \
	    ocloc compile -file kernels/xe2/kroq_beam_encode_wg_v4.cl -device bmg_g31 -64 --format zebin \
	      -output "kroq_beam_wg_$${TAG}" -output_no_suffix -out_dir $(BUILD)/ocl_v4_bins \
	      -options "-cl-std=CL3.0 -DK_BEAM=$${KB} -DUSE_INLINE_CB=$${INLINE}" >/dev/null; \
	  done; \
	done
	$(PYTHON) scripts/gen_ocl_v4_embed.py --bin-dir $(BUILD)/ocl_v4_bins --out $(BUILD)/kernels_embed.inc
	$(CXX) $(TURBO_CXXFLAGS) -shared -fPIC $(OPENMP_FLAGS) -DKROQ_OCL_HAS_EMBED=1 \
	  -I$(BUILD) -Icsrc csrc/kroq_trellis_xe2_ocl_v4.cpp $(BUILD)/kroq_ref.o $(OPENCL_LINK) -lm \
	  -o $(BUILD)/libkroq_trellis_xe2_ocl_v4.so
else
	@echo "[INFO] ocloc not found: building JIT-capable libkroq_trellis_xe2_ocl_v4.so"
	$(CXX) $(TURBO_CXXFLAGS) -shared -fPIC $(OPENMP_FLAGS) \
	  -Icsrc csrc/kroq_trellis_xe2_ocl_v4.cpp $(BUILD)/kroq_ref.o $(OPENCL_LINK) -lm \
	  -o $(BUILD)/libkroq_trellis_xe2_ocl_v4.so
endif
else
	@echo "[SKIP] OpenCL headers/library not installed; skipping libkroq_trellis_xe2_ocl_v4.so"
endif

test: csrc turbo-native
	./$(BUILD)/test_kroq_ref
	PYTHONPATH=python $(PYTHON) examples/verify_cpp20_roundtrip.py --verifier ./$(BUILD)/kroq_verify_cpp20
	PYTHONPATH=python $(PYTHON) examples/quickstart.py
	PYTHONPATH=python pytest -q tests
	$(PYTHON) eval/run_downstream_bench.py --self-test

verify:
	bash scripts/verify_all.sh

clean:
	rm -rf $(BUILD) .pytest_cache python/kroq/__pycache__ tests/__pycache__
