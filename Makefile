# Build the SYCL kernel library used by the Python runtime.
# Requires the Intel oneAPI DPC++/C++ compiler (icpx); run
# `. /opt/intel/oneapi/setvars.sh` first.

ICPX ?= icpx
SOURCES = \
	gpu/xe2/routed_moe.cpp gpu/xe2/routed_w4.cpp gpu/xe2/routed_w4_tile.cpp \
	gpu/xe2/expert_xmx.cpp gpu/xe2/expert_bf16.cpp gpu/xe2/delta_decode.cpp \
	gpu/xe2/delta_prompt.cpp gpu/xe2/delta_chunks.cpp gpu/xe2/decode_pointwise.cpp gpu/xe2/packed_bf16.cpp \
	gpu/xe2/block_xmx.cpp gpu/xe2/dense_w8.cpp gpu/xe2/w8_head.cpp \
	gpu/xe2/qsa_decode.cpp gpu/xe2/qsa_index.cpp gpu/xe2/qsa_prefill.cpp \
	gpu/xe2/kv_cache.cpp gpu/xe2/expert_quant.cpp \
	gpu/host/qwen4_input.cpp
HEADERS = gpu/xe2/w8_group.hpp gpu/xe2/kv_format.hpp

.PHONY: all kiloarc kiloarc-b70 kiloarc-jit clean
all: kiloarc

# Ahead-of-time build for the Arc Pro B70 (device 0xe223). Recommended:
# no kernel compilation happens while serving requests.
kiloarc: build/b70/libkiloarc.so
kiloarc-b70: kiloarc

# Just-in-time build: kernels are compiled for the installed GPU on first use,
# which adds up to about a second to the first request of each new shape.
kiloarc-jit: build/libkiloarc.so

build/b70/libkiloarc.so: DEVICE_FLAGS = -fsycl-targets=spir64_gen -Xs "-device 0xe223"

build/libkiloarc.so build/b70/libkiloarc.so: $(SOURCES) $(HEADERS)
	mkdir -p $(@D)
	$(ICPX) $(DEVICE_FLAGS) -O2 -std=c++17 -fsycl -shared -fPIC $(SOURCES) -o $@.tmp
	mv $@.tmp $@

clean:
	rm -f build/libkiloarc.so build/b70/libkiloarc.so
