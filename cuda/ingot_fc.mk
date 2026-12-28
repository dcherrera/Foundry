# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# cuda/ingot_fc.mk — Ingot decode through fc_cuda: the adapter (cuda/ingot_cuda_fc.c) and its
# tests, built against the Ingot submodule (third_party/ingot). Included by the top Makefile.
#   make ingot-fc            the fc_cuda tests (no -lcuda: fc_cuda loads the driver; builds anywhere)
#   make ingot-fc-gpu        + the runtime file test and the expert bench (CUDA headers, -lcuda: bank)
#   make ingot-shadow-check  no Foundry TU here reads Foundry's frozen ingot/ (part of make test)
# The kernels' PTX: make -C third_party/ingot/ingot CC=gcc cuda cuda-red (on the bank).

INGOT_FC_B = build/ingot_fc
CUDA_INC ?= /usr/local/cuda-11.4/include
INGOT_FC_CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Wstrict-prototypes \
                  -Wformat=2 $(INGOT_INC) -I. -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE
INGOT_FC_LIBS = -lm -lpthread -ldl
INGOT_FC_LIB_SRC = $(INGOT_TEST_SRC) $(INGOT_DIR)/cuda/ingot_cuda_image.c \
                   $(INGOT_DIR)/cuda/ingot_cuda_reference.c $(INGOT_DIR)/cuda/ingot_cuda_walk_host.c
INGOT_FC_HDR = $(wildcard $(INGOT_DIR)/*/*.h) cuda/ingot_cuda_fc.h cuda/fc_cuda.h
INGOT_FC_RUNTIME = $(INGOT_DIR)/cuda/ingot_cuda_runtime.c
INGOT_FC_BASELINE = cuda/tests/ingot_cuda_baseline.c cuda/tests/ingot_cuda_baseline.h

INGOT_FC_TESTS = $(INGOT_FC_B)/test_ingot_cuda_fc $(INGOT_FC_B)/test_ingot_cuda_fc_match \
                 $(INGOT_FC_B)/test_ingot_cuda_fc_file
ingot-fc: $(INGOT_FC_TESTS)
ingot-fc-gpu: $(INGOT_FC_TESTS) $(INGOT_FC_B)/test_ingot_cuda_file $(INGOT_FC_B)/bench_ingot_cuda_experts

# fc_cuda (the baseline and the driver layer), built with its own flags
$(INGOT_FC_B)/fc_cuda.o: cuda/fc_cuda.c cuda/fc_cuda.h cuda/fc_cuda_ptx.h
	@mkdir -p $(INGOT_FC_B)
	$(CC) -std=c11 -O2 -Wall -Wextra -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -I. -c -o $@ $<

# Coded experts through fc_cuda against foundry's BF16 MoE kernels
$(INGOT_FC_B)/test_ingot_cuda_fc: cuda/tests/test_ingot_cuda_fc.c cuda/ingot_cuda_fc.c \
                                  $(INGOT_FC_B)/fc_cuda.o $(INGOT_FC_HDR) | submodule-check
	$(CC) $(INGOT_FC_CFLAGS) -o $@ $< cuda/ingot_cuda_fc.c $(INGOT_FC_B)/fc_cuda.o \
	    $(INGOT_FC_LIB_SRC) $(INGOT_FC_LIBS)

# Match tensors at load through fc_cuda (the match lane: walks + partner pool)
$(INGOT_FC_B)/test_ingot_cuda_fc_match: cuda/tests/test_ingot_cuda_fc_match.c cuda/ingot_cuda_fc.c \
                                        $(INGOT_FC_B)/fc_cuda.o $(INGOT_FC_HDR) | submodule-check
	$(CC) $(INGOT_FC_CFLAGS) -o $@ $< cuda/ingot_cuda_fc.c $(INGOT_FC_B)/fc_cuda.o \
	    $(INGOT_FC_LIB_SRC) $(INGOT_FC_LIBS)

# A whole .ingot decoded at load through fc_cuda (ingot_fc_decode; PTX file or the embedded copy)
$(INGOT_FC_B)/test_ingot_cuda_fc_file: cuda/tests/test_ingot_cuda_fc_file.c cuda/ingot_cuda_fc.c \
                                       $(INGOT_FC_B)/fc_cuda.o $(INGOT_FC_HDR) | submodule-check
	$(CC) $(INGOT_FC_CFLAGS) -o $@ $< cuda/ingot_cuda_fc.c $(INGOT_FC_B)/fc_cuda.o \
	    $(INGOT_FC_LIB_SRC) $(INGOT_FC_LIBS)

# A whole .ingot decoded through Ingot's CUDA runtime, against fc_cuda's dense matvecs
$(INGOT_FC_B)/test_ingot_cuda_file: cuda/tests/test_ingot_cuda_file.c $(INGOT_FC_BASELINE) \
                                    $(INGOT_FC_RUNTIME) $(INGOT_FC_B)/fc_cuda.o $(INGOT_FC_HDR) | submodule-check
	$(CC) $(INGOT_FC_CFLAGS) -isystem $(CUDA_INC) -o $@ $< cuda/tests/ingot_cuda_baseline.c \
	    $(INGOT_FC_RUNTIME) $(INGOT_FC_B)/fc_cuda.o $(INGOT_FC_LIB_SRC) $(INGOT_FC_LIBS) -lcuda

# Per-token expert decode on real MoE weights (slots vs fused vs fc_matvec_bf16); reads the
# shard with foundry's safetensors reader
$(INGOT_FC_B)/bench_ingot_cuda_experts: cuda/tests/bench_ingot_cuda_experts.c $(INGOT_FC_BASELINE) \
                                        $(INGOT_FC_RUNTIME) $(INGOT_FC_B)/fc_cuda.o \
                                        safetensors/safetensors.c $(INGOT_FC_HDR) | submodule-check
	$(CC) $(INGOT_FC_CFLAGS) -isystem $(CUDA_INC) -o $@ $< cuda/tests/ingot_cuda_baseline.c \
	    $(INGOT_FC_RUNTIME) $(INGOT_FC_B)/fc_cuda.o safetensors/safetensors.c $(INGOT_FC_LIB_SRC) \
	    $(INGOT_FC_LIBS) -lcuda

# Every Foundry TU that includes an Ingot header, with its target's flags: no dependency may be
# under Foundry's frozen ingot/ (an -I. ahead of -Ithird_party/ingot would read it silently).
INGOT_SHADOW_TU = cuda/ingot_cuda_fc.c cuda/tests/test_ingot_cuda_fc.c cuda/tests/test_ingot_cuda_fc_match.c \
                  cuda/tests/test_ingot_cuda_fc_file.c cuda/tests/test_ingot_cuda_file.c \
                  cuda/tests/bench_ingot_cuda_experts.c cuda/tests/ingot_cuda_baseline.c
ingot-shadow-check: submodule-check
	@mkdir -p $(INGOT_FC_B)
	@d=$(INGOT_FC_B)/shadow.deps; : > $$d; \
	for f in $(INGOT_SHADOW_TU); do \
	    $(CC) $(INGOT_FC_CFLAGS) -MM -MG $$f >> $$d || { echo "ingot-shadow-check: -MM failed: $$f" >&2; exit 1; }; \
	done; \
	$(CC) $(PLE_Q80R_CFLAGS) -MM -MG cuda/tests/test_ple_q80r.c >> $$d || \
	    { echo "ingot-shadow-check: -MM failed: cuda/tests/test_ple_q80r.c" >&2; exit 1; }; \
	bad=$$(tr ' \\' '\n\n' < $$d | grep -E '^(\./)?ingot/' | sort -u); \
	if [ -n "$$bad" ]; then \
	    echo "ingot-shadow-check: FAIL, these resolve to Foundry's frozen ingot/ (put -I$(INGOT_ROOT) before -I.):" >&2; \
	    echo "$$bad" >&2; exit 1; \
	fi; \
	echo "ingot-shadow-check: ok ($(words $(INGOT_SHADOW_TU) x) TUs, every Ingot header from $(INGOT_ROOT))"
