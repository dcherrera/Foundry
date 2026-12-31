# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# tools/gpu_health/gpu_health.mk: the GPU card health test (included by the top Makefile).
#
#   make gpu-health        build/gpu_health/gpu_health (Linux; the CUDA driver is dlopen'd at run time)
#   make test-gpu-health   host tests: patterns, verdict, JSON report, compare, nvidia-smi parsing
#   make gpu-health-ptx    regenerate tools/gpu_health/gh_kernels_ptx.h (needs nvcc; checked in)
#
# Own flags, not $(CFLAGS): the CPU references must not be built with -ffast-math.

GH_DIR = tools/gpu_health
GH_B = build/gpu_health
GH_CFLAGS = -Wall -Wextra -Werror -std=c11 -O2 -I. -fno-fast-math -ffp-contract=off -pthread
ifeq ($(shell uname -s),Linux)
  GH_CFLAGS += -D_GNU_SOURCE
endif
GH_HDRS = $(GH_DIR)/gh_report.h $(GH_DIR)/gh_smi.h $(GH_DIR)/gh_mem.h $(GH_DIR)/gh_compute.h \
          $(GH_DIR)/gh_pattern.h $(GH_DIR)/gh_kernels_ptx.h
GH_SRC = $(GH_DIR)/gh_main.c $(GH_DIR)/gh_report.c $(GH_DIR)/gh_smi.c $(GH_DIR)/gh_mem.c \
         $(GH_DIR)/gh_compute.c

.PHONY: gpu-health test-gpu-health gpu-health-ptx

gpu-health: $(GH_B)/gpu_health

$(GH_B)/gpu_health: $(GH_SRC) $(GH_HDRS) $(GH_B)/fc_cuda.o
	@mkdir -p $(GH_B)
	$(CC) $(GH_CFLAGS) -DUSE_CUDA -o $@ $(GH_SRC) $(GH_B)/fc_cuda.o -lm -ldl

$(GH_B)/fc_cuda.o: cuda/fc_cuda.c cuda/fc_cuda.h cuda/fc_cuda_ptx.h
	@mkdir -p $(GH_B)
	$(CC) -Wall -std=c11 -O2 -I. -D_GNU_SOURCE -DUSE_CUDA -c -o $@ cuda/fc_cuda.c

test-gpu-health: $(GH_B)/test_gpu_health
	./$(GH_B)/test_gpu_health

$(GH_B)/test_gpu_health: $(GH_DIR)/tests/test_gpu_health.c $(GH_DIR)/gh_report.c $(GH_DIR)/gh_smi.c \
                         $(GH_DIR)/gh_report.h $(GH_DIR)/gh_smi.h $(GH_DIR)/gh_pattern.h
	@mkdir -p $(GH_B)
	$(CC) $(GH_CFLAGS) -o $@ $(GH_DIR)/tests/test_gpu_health.c $(GH_DIR)/gh_report.c \
	    $(GH_DIR)/gh_smi.c -lm -ldl

GH_NVCC ?= /usr/local/cuda-11.4/bin/nvcc
GH_HOST_CC ?= gcc-11
gpu-health-ptx: $(GH_B)/gh_embed
	@mkdir -p $(GH_B)
	$(GH_NVCC) -ptx -arch=sm_37 -ccbin $(GH_HOST_CC) -Wno-deprecated-gpu-targets \
	    -isystem cuda_kernels/nvcc_shim -o $(GH_B)/gh_kernels.ptx $(GH_DIR)/gh_kernels.cu
	./$(GH_B)/gh_embed gh_kernels_ptx $(GH_B)/gh_kernels.ptx $(GH_DIR)/gh_kernels_ptx.h

$(GH_B)/gh_embed: $(GH_DIR)/gh_embed.c
	@mkdir -p $(GH_B)
	$(CC) -Wall -Wextra -Werror -std=c11 -O2 -o $@ $<
