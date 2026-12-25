# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# Ingot: exact (lossless) model file compression. Build products go to ingot/build/.
#   make -C ingot          CLI + tests
#   make -C ingot test     run the test suites
CC ?= clang
ROOT := ..
B := build
CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -pedantic -Wshadow -Wstrict-prototypes \
          -Wformat=2 -I$(ROOT) -D_DARWIN_C_SOURCE -D_DEFAULT_SOURCE
LDLIBS := -lm -lpthread

CORE_SRC := core/ingot_error.c core/ingot_hash.c core/ingot_parallel.c core/ingot_rans.c \
            core/ingot_input.c core/ingot_ggml.c $(ROOT)/tt/convert/ft_sha256.c
CODEC_SRC := codec/ingot_block.c codec/ingot_plain.c codec/ingot_delta.c codec/ingot_fcoder.c \
             codec/ingot_qtensor.c codec/ingot_q8.c codec/ingot_kquant.c \
             codec/ingot_kquant_fields.c codec/ingot_q8_given.c codec/ingot_q8grid.c \
             codec/ingot_q8grid_search.c \
             codec/ingot_blockdelta.c codec/ingot_predict.c codec/ingot_predict_plan.c \
             codec/ingot_match.c codec/ingot_match_plan.c codec/ingot_match_search.c \
             codec/ingot_tensor_codec.c
CONTAINER_SRC := container/ingot_header.c container/ingot_layout.c container/ingot_writer.c \
                 container/ingot_writer_tensor.c container/ingot_predict_rules.c \
                 container/ingot_writer_match.c container/ingot_match_pools.c \
                 container/ingot_reader.c container/ingot_stream.c container/ingot_base.c \
                 container/ingot_dirtail.c \
                 $(ROOT)/safetensors/safetensors.c
CUDA_HOST_SRC := cuda/ingot_cuda_image.c cuda/ingot_cuda_reference.c cuda/ingot_cuda_walk_host.c
LIB_SRC := $(CORE_SRC) $(CODEC_SRC) $(CONTAINER_SRC) $(CUDA_HOST_SRC)
HEADERS := $(wildcard core/*.h codec/*.h container/*.h cuda/*.h)
TESTS := $(B)/test_ingot_rans $(B)/test_ingot_codec $(B)/test_ingot_container $(B)/test_ingot_red \
         $(B)/test_ingot_rows \
         $(B)/test_ingot_quant $(B)/test_ingot_stream $(B)/test_ingot_kquant \
         $(B)/test_ingot_predict $(B)/test_ingot_predict_O0 $(B)/test_ingot_match \
         $(B)/test_ingot_match_O0 $(B)/test_ingot_roles $(B)/test_ingot_header \
         $(B)/test_ingot_match_search \
         $(B)/test_ingot_given $(B)/test_ingot_given_red \
         $(B)/test_ingot_grid $(B)/test_ingot_grid_red1 $(B)/test_ingot_grid_red2 \
         $(B)/test_ingot_grid_red3 \
         $(B)/test_ingot_parallel $(B)/test_ingot_sha256 $(B)/test_ingot_sha256_portable \
         $(B)/test_ingot_cuda_reference $(B)/test_ingot_cuda_walk $(B)/test_ingot_cuda_walk_red

# IngotTS: our own Zstandard decoder (ingotts/, RFC 8878).  `make its-test` needs the zstd CLI
# (it writes the round-trip frames); `make its-asan` runs the must-fail suite under ASan+UBSan;
# `make its-fuzz` builds the libFuzzer harness (an LLVM clang with libFuzzer: FUZZ_CC=...).
ITS_SRC := ingotts/its_zstd_frame.c ingotts/its_zstd_entropy.c ingotts/its_zstd_literals.c \
           ingotts/its_zstd_seq.c ingotts/its_xxh64.c
ITS_HDR := ingotts/its_zstd.h ingotts/its_zstd_internal.h
# IngotTS v2 container + level-0 encoder (ingotts.h).  `make its2-test` runs the C suites, the
# crash and thread tests and the zstd-CLI oracle (tests/test_its_container.sh); its2-asan,
# its2-tsan and its2-fuzz as above.  The C suites also run in `make test` (no CLI needed).
# Encoder (its_enc_*.c: entropy stage, levels 1-2, dictionary index): `make its-enc-test` runs the
# C suites, the zstd-CLI sequence replay + oracle (tests/test_its_enc.sh), the level-1 and level-2
# oracles, ratio floors and golden hashes (tests/test_its_enc_fast.sh, tests/test_its_enc_high.sh),
# the dictionary oracle (tests/test_its_enc_dict.sh) and the E6 bench's own red checks
# (tests/test_its_e6_bench.sh); its-enc-fuzz builds the fuzz harness.
ITS_ENC_SRC := ingotts/its_enc_fse.c ingotts/its_enc_huf.c ingotts/its_enc_literals.c \
               ingotts/its_enc_seq.c ingotts/its_enc_block.c ingotts/its_enc_fast.c \
               ingotts/its_enc_dict.c ingotts/its_enc_sais.c ingotts/its_enc_price.c \
               ingotts/its_enc_high.c
ITS2_SRC := ingotts/its_sha256.c ingotts/its_container_format.c ingotts/its_dict.c \
            ingotts/its_enc.c ingotts/its_block.c ingotts/its_shard_read.c ingotts/its_shard_write.c \
            $(ITS_ENC_SRC)
ITS2_HDR := ingotts/ingotts.h ingotts/its_container_internal.h ingotts/its_enc_internal.h \
            tests/its_test_util.h tests/its_enc_test_util.h $(ITS_HDR)
ITS2_TESTS := test_its_container test_its_shard_rw test_its_crash test_its_threads test_its_enc \
              test_its_enc_fast test_its_enc_dict test_its_enc_high
ITS2_BINS := $(B)/its_v2_tool $(addprefix $(B)/,$(ITS2_TESTS))
TSAN := -O1 -g -fsanitize=thread
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
FUZZ_CC ?= /opt/homebrew/opt/llvm/bin/clang -isysroot $(shell xcrun --show-sdk-path)

.PHONY: all test clean bench its its-test its-asan its-fuzz parallel-tsan parallel-asan
.PHONY: its2 its2-test its2-asan its2-tsan its2-fuzz its-enc-test its-enc-fuzz ingot-fuzz grid-asan grid-fuzz
bench: $(B)/bench_ingot_qtensor $(B)/bench_ingot_plain_blocks $(B)/bench_ingot_reader $(B)/bench_ingot_sha256 $(B)/bench_ingot_match_deps $(B)/bench_ingot_match_speed $(B)/bench_ingot_source_sha
all: $(B)/ingot $(TESTS)

$(B):
	mkdir -p $(B)

$(B)/ingot: cli/ingot_main.c cli/ingot_cli_info.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ cli/ingot_main.c cli/ingot_cli_info.c $(LIB_SRC) $(LDLIBS)

its: $(B)/its_zstd_tool $(B)/test_its_zstd

$(B)/its_zstd_tool: tests/its_zstd_tool.c $(ITS_SRC) $(ITS_HDR) | $(B)
	$(CC) $(CFLAGS) -o $@ tests/its_zstd_tool.c $(ITS_SRC)

$(B)/test_its_zstd: tests/test_its_zstd.c $(ITS_SRC) $(ITS_HDR) | $(B)
	$(CC) $(CFLAGS) -o $@ tests/test_its_zstd.c $(ITS_SRC)

$(B)/test_its_zstd_asan: tests/test_its_zstd.c $(ITS_SRC) $(ITS_HDR) | $(B)
	$(CC) $(subst -O2,,$(CFLAGS)) $(SAN) -o $@ tests/test_its_zstd.c $(ITS_SRC)

$(B)/fuzz_its_zstd: tests/fuzz_its_zstd.c $(ITS_SRC) $(ITS_HDR) | $(B)
	$(FUZZ_CC) $(subst -O2,,$(CFLAGS)) -g -O1 -fsanitize=fuzzer,address,undefined -o $@ \
	    tests/fuzz_its_zstd.c $(ITS_SRC)

its-test: its
	./tests/test_its_zstd.sh
	./$(B)/test_its_zstd build/its_corpus

its-asan: its $(B)/test_its_zstd_asan
	./$(B)/test_its_zstd_asan build/its_corpus

its-fuzz: $(B)/fuzz_its_zstd

its2: $(ITS2_BINS)

$(ITS2_BINS): $(B)/%: tests/%.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(ITS2_SRC) $(ITS_SRC) $(LDLIBS)

$(B)/%_asan: tests/%.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(CC) $(subst -O2,,$(CFLAGS)) $(SAN) -o $@ $< $(ITS2_SRC) $(ITS_SRC) $(LDLIBS)

$(B)/%_tsan: tests/%.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(CC) $(subst -O2,,$(CFLAGS)) $(TSAN) -o $@ $< $(ITS2_SRC) $(ITS_SRC) $(LDLIBS)

$(B)/fuzz_its_shard: tests/fuzz_its_shard.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(FUZZ_CC) $(subst -O2,,$(CFLAGS)) -g -O1 -fsanitize=fuzzer,address,undefined -o $@ \
	    tests/fuzz_its_shard.c $(ITS2_SRC) $(ITS_SRC)

# The replay tool reads CLI parses with its_zstd_seq.c's static helpers: it includes that file.
$(B)/its_enc_tool: tests/its_enc_tool.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(ITS2_SRC) $(filter-out ingotts/its_zstd_seq.c,$(ITS_SRC)) $(LDLIBS)

# The same tool at -O0: level-1 output must not depend on the optimizer.
$(B)/its_enc_tool_O0: tests/its_enc_tool.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(CC) $(subst -O2,-O0,$(CFLAGS)) -o $@ $< $(ITS2_SRC) \
	    $(filter-out ingotts/its_zstd_seq.c,$(ITS_SRC)) $(LDLIBS)

$(B)/fuzz_its_enc: tests/fuzz_its_enc.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(FUZZ_CC) $(subst -O2,,$(CFLAGS)) -g -O1 -fsanitize=fuzzer,address,undefined -o $@ \
	    tests/fuzz_its_enc.c $(ITS2_SRC) $(ITS_SRC)

its-enc-test: its its2 $(B)/its_enc_tool $(B)/its_enc_tool_O0 $(B)/its_bench_tool
	./$(B)/test_its_enc tests/data
	./$(B)/test_its_enc_fast tests/data
	mkdir -p $(B)/its2_work
	./$(B)/test_its_enc_dict tests/data $(B)/its2_work
	./$(B)/test_its_enc_high tests/data
	./tests/test_its_enc.sh
	./tests/test_its_enc_fast.sh
	./tests/test_its_enc_dict.sh
	./tests/test_its_enc_high.sh
	./tests/test_its_e6_bench.sh

# E6 measurement driver (tests/its_e6_bench.sh): one matrix row per call.
$(B)/its_bench_tool: tests/its_bench_tool.c $(ITS2_SRC) $(ITS_SRC) $(ITS2_HDR) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(ITS2_SRC) $(ITS_SRC) $(LDLIBS)

its-enc-fuzz: $(B)/fuzz_its_enc

its2-test: its2
	mkdir -p $(B)/its2_work
	./$(B)/test_its_container tests/data $(B)/its2_work
	./$(B)/test_its_shard_rw tests/data $(B)/its2_work
	./$(B)/test_its_threads $(B)/its2_work
	./$(B)/test_its_crash $(B)/its2_work
	./tests/test_its_container.sh

its2-asan: $(B)/test_its_container_asan $(B)/test_its_shard_rw_asan $(B)/test_its_crash_asan \
           $(B)/test_its_enc_asan $(B)/test_its_enc_fast_asan $(B)/test_its_enc_dict_asan \
           $(B)/test_its_enc_high_asan
	mkdir -p $(B)/its2_work
	./$(B)/test_its_enc_asan tests/data
	./$(B)/test_its_enc_fast_asan tests/data
	./$(B)/test_its_enc_dict_asan tests/data $(B)/its2_work
	./$(B)/test_its_enc_high_asan tests/data
	./$(B)/test_its_container_asan tests/data $(B)/its2_work
	./$(B)/test_its_shard_rw_asan tests/data $(B)/its2_work
	./$(B)/test_its_crash_asan $(B)/its2_work 4 3

its2-tsan: $(B)/test_its_threads_tsan $(B)/test_its_enc_dict_tsan $(B)/test_its_enc_high_tsan
	mkdir -p $(B)/its2_work
	./$(B)/test_its_threads_tsan $(B)/its2_work
	./$(B)/test_its_enc_dict_tsan tests/data $(B)/its2_work
	./$(B)/test_its_enc_high_tsan tests/data

its2-fuzz: $(B)/fuzz_its_shard

# .ingot header and directory parsers under libFuzzer (tests/fuzz_ingot_header.c).
$(B)/fuzz_ingot_header: tests/fuzz_ingot_header.c $(LIB_SRC) $(HEADERS) | $(B)
	$(FUZZ_CC) $(subst -O2,,$(CFLAGS)) -g -O1 -fsanitize=fuzzer,address,undefined -o $@ \
	    tests/fuzz_ingot_header.c $(LIB_SRC) $(LDLIBS)

# Mode QUANT_GRID payload decoder under libFuzzer (tests/fuzz_ingot_grid.c, fuzz_ingot_grid.sh).
$(B)/fuzz_ingot_grid: tests/fuzz_ingot_grid.c $(LIB_SRC) $(HEADERS) | $(B)
	$(FUZZ_CC) $(subst -O2,,$(CFLAGS)) -g -O1 -fsanitize=fuzzer,address,undefined -o $@ \
	    tests/fuzz_ingot_grid.c $(LIB_SRC) $(LDLIBS)

grid-fuzz: $(B)/fuzz_ingot_grid

ingot-fuzz: $(B)/fuzz_ingot_header

$(B)/test_ingot_%: tests/test_ingot_%.c tests/ingot_test_files.h tests/ingot_walk_files.h \
                  $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

# Per-tensor SHA-256 of a .ingot's source file: build/bench_ingot_source_sha FILE.ingot SOURCE [match]
$(B)/bench_ingot_source_sha: tests/bench_ingot_source_sha.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

# CPU match decode speed on a payload-order prefix: build/bench_ingot_match_speed FILE.ingot THREADS
$(B)/bench_ingot_match_speed: tests/bench_ingot_match_speed.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

# Match-tensor dependency shape (on-device decode bounds): build/bench_ingot_match_deps FILE.ingot...
$(B)/bench_ingot_match_deps: tests/bench_ingot_match_deps.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

# The predict suite's integer-predictor tests again at -O0: contexts must not depend on the
# optimizer (both builds compare against the same golden hash).
$(B)/test_ingot_predict_O0: tests/test_ingot_predict.c tests/ingot_test_files.h $(LIB_SRC) \
                            $(HEADERS) | $(B)
	$(CC) $(subst -O2,-O0,$(CFLAGS)) -o $@ $< $(LIB_SRC) $(LDLIBS)

# The given-base suite with the prediction's rounding broken: decoding the normal build's file
# must fail (`test_ingot_given red`, after `test_ingot_given`).
$(B)/test_ingot_given_red: tests/test_ingot_given.c tests/ingot_test_files.h $(LIB_SRC) $(HEADERS) \
                           | $(B)
	$(CC) $(CFLAGS) -DINGOT_Q8_GIVEN_RED -o $@ $< $(LIB_SRC) $(LDLIBS)

# The source-grid suite with the decoder broken (1: first flag of every row flipped; 2: T one
# BF16 step up; 3: S / M one step): decoding the normal build's file must fail
# (`test_ingot_grid_redN red`, after `test_ingot_grid`).
$(B)/test_ingot_grid_red%: tests/test_ingot_grid.c tests/ingot_test_files.h $(LIB_SRC) $(HEADERS) \
                           | $(B)
	$(CC) $(CFLAGS) -DINGOT_Q8GRID_RED=$* -o $@ $< $(LIB_SRC) $(LDLIBS)

# Mutation sweep over the source-grid payloads under ASan + UBSan: make grid-asan
$(B)/test_ingot_grid_asan: tests/test_ingot_grid.c tests/ingot_test_files.h $(LIB_SRC) \
                           $(HEADERS) | $(B)
	$(CC) $(subst -O2,-O1,$(CFLAGS)) -g -fsanitize=address,undefined -fno-sanitize-recover=all \
	    -o $@ $< $(LIB_SRC) $(LDLIBS)

grid-asan: $(B)/test_ingot_grid_asan
	./$(B)/test_ingot_grid_asan
	./$(B)/test_ingot_grid_asan mutate 20000

# The walk's CPU reference with its waits removed: its interleaved walks must fail.
$(B)/test_ingot_cuda_walk_red: tests/test_ingot_cuda_walk.c tests/ingot_walk_files.h $(LIB_SRC) \
                               $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -DINGOT_CUDA_RED_NOWAIT -o $@ $< $(LIB_SRC) $(LDLIBS)

$(B)/test_ingot_match_O0: tests/test_ingot_match.c tests/ingot_test_files.h $(LIB_SRC) \
                          $(HEADERS) | $(B)
	$(CC) $(subst -O2,-O0,$(CFLAGS)) -o $@ $< $(LIB_SRC) $(LDLIBS)

# Decoding across tensors under ThreadSanitizer and ASan+UBSan: make parallel-tsan parallel-asan
$(B)/test_ingot_parallel_tsan: tests/test_ingot_parallel.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(subst -O2,,$(CFLAGS)) $(TSAN) -o $@ $< $(LIB_SRC) $(LDLIBS)

$(B)/test_ingot_parallel_asan: tests/test_ingot_parallel.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(subst -O2,,$(CFLAGS)) $(SAN) -o $@ $< $(LIB_SRC) $(LDLIBS)

parallel-tsan: $(B)/test_ingot_parallel_tsan
	mkdir -p $(B)/test_data
	./$(B)/test_ingot_parallel_tsan

parallel-asan: $(B)/test_ingot_parallel_asan
	mkdir -p $(B)/test_data
	./$(B)/test_ingot_parallel_asan

# SHA-256 again with the C rounds forced (on ARMv8 the default build uses the SHA-256
# instructions): both must give the shasum digests.
$(B)/test_ingot_sha256_portable: tests/test_ingot_sha256.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -DFT_SHA256_PORTABLE -o $@ $< $(LIB_SRC) $(LDLIBS)

# Coder benchmark on a real GGUF (not part of all / test): build/bench_ingot_qtensor FILE.gguf
$(B)/bench_ingot_qtensor: tests/bench_ingot_qtensor.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

# SHA-256 speed (the decoder's whole-file check): build/bench_ingot_sha256 [MIB] [REPS]
$(B)/bench_ingot_sha256: tests/bench_ingot_sha256.c $(ROOT)/tt/convert/ft_sha256.c | $(B)
	$(CC) $(CFLAGS) -o $@ $^

# Loader-style random-access decode speed: build/bench_ingot_reader FILE.ingot THREADS each|many
$(B)/bench_ingot_reader: tests/bench_ingot_reader.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

# The same with the source-grid decoder broken (INGOT_Q8GRID_RED, as test_ingot_grid_redN): on a
# real version 7 file it must fail.
$(B)/bench_ingot_reader_red%: tests/bench_ingot_reader.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -DINGOT_Q8GRID_RED=$* -o $@ $< $(LIB_SRC) $(LDLIBS)

# Plain size against block size on real experts: build/bench_ingot_plain_blocks FILE TENSOR [E]
$(B)/bench_ingot_plain_blocks: tests/bench_ingot_plain_blocks.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< $(LIB_SRC) $(LDLIBS)

test: $(TESTS) $(B)/ingot $(B)/test_its_zstd $(B)/test_its_container $(B)/test_its_shard_rw \
      $(B)/test_its_enc $(B)/test_its_enc_fast $(B)/test_its_enc_dict $(B)/test_its_enc_high
	./$(B)/test_its_zstd
	./$(B)/test_its_enc tests/data
	./$(B)/test_its_enc_fast tests/data
	mkdir -p $(B)/its2_work
	./$(B)/test_its_enc_dict tests/data $(B)/its2_work
	./$(B)/test_its_enc_high tests/data
	./$(B)/test_its_container tests/data $(B)/its2_work
	./$(B)/test_its_shard_rw tests/data $(B)/its2_work
	./$(B)/test_ingot_rans
	./$(B)/test_ingot_codec
	./$(B)/test_ingot_container
	./$(B)/test_ingot_red
	./$(B)/test_ingot_quant
	./$(B)/test_ingot_rows
	./$(B)/test_ingot_stream
	./$(B)/test_ingot_given
	./$(B)/test_ingot_given_red red
	./$(B)/test_ingot_grid
	./$(B)/test_ingot_grid_red1 red
	./$(B)/test_ingot_grid_red2 red
	./$(B)/test_ingot_grid_red3 red
	./$(B)/test_ingot_kquant
	./$(B)/test_ingot_predict
	./$(B)/test_ingot_predict_O0 contexts
	./$(B)/test_ingot_match
	./$(B)/test_ingot_match_O0 contexts
	./$(B)/test_ingot_roles
	./$(B)/test_ingot_header
	./$(B)/test_ingot_match_search
	./$(B)/test_ingot_sha256
	./$(B)/test_ingot_sha256_portable
	./$(B)/test_ingot_parallel
	./$(B)/test_ingot_cuda_reference
	./$(B)/test_ingot_cuda_walk
	! ./$(B)/test_ingot_cuda_walk_red > $(B)/test_ingot_cuda_walk_red.txt 2>&1
	./tests/test_ingot_cli.sh

clean:
	rm -rf $(B)

# ---- GPU decode on the K80 (bank only: nvcc 11.4, sm_37, libcuda) --------------------------
#   make -C ingot CC=gcc cuda       PTX, cubin (for SASS) and the GPU test
#   make -C ingot CC=gcc cuda-red   the same PTX with a planted bug (the GPU test must fail)
NVCC ?= /usr/local/cuda-11.4/bin/nvcc
CUDA_INC ?= /usr/local/cuda-11.4/include
NVCC_HOST_CC ?= gcc-11
NVCC_FLAGS := -arch=sm_37 -ccbin $(NVCC_HOST_CC) -Wno-deprecated-gpu-targets \
              -isystem $(ROOT)/cuda_kernels/nvcc_shim -I$(ROOT)
CUDA_DEVICE := cuda/ingot_cuda_kernels.cu cuda/ingot_cuda_device.h cuda/ingot_cuda_walk.h \
               cuda/ingot_cuda_walk_kernel.cuh

.PHONY: cuda cuda-red
cuda: $(B)/ingot_cuda.ptx $(B)/ingot_cuda.cubin $(B)/test_ingot_cuda_gpu $(B)/test_ingot_cuda_file \
      $(B)/test_ingot_cuda_walk_gpu $(B)/red/ingot_cuda_nowait.ptx $(B)/test_ingot_cuda_fc_match \
      $(B)/bench_ingot_cuda_experts $(B)/test_ingot_cuda_fc $(B)/test_ingot_cuda_fc_file
cuda-red: $(B)/red/ingot_cuda.ptx

$(B)/ingot_cuda.ptx: $(CUDA_DEVICE) | $(B)
	$(NVCC) -ptx $(NVCC_FLAGS) -o $@ $<

$(B)/ingot_cuda.cubin: $(CUDA_DEVICE) | $(B)
	$(NVCC) -cubin $(NVCC_FLAGS) -Xptxas -v -o $@ $< 2> $(B)/ingot_cuda.ptxas.txt

$(B)/red/ingot_cuda.ptx: $(CUDA_DEVICE) | $(B)
	mkdir -p $(B)/red
	$(NVCC) -ptx $(NVCC_FLAGS) -DINGOT_CUDA_RED_WORDS -DINGOT_CUDA_RED_SLOTS -o $@ $<

# The walk with per-item cycle counters (test_ingot_cuda_walk_gpu with INGOT_WALK_PROFILE=1)
$(B)/prof/ingot_cuda.ptx: $(CUDA_DEVICE) | $(B)
	mkdir -p $(B)/prof
	$(NVCC) -ptx $(NVCC_FLAGS) -DINGOT_CUDA_WALK_PROFILE -o $@ $<

# The walk with its waits removed (the GPU walk test must fail on it)
$(B)/red/ingot_cuda_nowait.ptx: $(CUDA_DEVICE) | $(B)
	mkdir -p $(B)/red
	$(NVCC) -ptx $(NVCC_FLAGS) -DINGOT_CUDA_RED_NOWAIT -o $@ $<

$(B)/test_ingot_cuda_walk_gpu: tests/test_ingot_cuda_walk_gpu.c tests/ingot_walk_files.h \
                               cuda/ingot_cuda_runtime.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -isystem $(CUDA_INC) -o $@ $< cuda/ingot_cuda_runtime.c $(LIB_SRC) \
	    $(LDLIBS) -lcuda

$(B)/test_ingot_cuda_gpu: tests/test_ingot_cuda_gpu.c tests/ingot_cuda_cases.h \
                          cuda/ingot_cuda_runtime.c $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -isystem $(CUDA_INC) -o $@ $< cuda/ingot_cuda_runtime.c $(LIB_SRC) \
	    $(LDLIBS) -lcuda

# foundry's dense matvecs (the baseline), built with foundry's own flags
$(B)/fc_cuda.o: $(ROOT)/cuda/fc_cuda.c $(ROOT)/cuda/fc_cuda.h $(ROOT)/cuda/fc_cuda_ptx.h | $(B)
	$(CC) -std=c11 -O2 -Wall -Wextra -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -I$(ROOT) -c -o $@ $<

$(B)/test_ingot_cuda_file: tests/test_ingot_cuda_file.c tests/ingot_cuda_baseline.c \
                           tests/ingot_cuda_baseline.h cuda/ingot_cuda_runtime.c $(B)/fc_cuda.o \
                           $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -isystem $(CUDA_INC) -o $@ $< tests/ingot_cuda_baseline.c \
	    cuda/ingot_cuda_runtime.c $(B)/fc_cuda.o $(LIB_SRC) $(LDLIBS) -lcuda -ldl

# Per-token expert decode on real MoE weights (slots vs fused vs fc_matvec_bf16)
$(B)/bench_ingot_cuda_experts: tests/bench_ingot_cuda_experts.c tests/ingot_cuda_baseline.c \
                               tests/ingot_cuda_baseline.h cuda/ingot_cuda_runtime.c \
                               $(B)/fc_cuda.o $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -isystem $(CUDA_INC) -o $@ $< tests/ingot_cuda_baseline.c \
	    cuda/ingot_cuda_runtime.c $(B)/fc_cuda.o $(LIB_SRC) $(LDLIBS) -lcuda -ldl

# Coded experts through fc_cuda (Pantheon's driver layer) against foundry's BF16 MoE kernels
$(B)/test_ingot_cuda_fc: tests/test_ingot_cuda_fc.c cuda/ingot_cuda_fc.c cuda/ingot_cuda_fc.h \
                         $(B)/fc_cuda.o $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< cuda/ingot_cuda_fc.c $(B)/fc_cuda.o $(LIB_SRC) $(LDLIBS) -ldl

# Match tensors at load through fc_cuda (the match lane: walks + partner pool)
$(B)/test_ingot_cuda_fc_match: tests/test_ingot_cuda_fc_match.c tests/ingot_walk_files.h \
                               cuda/ingot_cuda_fc.c cuda/ingot_cuda_fc.h $(B)/fc_cuda.o $(LIB_SRC) \
                               $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< cuda/ingot_cuda_fc.c $(B)/fc_cuda.o $(LIB_SRC) $(LDLIBS) -ldl

# A whole .ingot decoded at load through fc_cuda (ingot_fc_decode; PTX file or the embedded copy)
$(B)/test_ingot_cuda_fc_file: tests/test_ingot_cuda_fc_file.c cuda/ingot_cuda_fc.c cuda/ingot_cuda_fc.h \
                              $(B)/fc_cuda.o $(LIB_SRC) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -o $@ $< cuda/ingot_cuda_fc.c $(B)/fc_cuda.o $(LIB_SRC) $(LDLIBS) -ldl
