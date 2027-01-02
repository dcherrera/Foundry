# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
# cuda_kernels/Makefile — Compile CUDA kernels to PTX and embed as C strings
#
# Usage (on GPU server with CUDA 11.4):
#   make                  # Compile all .cu → .ptx → ../cuda/fc_cuda_ptx.h
#   make clean            # Remove .ptx files
#
# The generated fc_cuda_ptx.h is checked into git so foundry can build
# without nvcc on the development machine.

NVCC ?= /usr/local/cuda-11.4/bin/nvcc
ARCH = sm_37

# Phase 2 qwen35moe kernels added: matvec_q3k, rope, moe_routing.
# QK-RMSNorm lives inside normalization.cu (kernel fc_qk_rms_norm).
# SSM Gated-Delta-Net kernels live in ssm_gated_delta.cu (kernels
# fc_ssm_recurrence, fc_ssm_conv1d_silu, fc_ssm_gated_norm).
# On-die causal GQA flash attention lives in attention.cu (kernels
# fc_attn_qz_split, fc_attn_kv_append, fc_attn_flash_prefill).
# Hyper-connection residual mixer + combine (Qwen4) lives in hyper_conn.cu.
# Ingot's decode kernels (the submodule's third_party/ingot/ingot/cuda/) are embedded as ingot_decode for
# loaders on fc_cuda; ple_engram reads Ingot's row access decoder (ingot_q80r.h) from there too.
# Audio encoder kernels (LayerNorm+bias, GELU erf, bias, im2col, windowed attention) live in
# audio_encoder.cu, one .cuh per kernel; C references in ../cuda/fc_encoder_ref.c. Its im2col and
# bidirectional attention are general (VAE convs, DiT / VAE attention: head dim 64 / 128 / 512).
# Audio DiT / 1-D VAE kernels (im2col / col2im for Conv1d and ConvTranspose1d, FSQ dequant,
# f16 -> f32 widening) live in dit_audio.cu; C references in ../cuda/fc_dit_audio_ref.c.
# Vocoder / TTS kernels (1-D conv, instance norm + AdaIN, snake, Mish, LSTM, harmonic source,
# small STFT / iSTFT, rel-pos attention, CFG) live in vocoder_ops.cu, one .cuh per family;
# C references in ../cuda/fc_vocoder_ref.c, ../cuda/fc_vocoder_ref_seq.c and ../cuda/fc_vocoder_ref_aux.c.
# DiT / VAE kernels (modulate, gated add, SwiGLU, RoPE table, GroupNorm, upsample, Q8_0 -> f32)
# live in dit_ops.cu; C references in ../cuda/fc_dit_ref.c.
# Frame-interpolation kernels (resize, border warp, col2im 4x4 s2, pixel shuffle, conv epilogue,
# ResConv, sigmoid blend) live in rife_ops.cu; C references in ../cuda/fc_rife_ref.c.
# Dense F32/F16/BF16 matvecs with one warp per row (short rows) live in matvec_rows.cu.
# Tensor-parallel row gathers over dies on several boards (through mapped host memory) live in xboard.cu.
# IngotQuant dequant + matvec (packed superblocks read as stored) live in matvec_iq.cu; C reference in ../cuda/fc_iq_ref.c.
# The decode megakernel (megak_interp.cu) includes the kernel files whose bodies it runs.
KERNELS = elementwise normalization matvec_q8 matvec_q3k matvec_kquants rope moe_routing moe_expert_group ssm_gated_delta fused_layer topk_logits attention ple_engram qsa_decode qsa_prefill hyper_conn moe_q80h ingot_decode megak_interp audio_encoder dit_audio vocoder_ops dit_ops rife_ops matvec_rows xboard gemm_rows matvec_iq
PTX_FILES = $(KERNELS:=.ptx)
PTX_HEADER = ../cuda/fc_cuda_ptx.h

.PHONY: all clean megak-gen megak-red

all: $(PTX_HEADER)

# Compile .cu → .ptx
HOST_CC ?= gcc-11
# NVCCFLAGS_EXTRA: extra flags for an A/B build of a compile-time kernel gate,
# e.g. the division-free batched staging loop (matvec_nx_staging.cuh):
#   make NVCCFLAGS_EXTRA=-DFC_NX_STAGE_NESTED=1
# With no extra flags the regenerated header must come out byte-identical to the
# checked-in ../cuda/fc_cuda_ptx.h.
NVCCFLAGS_EXTRA ?=
# -isystem nvcc_shim: wrapper for sys/cdefs.h to fix glibc 2.39 vs nvcc 11.4
%.ptx: %.cu
	$(NVCC) -ptx -arch=$(ARCH) -ccbin $(HOST_CC) -Wno-deprecated-gpu-targets -isystem nvcc_shim $(NVCCFLAGS_EXTRA) -o $@ $<

INGOT_CUDA = ../third_party/ingot/ingot/cuda
ingot_decode.ptx: $(INGOT_CUDA)/ingot_cuda_kernels.cu $(INGOT_CUDA)/ingot_cuda_device.h \
                  $(INGOT_CUDA)/ingot_cuda_walk.h $(INGOT_CUDA)/ingot_cuda_walk_kernel.cuh

# Embed all .ptx files into a single C header
$(PTX_HEADER): $(PTX_FILES)
	@echo "Generating $(PTX_HEADER)..."
	@echo '/* SPDX-License-Identifier: AGPL-3.0-or-later */' > $(PTX_HEADER)
	@echo '/* Copyright (C) 2026 David (Corey) Herrera */' >> $(PTX_HEADER)
	@echo '/*' >> $(PTX_HEADER)
	@echo ' * fc_cuda_ptx.h — Auto-generated embedded PTX kernels' >> $(PTX_HEADER)
	@echo ' *' >> $(PTX_HEADER)
	@echo ' * DO NOT EDIT — regenerate with: cd cuda_kernels && make' >> $(PTX_HEADER)
	@echo ' * Compiled for $(ARCH) with CUDA 11.4' >> $(PTX_HEADER)
	@echo ' */' >> $(PTX_HEADER)
	@echo '' >> $(PTX_HEADER)
	@echo '#ifndef FC_CUDA_PTX_H' >> $(PTX_HEADER)
	@echo '#define FC_CUDA_PTX_H' >> $(PTX_HEADER)
	@echo '' >> $(PTX_HEADER)
	@for f in $(PTX_FILES); do \
		name=$$(echo $$f | sed 's/\.ptx//' | tr 'a-z' 'A-Z'); \
		echo "#define FC_PTX_HAVE_$$name 1" >> $(PTX_HEADER); \
		echo "static const char FC_PTX_$$name[] =" >> $(PTX_HEADER); \
		sed 's/\\/\\\\/g; s/"/\\"/g; s/^/    "/; s/$$/\\n"/' $$f >> $(PTX_HEADER); \
		echo '    ;' >> $(PTX_HEADER); \
		echo '' >> $(PTX_HEADER); \
	done
	@echo '#endif /* FC_CUDA_PTX_H */' >> $(PTX_HEADER)
	@echo "Generated $(PTX_HEADER) from $(PTX_FILES)"

clean:
	rm -f $(PTX_FILES) megak_interp_actldg.ptx megak_gen

# The megakernel's stale-read red (cuda/tests/test_megak.c argv[1]): __ldg kept inside the
# persistent kernel. Not embedded.
megak-red: megak_interp_actldg.ptx
megak_interp_actldg.ptx: megak_interp.cu
	$(NVCC) -ptx -arch=$(ARCH) -ccbin $(HOST_CC) -Wno-deprecated-gpu-targets -isystem nvcc_shim -DFC_MK_KEEP_LDG $(NVCCFLAGS_EXTRA) -o $@ $<

# moe_q80h.cu includes moe_expert_group.cu
moe_q80h.ptx: moe_expert_group.cu
ple_engram.ptx: $(INGOT_CUDA)/ingot_q80r.h
qsa_decode.ptx moe_routing.ptx attention.ptx: megak_shared.cuh
elementwise.ptx: xchg_post.cuh
ssm_gated_delta.ptx: ssm_gdn_fused.cuh
matvec_kquants.ptx matvec_q3k.ptx: matvec_nx_staging.cuh
audio_encoder.ptx: encoder_math.h encoder_layer_norm.cuh encoder_gelu_bias.cuh encoder_im2col.cuh fc_udiv.h encoder_attn_window.cuh
dit_audio.ptx: dit_audio_conv1d.cuh dit_audio_fsq.cuh dit_audio_f16.cuh dit_audio_im2col_cf.cuh
vocoder_ops.ptx: encoder_math.h vocoder_math.h vocoder_shapes.h vocoder_conv1d.cuh vocoder_instance_norm.cuh vocoder_elementwise.cuh vocoder_lstm.cuh vocoder_sinegen.cuh vocoder_stft.cuh vocoder_attn_relpos.cuh vocoder_aux.cuh vocoder_codec.cuh vocoder_snake_rows.cuh vocoder_affine_rows.cuh
dit_ops.ptx: encoder_math.h dit_math.h dit_elementwise.cuh dit_rope3.cuh dit_group_norm.cuh
rife_ops.ptx: encoder_math.h rife_math.h rife_resample.cuh rife_elementwise.cuh

# The megakernel compiles these kernel files as device functions (megak_prelude.cuh).
MEGAK_SRC = elementwise.cu normalization.cu rope.cu matvec_kquants.cu matvec_q3k.cu ssm_gated_delta.cu \
	hyper_conn.cu moe_routing.cu moe_expert_group.cu qsa_decode.cu attention.cu fused_layer.cu ple_engram.cu \
	megak_interp.cu
megak_interp.ptx megak_interp_actldg.ptx: megak_prelude.cuh megak_abi.h megak_reg.h megak_cases.cuh megak_shared.cuh \
	$(MEGAK_SRC) matvec_nx_staging.cuh moe_dedup_shx_staging.cuh kv_format.cuh kvq4_format.cuh \
	attention_prefill_g8.cuh attention_decode_rows.cuh attention_decode_fast.cuh $(INGOT_CUDA)/ingot_q80r.h

# The body registry (megak_reg.h, megak_cases.cuh) from the FC_MK_REG lines: host cc, no nvcc.
# Both outputs are checked in; regenerate after adding or changing a registration.
HOST_CC_GEN ?= cc
megak-gen:
	$(HOST_CC_GEN) -O1 -Wall -Wextra -o megak_gen megak_gen.c
	./megak_gen . $(MEGAK_SRC)
	rm -f megak_gen
