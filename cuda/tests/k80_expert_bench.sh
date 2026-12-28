#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# K80 expert decode, one die (scheduler job, --k80 1): build the PTX and GPU tools, the GPU test
# and the fc_cuda expert path (must pass), both again on the red PTX (must fail), then the expert
# bench on real MoE weights.
#   bash cuda/tests/k80_expert_bench.sh OUT_DIR SHARD.safetensors LAYER_PREFIX [EXPERTS]
# Run from the foundry root (with the third_party/ingot submodule). OUT_DIR/DONE holds the exit
# codes when it ends.
set -u
out=$1 shard=$2 layer=$3 experts=${4:-32}
mkdir -p "$out"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.mem,clocks.applications.graphics,temperature.gpu \
    --format=csv > "$out/clocks.txt" 2>&1
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} commit $(git rev-parse --short HEAD 2>/dev/null)" \
    >> "$out/clocks.txt"
if ! { make -C third_party/ingot/ingot CC=gcc cuda cuda-red && make CC=gcc ingot-fc-gpu; } \
        > "$out/build.log" 2>&1; then
    echo "build=failed" > "$out/DONE"
    exit 1
fi
I=third_party/ingot/ingot/build B=build/ingot_fc
$I/test_ingot_cuda_gpu $I/ingot_cuda.ptx > "$out/gpu.log" 2>&1
gpu=$?
$I/test_ingot_cuda_gpu $I/red/ingot_cuda.ptx > "$out/gpu_red.log" 2>&1
red=$?
$B/test_ingot_cuda_fc $I/ingot_cuda.ptx > "$out/fc.log" 2>&1
fc=$?
$B/test_ingot_cuda_fc $I/red/ingot_cuda.ptx > "$out/fc_red.log" 2>&1
fc_red=$?
$B/bench_ingot_cuda_experts $I/ingot_cuda.ptx "$shard" "$layer" "$experts" \
    > "$out/experts.tsv" 2> "$out/experts.err"
bench=$?
echo "gpu=$gpu red=$red fc=$fc fc_red=$fc_red bench=$bench" > "$out/DONE"
