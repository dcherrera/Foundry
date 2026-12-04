#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Make the IngotTS golden files in ingot/tests/data/ (committed; run again only to replace them on
# purpose, e.g. a new major version).  Payload: 12,000 bytes of generated documents (separator 0).
#   its_golden.txt           the payload
#   its_golden_raw.dict      4 KiB raw-content dictionary (generated text)
#   its_golden_zstd.dict     formatted dictionary trained by the zstd CLI, dictID 0x1234ABCD
#   its_golden_v1.its        v1 shard: 4 KiB blocks, each a zstd CLI -19 frame with that dictionary
#   its_golden_v2*.its       v2 shards at level 0: no dictionary, raw, formatted
# Needs the zstd CLI (dictionary training and the v1 frames only).
#   Usage: sh ingot/tests/make_its_golden.sh
set -eu
cd "$(dirname "$0")/.." || exit 2
T=build/its_v2_tool
D=tests/data
W=build/its_golden_work
command -v zstd >/dev/null || { echo "make_its_golden: needs the zstd CLI"; exit 1; }
[ -x "$T" ] || { echo "make_its_golden: build $T first (make -C ingot its2)"; exit 2; }
rm -rf "$W"
mkdir -p "$W/samples" "$D"
$T gen-docs 12000 1 0 "$D/its_golden.txt"
$T gen-docs 4096 2 256 "$D/its_golden_raw.dict"
i=0
while [ $i -lt 400 ]; do
    $T gen-docs $((200 + i * 7 % 800)) $((1000 + i)) 256 "$W/samples/s$i"
    i=$((i + 1))
done
zstd -q -f --train "$W"/samples/s* --maxdict=4096 --dictID=305441741 -o "$D/its_golden_zstd.dict"
$T cut "$D/its_golden.txt" 4096 0 "$W/b"
set --
for b in "$W"/b.???; do
    zstd -q -f -19 -D "$D/its_golden_zstd.dict" "$b" -o "$b.zst"
    set -- "$@" "$b" "$b.zst"
done
$T mkv1 "$D/its_golden_v1.its" 0 305441741 "$@"
rm -f "$D"/its_golden_v2*.its
$T pack0 "$D/its_golden.txt" "$D/its_golden_v2.its" 4096 0
$T pack0 "$D/its_golden.txt" "$D/its_golden_v2_raw.its" 4096 0 "$D/its_golden_raw.dict" 2
$T pack0 "$D/its_golden.txt" "$D/its_golden_v2_zstd.its" 4096 0 "$D/its_golden_zstd.dict" 1
rm -rf "$W"
ls -l "$D"
