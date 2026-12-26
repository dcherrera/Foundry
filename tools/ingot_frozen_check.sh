#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Foundry's ingot/ is the frozen record of Ingot up to its move to github.com/dcherrera/Ingot
# (third_party/ingot). Nothing may change it: HEAD's ingot/ tree must equal the tree id in
# tools/ingot_frozen.tree.
#
#   tools/ingot_frozen_check.sh [BASE]
#
# BASE (CI: the PR's base branch): the recorded id is read from BASE's tools/ingot_frozen.tree
# when BASE has one, so a change can't edit ingot/ and the record together. Run it locally
# before opening a pull request; CI runs the same script.

set -eu

cd "$(git rev-parse --show-toplevel)"

record=tools/ingot_frozen.tree
base=${1:-}
if [ -n "$base" ] && git cat-file -e "$base:$record" 2>/dev/null; then
	src="$base:$record"
	text=$(git show "$src")
else
	src=$record
	text=$(cat "$record")
fi
want=$(printf '%s\n' "$text" | sed -n 's/^\([0-9a-f]\{40\}\)\( .*\)\{0,1\}$/\1/p' | head -n 1)
if [ -z "$want" ]; then
	echo "ingot-frozen-check: no tree id in $src" >&2
	exit 1
fi
have=$(git rev-parse HEAD:ingot)
if [ "$have" != "$want" ]; then
	echo "ingot-frozen-check: FAIL, ingot/ is frozen (tree $want, $src); HEAD has $have." >&2
	echo "                    Ingot changes go to github.com/dcherrera/Ingot; Foundry bumps third_party/ingot." >&2
	git diff --stat "$want" "$have" >&2 || true
	exit 1
fi
echo "ingot-frozen-check: ok (ingot/ tree $want)"
