#!/usr/bin/env bash
# Restore 6.8's PCI bridge-window rounding in a kernel tree that sized windows tighter.
#
# Why: 7.0's pbus_size_mem() rounds a bridge memory window to win_align (1 MB), not to
# its head alignment as 6.8 did. With the quirk a die is BAR1 256 MB + BAR3 32 MB =
# 288 MB with 256 MB alignment, so each PLX downstream port gets a 288 MB window that
# must start 256 MB-aligned. The card's parent window is the bare sum (576 MB), and the
# second die's window would start 512 MB in: "bridge window ... can't assign; no space",
# then RmInitAdapter (0x22:0xffff:667) on every second die. Rounding to min_align gives
# each die 512 MB and each card 1 GB, and both dies fit.
#
# Usage: run from the top of a kernel source tree. A no-op on trees that already round
# to min_align (6.8); fails loudly if the code looks like neither.
set -euo pipefail
f=drivers/pci/setup-bus.c
call='size0 = calculate_memsize(size, realloc_head ? 0 : add_size,'

if grep -qF "$call" "$f"; then
    sed -i "/$call/{n;s/0, win_align);/0, min_align);/}" "$f"     # BRE: ( and ? are literal
    grep -A1 -F "$call" "$f" | grep -q '0, min_align);' || { echo "fix-bridge-sizing: patch did not apply to $f" >&2; exit 1; }
    echo "fix-bridge-sizing: $f rounds bridge windows to min_align"
elif grep -q 'calculate_memsize(size, min_size, 0, 0, resource_size(b_res), min_align)' "$f"; then
    echo "fix-bridge-sizing: $f already rounds to min_align (6.8-style), nothing to do"
else
    echo "fix-bridge-sizing: unrecognized pbus_size_mem() in $f; check the window rounding by hand" >&2
    exit 1
fi
