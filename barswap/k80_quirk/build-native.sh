#!/usr/bin/env bash
# Native build of the K80 BAR1-strap kernel on any x86-64 Ubuntu box (no Docker).
# Same steps as Dockerfile. Proven on Ubuntu 26.04 / 7.0.0-48.48: built on a 4-core
# i5 in ~25 min, installed on a 6x K80 BTC-S37, 12/12 dies up.
#
#   KSRC_VERSION=7.0.0-48.48 ./build-native.sh <target config> [target lsmod]
#
# KSRC_VERSION  Ubuntu kernel source version (target's /proc/version_signature).
# config        the target's /boot/config-<kabi>-generic (copy it over first).
# lsmod         optional: the target's `lsmod` output. Trims the build to the modules
#               the target loads (localmodconfig); usb-storage and uas are added so a
#               USB stick still works. Without it, the full Ubuntu config is built.
#
# Work tree and outputs go in out/ (gitignored): out/native/ holds the source,
# out/*.deb the linux-image + linux-headers packages.
set -euxo pipefail
cd "$(dirname "$0")"
here=$PWD
KSRC_VERSION=${KSRC_VERSION:?set KSRC_VERSION, e.g. 7.0.0-48.48}
config=$(realpath "${1:?pass the target kernel config}")
lsmod=${2:+$(realpath "$2")}

sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  ubuntu-dev-tools build-essential bc bison flex libssl-dev libelf-dev libdw-dev \
  kmod cpio rsync xz-utils zstd dpkg-dev debhelper fakeroot

mkdir -p out/native && cd out/native
ls -d linux-*/ >/dev/null 2>&1 || pull-lp-source linux "$KSRC_VERSION"
cd "$(ls -d linux-*/ | head -1)"
rm -rf debian
cp "$here/k80-strap-quirk.c" drivers/pci/k80-strap-quirk.c
grep -q k80-strap-quirk.o drivers/pci/Makefile || echo "obj-y += k80-strap-quirk.o" >> drivers/pci/Makefile
bash "$here/fix-bridge-sizing.sh"
cp "$config" .config
if [ -n "$lsmod" ]; then
  cp "$lsmod" ../lsmod.txt
  for m in usb_storage uas; do grep -q "^$m " ../lsmod.txt || echo "$m 0 0" >> ../lsmod.txt; done
  { yes "" || :; } | make LSMOD=../lsmod.txt localmodconfig   # yes dies of SIGPIPE; pipefail
fi
./scripts/config --set-str SYSTEM_TRUSTED_KEYS ""
./scripts/config --set-str SYSTEM_REVOCATION_KEYS ""
./scripts/config --disable MODULE_SIG
./scripts/config --disable DEBUG_INFO_BTF
./scripts/config --disable DEBUG_INFO --enable DEBUG_INFO_NONE
./scripts/config --disable LOCALVERSION_AUTO
./scripts/config --set-str LOCALVERSION "-k80strap"
make olddefconfig
make -j"$(nproc)" DPKG_FLAGS=-d bindeb-pkg
cp ../linux-image-*k80strap_*.deb ../linux-headers-*k80strap_*.deb "$here/out/"
ls -la "$here"/out/*.deb
