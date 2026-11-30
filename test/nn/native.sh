#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
# kwnn's library and tool for this machine, in $KW_BUILD/nn/native (default
# vendor/build/nn/native): libkwnn.so.1 with libkwnn.so beside it, and kwnn
# (guest/src/kwnn.c without its window: what `kwbox nn` is in the guest).
# There is no accelerator device here: KWNN_LINK names a host on a socket,
# which test/nn/relay.mjs serves (nn/PROTOCOL.md, The socket link).
#
#   test/nn/native.sh
#   node test/nn/relay.mjs -- vendor/build/nn/native/kwnn test
#   cc app.c -Inn/lib -Lvendor/build/nn/native -lkwnn      # a program of one's own
#
# Needs a C compiler ($CC, default cc) with the kernel's DRM headers
# (<drm/drm.h>: linux-libc-dev, kernel-headers).
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${KW_BUILD:-$root/vendor/build}/nn/native
mkdir -p "$out"
${CC:-cc} -O2 -Wall -fPIC -shared -Wl,-soname,libkwnn.so.1 "-Wl,--version-script=$root/nn/lib/kwnn.map" \
	-o "$out/libkwnn.so.1" "$root/nn/lib/kwnn.c" -lm -lpthread
ln -sf libkwnn.so.1 "$out/libkwnn.so"
${CC:-cc} -O2 -Wall -Wno-unused-function -o "$out/kwnn" "$root/guest/src/kwnn.c" "$root/nn/lib/kwnn.c" -lm -lpthread
echo "$out/kwnn"
