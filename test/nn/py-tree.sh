#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
# A Python for the base shell, for test/nn.test.ts's check of the Python
# binding (nn/py/kwnn.py) without a distro image and without a network in
# the guest: Alpine's python3 package and what it depends on (aarch64,
# musl), fetched here and unpacked into one directory, which the test
# mounts over 9p and starts with the tree's own loader.
#
#   test/nn/py-tree.sh [DIR]    default: vendor/build/nn/py (the packages
#                               are kept in vendor/downloads/alpine-py)
#
# In the guest, with DIR at /mnt/py:
#   /mnt/py/lib/ld-musl-aarch64.so.1 --library-path /mnt/py/usr/lib:/mnt/py/lib /mnt/py/usr/bin/python3 ...
# with PYTHONHOME=/mnt/py/usr.
#
# The packages are the current ones of the pinned Alpine release's main
# repository, named by its index; nothing of them runs on this host.
set -euo pipefail
. "$(cd "$(dirname "$0")/../.." && pwd)/kernel/tools/env.sh"   # root, vendor, build
ALPINE=3.24
repo="https://dl-cdn.alpinelinux.org/alpine/v$ALPINE/main/aarch64"
out="${1:-$build/nn/py}"
dl="$vendor/downloads/alpine-py"
mkdir -p "$dl"
curl -fsSL -o "$dl/APKINDEX.tar.gz" "$repo/APKINDEX.tar.gz"
tar -xzf "$dl/APKINDEX.tar.gz" -C "$dl" APKINDEX 2>/dev/null
# python3 and everything it needs: package names and what they provide (so:, cmd:, pc:).
python3 -I - "$dl/APKINDEX" python3 > "$dl/list" <<'EOF'
import re, sys
pkgs, provides = {}, {}
for block in open(sys.argv[1], encoding="utf-8").read().split("\n\n"):
    f = dict(l.split(":", 1) for l in block.splitlines() if ":" in l[:2])
    if "P" not in f:
        continue
    pkgs[f["P"]] = f
    for p in f.get("p", "").split():
        provides.setdefault(re.split(r"[<>=~]", p)[0], f["P"])
want, seen = sys.argv[2:], []
while want:
    name = want.pop()
    name = re.split(r"[<>=~]", name)[0]
    if name.startswith("!"):
        continue
    pkg = name if name in pkgs else provides.get(name)
    if not pkg:
        sys.exit(f"py-tree: nothing provides {name}")
    if pkg in seen:
        continue
    seen.append(pkg)
    want += pkgs[pkg].get("D", "").split()
for p in sorted(seen):
    print(f"{p}-{pkgs[p]['V']}.apk")
EOF
rm -rf "$out"
mkdir -p "$out"
while read -r apk; do
	case "$apk" in */* | .*) echo "py-tree: a bad package name $apk" >&2; exit 1 ;; esac
	[ -s "$dl/$apk" ] || curl -fsSL -o "$dl/$apk" "$repo/$apk"
	# An apk is gzipped tar segments (signature, control, data): the data's files, without apk's own.
	tar -xzf "$dl/$apk" -C "$out" --exclude='.PKGINFO' --exclude='.SIGN.*' --exclude='.pre-*' --exclude='.post-*' --exclude='.trigger' 2>/dev/null
done < "$dl/list"
[ -x "$out/usr/bin/python3" ] || [ -L "$out/usr/bin/python3" ] || { echo "py-tree: no python3 in $out" >&2; exit 1; }
echo "python tree: $out ($(wc -l < "$dl/list") packages, $(du -sm "$out" | cut -f1) MiB)"
