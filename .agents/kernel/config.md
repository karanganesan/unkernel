# Kernel config

## Rules

- `arch/wasm/configs/kw_defconfig` is a hand-written list of explicit
  choices, and the last patch of the UP series. Never replace it with
  `savedefconfig` output. `kw_smp.config` adds the SMP options (smp.md).
- build.sh reruns `make kw_defconfig` (plus `kw_smp.config` for SMP)
  whenever a fragment is newer than `$KOUT/.config`, which overwrites any
  menuconfig change, and then checks that every option the fragments set is
  in `.config` as written, failing with the list otherwise. Kconfig drops
  options whose dependencies are not met without saying so, so check
  `$KOUT/.config` after a change.
- kwtest's `config:` check covers the options below.

## What is on, and why

- systemd: CGROUPS, NAMESPACES (UTS, IPC, PID, NET), KCMP, FANOTIFY,
  AUTOFS_FS, EXT4_FS_SECURITY (about 180 KiB).
- Cheap options tools probe for: CGROUP_PIDS, USER_NS (`unshare -r`,
  bubblewrap), CHECKPOINT_RESTORE (`/proc/PID/task/TID/children`), PSI
  (`/proc/pressure`), TASKSTATS with I/O accounting (`/proc/PID/io`),
  USERFAULTFD, IP_MULTICAST, the socket DIAGs (`ss` for unix, packet,
  netlink), BLK_DEV_LOOP with MIN_COUNT=0 (loops on demand through
  `/dev/loop-control`), TUN, MAGIC_SYSRQ with its passive handler
  (devices.md, kwinput). Together about 200 KB lowered (70 KB gzip) and
  25 KiB of RAM (2026-11-14).
- FUSE_FS for sshfs, rclone and AppImage (+129 KB raw, +48 KB gzip, 20 KiB
  RAM, 2026-11-14).
- VPNs and containers: policy routing (IP_ADVANCED_ROUTER with
  IP_MULTIPLE_TABLES: `ip rule`; tailscaled uses its table 52 and falls back
  to the main table without), VETH and DUMMY (built in, with DUMMY_NUMDUMMIES=0 so
  no `dummy0` link exists at boot: `ip link add NAME type dummy` makes one,
  as the SDK does for `tailscale0`); together +64 KB raw, +24 KB gzip, 20 KiB RAM, no new
  imports (2026-11-17). tailscaled runs on `/dev/net/tun` with
  `tailscale up --netfilter-mode=off` over relayed (DERP)
  connections; direct connections over UDP are untested.
- Docker's IPv4 bridge uses BRIDGE and the IPv4 nf_tables configuration
  with the xtables compatibility layer for Debian's `iptables-nft`
  filter, conntrack and NAT rules (kernel/guest.md). Defaults Docker does
  not use are off: NETFILTER_INGRESS and NETFILTER_EGRESS (hooks for nft's
  netdev family), NF_CT_PROTO_SCTP and BRIDGE_IGMP_SNOOPING.
  NETFILTER_ADVANCED stays on: without it the matches and targets that
  default to m when it is off would be built in.
  NF_CONNTRACK_HASHSIZE=1024 (a patch of ours; 0 sizes from RAM) fixes
  the conntrack and NAT hash tables, which built-in conntrack allocates
  at boot also without rules, at 8 KiB each instead of 1/16384 of RAM
  (512 KiB each above 1 GiB, as on the page's 2 GiB default);
  nf_conntrack_max is 8192. Together they add 472,284 bytes to
  `vmlinux32.wasm` (164,524 bytes with `gzip -n -9`), no imports, one
  Wasm page to the minimum of `env.memory` (170 to 171), and 120-180 KiB
  of RAM after boot at 512 MiB to 2 GiB (2026-11-28, LLVM 22.1.8 and
  Binaryen 133).
- OVERLAY_FS without optional features (data-disk.md; +116 KiB, 43 KiB
  gzip), the devices (devices.md), 9p (devices.md).
- kwvirtio with DRM, DRM_VIRTIO_GPU and DRM_VIRTIO_GPU_KMS (devices.md),
  without fbdev emulation, the panic screen or any other virtio transport
  or driver: +660 KB lowered (7,876,477 to 8,536,718 bytes), +217 KB gzip
  (2,574,915 to 2,791,683), +689 KB wasm64 (2026-11-21). Most of it is
  the DRM core and the KMS helpers (drm_edid alone about 100 KB of
  objects). What DRM brings for hardware displays is off, each through an
  option a generic patch adds (81 KB lowered, 30 KB gzip together): I2C
  (DRM_DDC), the HDMI infoframe library (DRM_HDMI_INFOFRAMES),
  DRM_PANEL_BRIDGE and NET_DEVMEM. What is left needs changes in DRM core
  (SYNC_FILE, 3.7 KB) or is always built (drm_bridge.o); the kernel links
  without garbage collection, so unused helpers of a compiled object
  stay. No new imports but the transport's nine.
- EROFS_FS for a distro's read-only root image on kwblk: zstd, xattrs
  with POSIX ACLs and `security.*`, file-backed mounts; MISC_FILESYSTEMS
  is on for it, nothing else in that menu. +189 KB raw, +70 KB gzip (zstd
  alone +102 KB, +35 KB), no RAM, no new imports (2026-11-19). lz4, which
  EROFS_FS_ZIP always brings, does not work: erofs maps scattered pages
  with `vm_map_ram`/`vmap`, which VMALLOC_FLAT cannot, so lz4 files read
  as ENOMEM and an lz4 image with big pclusters (`mkfs.erofs -C`) does
  not mount. microLZMA (EROFS_FS_ZIP_LZMA, which brings XZ_DEC) is on:
  `mkfs.erofs -zlzma` images mount and read, with 4 KiB and 64 KiB
  clusters.
- SQUASHFS for AppImage, snap and live images: xattrs and every
  compressor the kernel has (zlib, lz4, lzo, xz, zstd; xz and zstd reuse
  the decompressors erofs brings). Images from `mksquashfs -comp` with
  each mount and read. With erofs's microLZMA: +61,468 bytes lowered
  (9,929,148 to 9,990,616), +23,440 gzip -n -9 (3,294,505 to 3,317,945),
  no new imports, the same RAM available at boot at 2 GiB (2026-11-29,
  LLVM 22.1.8 and Binaryen 133). BTRFS_FS would add 1.73 MB lowered (621
  KB gzip; btrfs about 1 MB of code, the zstd compressor it selects 410
  KB) and 28 ms of boot (the raid6 benchmark 24 ms, the xor speed check
  4.5 ms); it is off.
- Images of other systems' disks: MSDOS_FS and VFAT_FS (UTF-8 names by
  default), EXFAT_FS, ISO9660_FS with JOLIET and ZISOFS, the NLS tables
  CODEPAGE_437 and ISO8859_1 (FAT's defaults) and UTF8, which is
  NLS_DEFAULT (Joliet's names). An MBR image with FAT32 and ext4
  partitions, a GPT image with an EFI system partition, exFAT written in
  the guest (fsck clean on the host) and a Rock Ridge, Joliet and zisofs
  ISO mount and read. +199,988 bytes lowered (9,990,616 to 10,190,604),
  +77,671 gzip -n -9 (3,317,945 to 3,395,616), no new imports, 36 KiB
  less RAM available at boot at 2 GiB (2026-11-29). Measured on the same
  base and off: UDF_FS +94 KB lowered (+37 KB gzip), HFSPLUS_FS +118 KB
  (+47 KB), NTFS3_FS +229 KB (+96 KB; ntfs-3g runs on FUSE).
- kwcam (devices.md): MEDIA_SUPPORT, MEDIA_SUPPORT_FILTER with every
  media category off and MEDIA_SUBDRV_AUTOSELECT off, VIDEO_KWCAM (which
  selects VIDEO_DEV and VIDEOBUF2_DMA_CONTIG): the V4L2 core, videobuf2 and
  the driver, no media controller, I2C or other media driver. +241,030
  bytes lowered (8,771,999 to 9,013,029), +83,017 gzip -n -9 (2,903,918 to
  2,986,935), +259,726 wasm64, one Wasm page to the minimum of
  `env.memory` (171 to 172), 64 KiB less RAM available at boot at 512 MiB
  and 2 GiB, three new imports (`wasm_driver_camera_*`) (2026-11-29, LLVM
  22.1.8 and Binaryen 133). With the categories on (CAMERA, PLATFORM) the
  media controller comes along, and the filter's ancillary autoselection
  brings I2C and I2C_MUX (+43 KB lowered). Its H.264 and controls need
  no option (the V4L2 control core is VIDEO_DEV's): +2,364 bytes lowered
  (9,015,334 to 9,017,698), +1,059 gzip -n -9, no new import
  (2026-11-29).
- kwbt (devices.md): BT with its defaults BT_BREDR, BT_LE and
  BT_LE_L2CAP_ECRED, and BT_KWBT; BT selects CRYPTO with ECDH (KPP, ECC)
  and the AES library for SMP, which turn the crypto API on (it was off).
  +588,695 bytes lowered (9,058,407 to 9,647,102), +193,396 gzip -n -9
  (3,003,492 to 3,196,888), 40 KiB less RAM available at boot at 512 MiB,
  eight new imports (`wasm_driver_bt_*`) (2026-11-29, clang 22.1.8).
  BT_BREDR off would save 14,008 bytes lowered (3,678 gzip). RFCOMM, BNEP,
  HIDP, UHID, RFKILL and the AF_ALG user APIs are off (devices.md, kwbt).
- kwusb (devices.md): USB_SUPPORT, USB (usbcore with usbfs, the hub
  driver; it selects NLS for string descriptors and GENERIC_ALLOCATOR),
  USB_KWUSB_HCD, USB_SERIAL with FTDI_SIO, CP210X, CH341 and PL2303; the
  menus USB_NET_DRIVERS and SND_USB off. +281,826 bytes lowered (9,058,407
  to 9,340,233), +95,733 gzip -n -9 (3,003,492 to 3,099,225), +307,521
  wasm64, two Wasm pages to the minimum of `env.memory` (172 to 174), 92
  KiB less RAM available at boot at 2 GiB, seven new imports
  (`wasm_driver_usb_*`) (2026-11-29, LLVM 22.1.8 and Binaryen 133). Of the
  objects, usbcore is about 257 KB, the four serial drivers with
  usbserial 126 KB, kwusb 15 KB.
- kwnn (devices.md): DRM_ACCEL (the compute accelerator class, one file
  on DRM, which virtio-gpu has on already) and DRM_ACCEL_KWNN; seven new
  imports (`wasm_driver_nn_*`).
- COREDUMP (ELF_CORE follows): the notes come from the ptrace regsets
  (`CORE_DUMP_USE_REGSET`, as arm64), so `gdb prog core` works; +23.5 KB
  lowered (8,553,809 to 8,577,327 bytes), +9.1 KB gzip, +25 KB wasm64,
  4 KiB of RAM, no new imports (2026-11-23).
- `FRAME_WARN=3072`: clang's wasm backend gives each variadic call its own
  16-byte stack slot (`snmp_seq_show` 2304 bytes, all others under 1024).
  The kernel builds without warnings; keep it that way.

## What is off

- BPF_SYSCALL, KEYS, IPV6, modules, swap and kallsyms are
  off. SECCOMP and SECCOMP_FILTER are on (filters run on the BPF
  interpreter; syscalls a filter always allows skip it).
- IKCONFIG/IKCONFIG_PROC: clang crashes on `kernel/configs.o`.

Measured 2026-11-14, one per build (base `vmlinux32.wasm` 6.83 MB raw,
2.21 MB gzip -9; RAM from the boot "Memory:" line); remeasure if the tree
has moved a lot:

| Option(s) | raw | gzip | RAM | enables / checked |
| --- | ---: | ---: | ---: | --- |
| KEYS | +64 KB | +24 KB | 4 KiB | keyctl (systemd's other ENOSYS), cryptsetup |
| SWAP + ZRAM (lzo-rle) | +96 KB | +36 KB | 4 KiB | swap for 256 MiB phones; 64 MiB zram swapon worked |
| TLS + CRYPTO_CHACHA20POLY1305 | +181 KB | +66 KB | 40 KiB | kTLS works, but curl, Node, Go, rustls, BoringSSL and busybox wget never use it |
| IO_URING | +192 KB | +71 KB | 16 KiB | liburing, PostgreSQL |
| IPV6 | +467 KB | +170 KB | 52 KiB | `::1` ping worked; out of scope for now |
| BPF_SYSCALL + CGROUP_BPF | +903 KB | +313 KB | 112 KiB | `docker run` (runc/crun device cgroup) worked with it |

## Measuring an option

Copy a built `$KOUT`, append the option to its `.config`, run `make
olddefconfig` and `vmlinux` with build.sh's make variables, lower it, and
compare sizes. Also diff the module's imports against the base build: a
new unresolved import (one the arch lacks) traps when it is called.
