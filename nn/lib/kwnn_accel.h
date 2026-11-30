/* SPDX-License-Identifier: GPL-2.0-only WITH Linux-syscall-note */
/*
 * kwnn: the neural network accelerator of a unkernel instance, on the
 * JavaScript host's WebNN.
 *
 * Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
 *
 * A compute accelerator (/dev/accel/accel*, DRM driver name "kwnn") that
 * is there only while the host can make a WebNN context. Each open file
 * is one context of the host's. Work is submitted as jobs: a command
 * stream, opaque to the kernel (the host's messages, which the user-space
 * library writes: nn/PROTOCOL.md in unkernel), with buffers that the host
 * reads (constants, tensor data in) or fills (tensor data out), and room
 * for a reply. A buffer is any memory of the caller, or a range of a
 * buffer object: memory the device allocates and the caller maps, in
 * adjacent pages wherever it can be, which is what the host moves fastest.
 * A buffer must stay as it is until its job is done; the host may write
 * one it fills until then, also when the job's file has been closed.
 *
 * This copy is the kernel's include/uapi/drm/kwnn_accel.h, with drm.h found
 * as a system header.
 */
#ifndef _UAPI_KWNN_ACCEL_H
#define _UAPI_KWNN_ACCEL_H

#include <drm/drm.h>

#if defined(__cplusplus)
extern "C" {
#endif

/*
 * IOCTL IDs. Place new ioctls at the end, don't re-order, don't replace
 * or remove entries. Use the DRM_IOCTL_KWNN_xxx definitions.
 */
enum drm_kwnn_ioctl_id {
	/* Query device information. */
	DRM_KWNN_DEV_QUERY = 0,
	/* Submit a job, and optionally wait for it. */
	DRM_KWNN_SUBMIT,
	/* Wait for a job and take its reply. */
	DRM_KWNN_WAIT,
	/* Create a buffer object. */
	DRM_KWNN_BO_CREATE,
	/* The offset to mmap() a buffer object at. */
	DRM_KWNN_BO_MMAP_OFFSET,
};

/* What DRM_IOCTL_KWNN_DEV_QUERY answers. */
enum drm_kwnn_dev_query_type {
	/* struct drm_kwnn_info */
	DRM_KWNN_DEV_QUERY_INFO = 0,
	/* What the host says it is: a NUL-terminated string. */
	DRM_KWNN_DEV_QUERY_DESCRIPTION,
};

/* The limits of one job. */
struct drm_kwnn_info {
	/* The host interface's version (1). */
	__u32 version;
	/* The largest command stream, in bytes. */
	__u32 max_cmd_size;
	/* The most buffers a job may have. */
	__u32 max_bufs;
	/* The most room a job may leave for its reply, in bytes. */
	__u32 max_reply_size;
};

/*
 * With a NULL pointer, size is set to what the type needs. Otherwise at
 * most size bytes are written to pointer, and size is set to what was.
 */
struct drm_kwnn_dev_query {
	/* enum drm_kwnn_dev_query_type */
	__u32 type;
	__u32 size;
	__u64 pointer;
};

/* The host reads the buffer (a constant's or a tensor's data). */
#define DRM_KWNN_BUF_READ	(1 << 0)
/* The host fills the buffer (a tensor read back). */
#define DRM_KWNN_BUF_WRITE	(1 << 1)

/*
 * A buffer of a job, named in the commands by its index: size bytes at
 * ptr in the caller's memory (handle 0), or at the offset ptr of the
 * buffer object handle.
 */
struct drm_kwnn_buf {
	__u64 ptr;
	__u64 size;
	/* DRM_KWNN_BUF_* */
	__u32 flags;
	__u32 handle;
};

/* Wait for the job, as DRM_IOCTL_KWNN_WAIT without a timeout does. */
#define DRM_KWNN_SUBMIT_WAIT	(1 << 0)
/* Send a struct drm_kwnn_event_done to the file (read(), poll()) when the job is done. */
#define DRM_KWNN_SUBMIT_EVENT	(1 << 1)

/*
 * Jobs of one file run in the order they were submitted. status is 0
 * when the job is done and reply holds reply_len bytes: what the host
 * answered, which says if a command failed. It is -EINPROGRESS when the
 * job was not waited for, or the wait was interrupted (the job is not
 * submitted again: wait with DRM_IOCTL_KWNN_WAIT). Any other negative
 * errno: the job is done and there is no reply (-ENODEV: the host's
 * accelerator went away).
 */
struct drm_kwnn_submit {
	/* The command stream. */
	__u64 cmd;
	/* struct drm_kwnn_buf[nbufs] */
	__u64 bufs;
	/* Where the reply goes, with DRM_KWNN_SUBMIT_WAIT. */
	__u64 reply;
	__u32 cmd_size;
	__u32 nbufs;
	/* Room for the reply; the kernel keeps as much until the job is waited for. */
	__u32 reply_size;
	/* DRM_KWNN_SUBMIT_* */
	__u32 flags;
	/* Out: the job's id. */
	__u32 job;
	/* Out: bytes of the reply. */
	__u32 reply_len;
	/* Out. */
	__s32 status;
	__u32 pad;
};

/*
 * Wait for a job until timeout_ns (CLOCK_MONOTONIC, absolute; 0 does not
 * wait and INT64_MAX waits for ever), then take it: its reply is copied
 * and the job is gone, with what it held. -ETIMEDOUT when it is not done
 * in time, -ENOENT for a job that is not this file's.
 */
struct drm_kwnn_wait {
	__u64 reply;
	__s64 timeout_ns;
	__u32 job;
	/* Room at reply. */
	__u32 reply_size;
	/* Out: bytes of the reply (as many as fit are copied). */
	__u32 reply_len;
	/* Out: 0, or the negative errno the job ended with. */
	__s32 status;
};

/*
 * A buffer object of size bytes (rounded up to pages, at most 1 GiB),
 * zeroed. DRM_IOCTL_KWNN_BO_MMAP_OFFSET gives the offset to mmap() the
 * device's file at (MAP_SHARED); DRM_IOCTL_GEM_CLOSE drops the handle. The
 * memory lives while a handle, a mapping or a job has it.
 */
struct drm_kwnn_bo_create {
	/* In; out: the size it has. */
	__u64 size;
	/* Must be 0. */
	__u32 flags;
	/* Out. */
	__u32 handle;
};

struct drm_kwnn_bo_mmap_offset {
	__u32 handle;
	__u32 pad;
	/* Out. */
	__u64 offset;
};

/* A job submitted with DRM_KWNN_SUBMIT_EVENT is done: wait for it to take its reply. */
#define DRM_KWNN_EVENT_DONE	0x80000000

struct drm_kwnn_event_done {
	struct drm_event base;
	__u32 job;
	__s32 status;
};

#define DRM_IOCTL_KWNN_DEV_QUERY \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_KWNN_DEV_QUERY, struct drm_kwnn_dev_query)
#define DRM_IOCTL_KWNN_SUBMIT \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_KWNN_SUBMIT, struct drm_kwnn_submit)
#define DRM_IOCTL_KWNN_WAIT \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_KWNN_WAIT, struct drm_kwnn_wait)
#define DRM_IOCTL_KWNN_BO_CREATE \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_KWNN_BO_CREATE, struct drm_kwnn_bo_create)
#define DRM_IOCTL_KWNN_BO_MMAP_OFFSET \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_KWNN_BO_MMAP_OFFSET, struct drm_kwnn_bo_mmap_offset)

#if defined(__cplusplus)
}
#endif

#endif /* _UAPI_KWNN_ACCEL_H */
