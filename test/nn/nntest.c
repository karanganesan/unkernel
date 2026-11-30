// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
/*
 * nntest: the guest's side of test/nn.test.ts (static aarch64 musl, built
 * there with zig cc together with nn/lib/kwnn.c). It checks what the
 * kernel's driver (drivers/accel/kwnn.c) promises through its ioctls,
 * which `kwbox nn test` (guest/src/kwnn.c) does not reach through the
 * library.
 *
 *   nntest ioctl [CPU]   the ioctls one by one: what they refuse, jobs not
 *                        waited for, replies that do not fit, buffers that
 *                        start and end inside pages, read-only memory,
 *                        buffer objects, files closed with jobs in
 *                        flight, events. Pinned
 *                        to CPU if given (on SMP another CPU than 0 hands
 *                        its jobs to CPU 0)
 *   nntest signal        waits interrupted by a timer's signal: every job
 *                        still runs once (the host counts them)
 *   nntest park OUT      holds a context and computes every 20 ms; when
 *                        that fails (a restored snapshot) it writes the
 *                        error and whether a new context works to OUT
 *   nntest cost          what a job that does nothing costs, without buffers
 *                        and with two of each kind and size (not a check)
 *   nntest pin CPU CMD [ARG...]
 *                        run CMD on CPU (the base's busybox has no taskset)
 *
 * Lines: "ok NAME", "FAIL NAME: why", then "done N failure(s)"; exit 1 if
 * any failed. test/nn.test.ts gives the host a FakeMl whose promises take
 * a few ms, so that a job is in flight when the next call comes.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/time.h>

#include "../../nn/lib/kwnn.h"
#include "../../nn/lib/kwnn_accel.h"

static int failures;

#define CHECK(name, cond, ...) do { \
	if (cond) { \
		printf("ok %s\n", name); \
	} else { \
		failures++; \
		printf("FAIL %s: ", name); \
		printf(__VA_ARGS__); \
		printf(" (errno %d %s)\n", errno, strerror(errno)); \
	} \
} while (0)

static int open_device(void)
{
	char path[64];

	if (!kwnn_available(path, sizeof(path)))
		return -1;
	return open(path, O_RDWR | O_CLOEXEC | O_NONBLOCK);
}

static int64_t now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

// Submit @cmd; returns the ioctl's result with the struct filled.
static int submit(int fd, struct drm_kwnn_submit *s, const char *cmd, struct drm_kwnn_buf *bufs, unsigned nbufs, char *reply, unsigned room, unsigned flags)
{
	*s = (struct drm_kwnn_submit){
		.cmd = (uintptr_t)cmd, .bufs = (uintptr_t)bufs, .reply = (uintptr_t)reply, .cmd_size = strlen(cmd), .nbufs = nbufs,
		.reply_size = room, .flags = flags,
	};
	return ioctl(fd, DRM_IOCTL_KWNN_SUBMIT, s);
}

// Wait for @job with a relative timeout in ms (< 0: for ever); the ioctl's result.
static int wait_job(int fd, struct drm_kwnn_wait *w, unsigned job, char *reply, unsigned room, int ms)
{
	int r;

	*w = (struct drm_kwnn_wait){ .reply = (uintptr_t)reply, .job = job, .reply_size = room,
		.timeout_ns = ms < 0 ? INT64_MAX : ms == 0 ? 0 : now_ns() + (int64_t)ms * 1000000 };
	do {
		r = ioctl(fd, DRM_IOCTL_KWNN_WAIT, w);
	} while (r < 0 && errno == EINTR);
	return r;
}

// A job with the wait flag, the wait ended by hand if a signal cut it short: 0 and the reply, or -1.
static int run(int fd, const char *cmd, struct drm_kwnn_buf *bufs, unsigned nbufs, char *reply, unsigned room)
{
	struct drm_kwnn_submit s;
	struct drm_kwnn_wait w;

	if (submit(fd, &s, cmd, bufs, nbufs, reply, room, DRM_KWNN_SUBMIT_WAIT))
		return -1;
	if (s.status == -EINPROGRESS) {
		if (wait_job(fd, &w, s.job, reply, room, -1))
			return -1;
		s.status = w.status;
		s.reply_len = w.reply_len;
	}
	if (s.status)
		return -1;
	reply[s.reply_len < room ? s.reply_len : room - 1] = 0;
	return strstr(reply, "\"ok\"") ? 0 : -1;
}

static int ioctl_main(void)
{
	static char reply[1 << 20], small[64];
	struct drm_kwnn_submit s;
	struct drm_kwnn_wait w;
	struct drm_kwnn_buf buf;
	int fd = open_device(), fd2, r;

	CHECK("open", fd >= 0, "no device");
	if (fd < 0)
		return 1;

	// The device says what it is.
	struct drm_kwnn_info info = { 0 };
	struct drm_kwnn_dev_query q = { .type = DRM_KWNN_DEV_QUERY_INFO };
	r = ioctl(fd, DRM_IOCTL_KWNN_DEV_QUERY, &q);
	CHECK("query: the size of the limits", !r && q.size == sizeof(info), "r %d size %u", r, q.size);
	q.pointer = (uintptr_t)&info;
	r = ioctl(fd, DRM_IOCTL_KWNN_DEV_QUERY, &q);
	CHECK("query: the limits", !r && info.version == 1 && info.max_cmd_size >= 65536 && info.max_bufs >= 16 && info.max_reply_size >= 65536,
	      "r %d version %u cmd %u bufs %u reply %u", r, info.version, info.max_cmd_size, info.max_bufs, info.max_reply_size);
	char text[256] = "";
	q = (struct drm_kwnn_dev_query){ .type = DRM_KWNN_DEV_QUERY_DESCRIPTION, .size = sizeof(text), .pointer = (uintptr_t)text };
	r = ioctl(fd, DRM_IOCTL_KWNN_DEV_QUERY, &q);
	CHECK("query: the description", !r && q.size == strlen(text) + 1 && q.size > 1, "r %d size %u text '%s'", r, q.size, text);
	q = (struct drm_kwnn_dev_query){ .type = 99 };
	CHECK("query: an unknown type", ioctl(fd, DRM_IOCTL_KWNN_DEV_QUERY, &q) < 0 && errno == EINVAL, "taken");

	// What a submit refuses.
	const char *ctx = "[{\"op\":\"context\"}]";
	r = submit(fd, &s, ctx, NULL, 0, reply, sizeof(reply), 4);
	CHECK("submit: an unknown flag", r < 0 && errno == EINVAL, "r %d", r);
	r = submit(fd, &s, "", NULL, 0, reply, sizeof(reply), 0);
	CHECK("submit: no commands", r < 0 && errno == EINVAL, "r %d", r);
	r = submit(fd, &s, ctx, NULL, 0, reply, 0, 0);
	CHECK("submit: no room for a reply", r < 0 && errno == EINVAL, "r %d", r);
	r = submit(fd, &s, ctx, NULL, 0, reply, info.max_reply_size + 1, 0);
	CHECK("submit: more room than the device gives", r < 0 && errno == EINVAL, "r %d", r);
	s = (struct drm_kwnn_submit){ .cmd = (uintptr_t)ctx, .cmd_size = info.max_cmd_size + 1, .reply = (uintptr_t)reply, .reply_size = 4096 };
	r = ioctl(fd, DRM_IOCTL_KWNN_SUBMIT, &s);
	CHECK("submit: a longer command stream than the device takes", r < 0 && errno == EINVAL, "r %d", r);
	s = (struct drm_kwnn_submit){ .cmd = 4096, .cmd_size = 16, .reply = (uintptr_t)reply, .reply_size = 4096 };
	r = ioctl(fd, DRM_IOCTL_KWNN_SUBMIT, &s);
	CHECK("submit: commands that are not memory", r < 0 && errno == EFAULT, "r %d", r);
	buf = (struct drm_kwnn_buf){ .ptr = (uintptr_t)reply, .size = 0, .flags = DRM_KWNN_BUF_READ };
	r = submit(fd, &s, ctx, &buf, 1, reply, 4096, 0);
	CHECK("submit: an empty buffer", r < 0 && errno == EINVAL, "r %d", r);
	buf = (struct drm_kwnn_buf){ .ptr = (uintptr_t)reply, .size = 16 };
	r = submit(fd, &s, ctx, &buf, 1, reply, 4096, 0);
	CHECK("submit: a buffer neither read nor written", r < 0 && errno == EINVAL, "r %d", r);
	buf = (struct drm_kwnn_buf){ .ptr = 0, .size = 16, .flags = DRM_KWNN_BUF_READ, .handle = 12345 };
	r = submit(fd, &s, ctx, &buf, 1, reply, 4096, 0);
	CHECK("submit: a buffer of an object that is not", r < 0 && errno == ENOENT, "r %d", r);
	buf = (struct drm_kwnn_buf){ .ptr = 4096, .size = 8192, .flags = DRM_KWNN_BUF_READ };
	r = submit(fd, &s, ctx, &buf, 1, reply, 4096, 0);
	CHECK("submit: a buffer that is not memory", r < 0 && errno == EFAULT, "r %d", r);
	void *ro = mmap(NULL, 8192, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	buf = (struct drm_kwnn_buf){ .ptr = (uintptr_t)ro, .size = 8192, .flags = DRM_KWNN_BUF_WRITE };
	r = submit(fd, &s, ctx, &buf, 1, reply, 4096, 0);
	CHECK("submit: read-only memory for the host to fill", r < 0 && errno == EFAULT, "r %d", r);

	// A job not waited for, then waited for.
	r = submit(fd, &s, ctx, NULL, 0, NULL, sizeof(reply), 0);
	CHECK("submit: not waited for", !r && s.job && s.status == -EINPROGRESS, "r %d job %u status %d", r, s.job, s.status);
	unsigned job = s.job;
	r = wait_job(fd, &w, job, small, sizeof(small), 0);
	CHECK("wait: no time, a job in flight", r < 0 && errno == ETIMEDOUT, "r %d", r);
	r = wait_job(fd, &w, job + 1000, reply, sizeof(reply), 0);
	CHECK("wait: a job that is not", r < 0 && errno == ENOENT, "r %d", r);
	fd2 = open_device();
	r = wait_job(fd2, &w, job, reply, sizeof(reply), 0);
	CHECK("wait: another file's job", fd2 >= 0 && r < 0 && errno == ENOENT, "r %d", r);
	memset(small, 'x', sizeof(small));
	r = wait_job(fd, &w, job, small, 16, -1);
	CHECK("wait: a reply longer than its room", !r && !w.status && w.reply_len > 1000 && !memcmp(small, "{\"ok\":[{", 8) && small[16] == 'x',
	      "r %d status %d len %u '%.16s'", r, w.status, w.reply_len, small);
	r = wait_job(fd, &w, job, reply, sizeof(reply), 0);
	CHECK("wait: a job taken before", r < 0 && errno == ENOENT, "r %d", r);

	// A graph through raw jobs: y = -x on 3 pages and a bit of bytes that start in the middle of a page.
	enum { N = 3 * 4096 + 1234 };
	char cmd[512];
	snprintf(cmd, sizeof(cmd),
		 "[{\"op\":\"builder\",\"id\":1},{\"op\":\"input\",\"b\":1,\"id\":2,\"name\":\"x\",\"desc\":{\"dataType\":\"int8\",\"shape\":[%d]}},"
		 "{\"op\":\"call\",\"b\":1,\"id\":3,\"name\":\"neg\",\"args\":[{\"$\":2}]},{\"op\":\"build\",\"b\":1,\"id\":4,\"outputs\":{\"y\":3}}]", N);
	r = run(fd, cmd, NULL, 0, reply, sizeof(reply));
	CHECK("a graph by raw jobs", !r, "%.200s", reply);
	int8_t *in = mmap(NULL, 16 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	int8_t *out = mmap(NULL, 16 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	int8_t *x = in + 4096 + 777, *y = out + 2 * 4096 + 4000;
	for (int i = 0; i < N; i++)
		x[i] = (int8_t)(i % 100);
	memset(out, 0x55, 16 * 4096);
	struct drm_kwnn_buf io[2] = {
		{ .ptr = (uintptr_t)x, .size = N, .flags = DRM_KWNN_BUF_READ }, { .ptr = (uintptr_t)y, .size = N, .flags = DRM_KWNN_BUF_WRITE },
	};
	const char *compute = "[{\"op\":\"compute\",\"graph\":4,\"inputs\":{\"x\":0},\"outputs\":{\"y\":1}}]";
	r = run(fd, compute, io, 2, reply, 4096);
	int same = 1;
	for (int i = 0; i < N; i++)
		same = same && y[i] == -(int8_t)(i % 100);
	CHECK("buffers that start and end inside pages", !r && same && y[-1] == 0x55 && y[N] == 0x55, "r %d same %d before %d after %d: %.100s", r, same, y[-1], y[N], reply);
	// Memory the host only reads may be read-only, and need not have been touched.
	mprotect(in, 16 * 4096, PROT_READ);
	r = run(fd, compute, io, 2, reply, 4096);
	CHECK("a read-only buffer for the host to read", !r && y[5] == -5, "r %d", r);
	int8_t *zeros = mmap(NULL, 16 * 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	io[0].ptr = (uintptr_t)zeros + 100;
	r = run(fd, compute, io, 2, reply, 4096);
	same = 1;
	for (int i = 0; i < N; i++)
		same = same && y[i] == 0;
	CHECK("pages never written (the zero page, many times)", !r && same, "r %d same %d", r, same);
	io[0].ptr = (uintptr_t)x;

	// Buffer objects: the device's memory, mapped, named in jobs by handle and offset.
	struct drm_kwnn_bo_create bc = { .size = 0 };
	CHECK("object: no size", ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &bc) < 0 && errno == EINVAL, "taken");
	bc = (struct drm_kwnn_bo_create){ .size = 4096, .flags = 1 };
	CHECK("object: an unknown flag", ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &bc) < 0 && errno == EINVAL, "taken");
	bc = (struct drm_kwnn_bo_create){ .size = (2ull << 30) };
	CHECK("object: more than the device gives", ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &bc) < 0 && errno == EINVAL, "taken");
	bc = (struct drm_kwnn_bo_create){ .size = 15 * 4096 + 1 };
	r = ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &bc);
	CHECK("object: made, in whole pages", !r && bc.handle && bc.size == 16 * 4096, "r %d handle %u size %llu", r, bc.handle, (unsigned long long)bc.size);
	struct drm_kwnn_bo_mmap_offset mo = { .handle = bc.handle + 99 };
	CHECK("object: the offset of one that is not", ioctl(fd, DRM_IOCTL_KWNN_BO_MMAP_OFFSET, &mo) < 0 && errno == ENOENT, "taken");
	mo = (struct drm_kwnn_bo_mmap_offset){ .handle = bc.handle };
	r = ioctl(fd, DRM_IOCTL_KWNN_BO_MMAP_OFFSET, &mo);
	CHECK("object: its offset", !r && mo.offset, "r %d", r);
	CHECK("object: no private mapping", mmap(NULL, bc.size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, mo.offset) == MAP_FAILED && errno == EINVAL, "mapped");
	int8_t *bo = mmap(NULL, bc.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mo.offset);
	same = bo != MAP_FAILED;
	for (unsigned i = 0; same && i < bc.size; i++)
		same = bo[i] == 0;
	CHECK("object: mapped, zeroed", same, "not");
	if (bo == MAP_FAILED)
		return 1;
	// The same graph, the input and the output two ranges of the object that start and end inside pages.
	enum { IN_AT = 777, OUT_AT = 8 * 4096 + 4000 };
	memset(bo, 0x66, bc.size);
	for (int i = 0; i < N; i++)
		bo[IN_AT + i] = (int8_t)(i % 100);
	struct drm_kwnn_buf bio[2] = {
		{ .ptr = IN_AT, .size = N, .flags = DRM_KWNN_BUF_READ, .handle = bc.handle },
		{ .ptr = OUT_AT, .size = N, .flags = DRM_KWNN_BUF_WRITE, .handle = bc.handle },
	};
	r = run(fd, compute, bio, 2, reply, 4096);
	same = 1;
	for (int i = 0; i < N; i++)
		same = same && bo[OUT_AT + i] == -(int8_t)(i % 100);
	CHECK("object: ranges of it as a job's buffers", !r && same && bo[OUT_AT - 1] == 0x66 && bo[OUT_AT + N] == 0x66, "r %d same %d: %.100s", r, same, reply);
	// One buffer in the object, the other the program's own.
	bio[1] = (struct drm_kwnn_buf){ .ptr = (uintptr_t)y, .size = N, .flags = DRM_KWNN_BUF_WRITE };
	memset(out, 0x55, 16 * 4096);
	r = run(fd, compute, bio, 2, reply, 4096);
	CHECK("object: with the program's memory in one job", !r && y[7] == -7 && y[N - 1] == -(int8_t)((N - 1) % 100) && y[N] == 0x55, "r %d", r);
	bio[1] = (struct drm_kwnn_buf){ .ptr = bc.size - N + 1, .size = N, .flags = DRM_KWNN_BUF_WRITE, .handle = bc.handle };
	r = submit(fd, &s, compute, bio, 2, reply, 4096, 0);
	CHECK("object: a range past its end", r < 0 && errno == EINVAL, "r %d", r);
	bio[1] = (struct drm_kwnn_buf){ .ptr = OUT_AT, .size = N, .flags = DRM_KWNN_BUF_WRITE, .handle = bc.handle };
	r = submit(fd2, &s, compute, bio, 2, reply, 4096, 0);
	CHECK("object: not another file's", r < 0 && errno == ENOENT, "r %d", r);
	// A job takes the object with it: the handle closed and the mapping gone while it runs.
	struct drm_kwnn_bo_create bc2 = { .size = 16 * 4096 };
	r = ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &bc2);
	bio[1].handle = bc2.handle;
	r = r || submit(fd, &s, compute, bio, 2, NULL, 4096, 0);
	struct drm_gem_close gc = { .handle = bc2.handle };
	r = r || ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
	r = r || wait_job(fd, &w, s.job, reply, 4096, -1) || w.status;
	CHECK("object: closed while a job fills it", !r, "r %d status %d", r, w.status);
	bio[1].handle = bc2.handle;
	r = submit(fd, &s, compute, bio, 2, reply, 4096, 0);
	CHECK("object: gone with its handle", r < 0 && errno == ENOENT, "r %d", r);
	// Its memory stays while it is mapped, whatever became of the handle.
	gc.handle = bc.handle;
	r = ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
	CHECK("object: mapped after its handle was closed", !r && bo[OUT_AT + 9] == -9, "r %d", r);
	munmap(bo, bc.size);
	// A large one: in blocks of 4 MiB, sorted, the bytes in their order.
	enum { BIG = 9 << 20 };
	struct drm_kwnn_bo_create big = { .size = 2 * BIG };
	r = ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &big);
	mo = (struct drm_kwnn_bo_mmap_offset){ .handle = big.handle };
	r = r || ioctl(fd, DRM_IOCTL_KWNN_BO_MMAP_OFFSET, &mo);
	uint8_t *bb = r ? MAP_FAILED : mmap(NULL, big.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mo.offset);
	CHECK("object: 18 MiB", !r && bb != MAP_FAILED, "r %d", r);
	if (bb != MAP_FAILED) {
		snprintf(cmd, sizeof(cmd),
			 "[{\"op\":\"builder\",\"id\":11},{\"op\":\"input\",\"b\":11,\"id\":12,\"name\":\"x\",\"desc\":{\"dataType\":\"uint8\",\"shape\":[%d]}},"
			 "{\"op\":\"call\",\"b\":11,\"id\":13,\"name\":\"identity\",\"args\":[{\"$\":12}]},{\"op\":\"build\",\"b\":11,\"id\":14,\"outputs\":{\"y\":13}}]", BIG);
		r = run(fd, cmd, NULL, 0, reply, sizeof(reply));
		for (unsigned i = 0; i < BIG; i++)
			bb[i] = (uint8_t)(i * 2654435761u >> 24);
		bio[0] = (struct drm_kwnn_buf){ .ptr = 0, .size = BIG, .flags = DRM_KWNN_BUF_READ, .handle = big.handle };
		bio[1] = (struct drm_kwnn_buf){ .ptr = BIG, .size = BIG, .flags = DRM_KWNN_BUF_WRITE, .handle = big.handle };
		r = r || run(fd, "[{\"op\":\"compute\",\"graph\":14,\"inputs\":{\"x\":0},\"outputs\":{\"y\":1}}]", bio, 2, reply, 4096);
		CHECK("object: 9 MiB through it and back", !r && !memcmp(bb, bb + BIG, BIG), "r %d: %.100s", r, reply);
		munmap(bb, big.size);
	}

	// Sixteen jobs at once with events; each event names a job, each job is taken once.
	enum { JOBS = 16 };
	unsigned jobs[JOBS], seen = 0;
	static int8_t outs[JOBS][N];
	int ok = 1;
	for (int i = 0; i < JOBS; i++) {
		io[1].ptr = (uintptr_t)outs[i];
		ok = ok && !submit(fd, &s, compute, io, 2, NULL, 4096, DRM_KWNN_SUBMIT_EVENT) && s.status == -EINPROGRESS;
		jobs[i] = s.job;
	}
	CHECK("events: sixteen jobs submitted", ok, "a submit failed");
	while (ok && seen != (1u << JOBS) - 1) {
		struct pollfd p = { .fd = fd, .events = POLLIN };
		struct drm_kwnn_event_done ev[4];
		if (poll(&p, 1, 10000) <= 0) {
			ok = 0;
			break;
		}
		ssize_t n = read(fd, ev, sizeof(ev));
		for (unsigned e = 0; n > 0 && e < n / sizeof(ev[0]); e++) {
			int which = -1;
			for (int i = 0; i < JOBS; i++)
				if (jobs[i] == ev[e].job)
					which = i;
			ok = ok && which >= 0 && !(seen & 1u << which) && ev[e].base.type == DRM_KWNN_EVENT_DONE && !ev[e].status;
			if (which >= 0)
				seen |= 1u << which;
			ok = ok && !wait_job(fd, &w, ev[e].job, reply, 4096, 0) && !w.status;
		}
	}
	for (int i = 0; ok && i < JOBS; i++)
		ok = outs[i][7] == -7 && outs[i][N - 1] == -(int8_t)((N - 1) % 100);
	CHECK("events: each job's event once, its result there", ok, "seen %x", seen);
	CHECK("events: none left", read(fd, reply, 64) < 0 && errno == EAGAIN, "an event more");

	// A second wait on a job that a wait is on cannot be shown with one thread; a job's id is free again once taken.
	// Files closed with jobs in flight: nothing is written afterwards, and the device goes on.
	for (int round = 0; round < 3; round++) {
		int f = open_device();
		r = run(f, ctx, NULL, 0, reply, sizeof(reply));
		r = r || run(f, cmd, NULL, 0, reply, sizeof(reply));
		memset(out, 0x33, 16 * 4096);
		io[1].ptr = (uintptr_t)y;
		for (int i = 0; i < 4; i++)
			r = r || submit(f, &s, compute, io, 2, NULL, 4096, i & 1 ? DRM_KWNN_SUBMIT_EVENT : 0);
		close(f);
		usleep(30000);
		ok = 1;
		for (int i = 0; i < N; i++)
			ok = ok && y[i] == 0x33;
		CHECK("a file closed with jobs in flight", !r && ok, "r %d, memory %s", r, ok ? "untouched" : "written after the close");
	}
	io[1].ptr = (uintptr_t)y;
	r = run(fd, compute, io, 2, reply, 4096);
	CHECK("the first file still works", !r && y[9] == -9, "r %d", r);
	close(fd2);
	close(fd);
	printf("done %d failure(s)\n", failures);
	return failures ? 1 : 0;
}

static volatile sig_atomic_t alarms;

static void on_alarm(int sig)
{
	alarms++;
}

static int signal_main(void)
{
	static char reply[65536];
	struct sigaction sa = { .sa_handler = on_alarm };
	struct itimerval tick = { { 0, 3000 }, { 0, 3000 } }, off = { { 0, 0 }, { 0, 0 } };
	int fd = open_device(), r, cut = 0, done = 0;
	enum { JOBS = 40 };

	CHECK("open", fd >= 0, "no device");
	if (fd < 0)
		return 1;
	r = run(fd, "[{\"op\":\"context\"}]", NULL, 0, reply, sizeof(reply));
	CHECK("context", !r, "%.100s", reply);
	// No SA_RESTART: a wait the timer interrupts comes back.
	sigaction(SIGALRM, &sa, NULL);
	setitimer(ITIMER_REAL, &tick, NULL);
	for (int i = 0; i < JOBS; i++) {
		struct drm_kwnn_submit s;
		struct drm_kwnn_wait w;
		char cmd[128];

		// Each job makes a tensor, which the host's promise delays.
		snprintf(cmd, sizeof(cmd), "[{\"op\":\"tensor\",\"id\":%d,\"desc\":{\"dataType\":\"float32\",\"shape\":[4]}}]", 100 + i);
		if (submit(fd, &s, cmd, NULL, 0, reply, 4096, DRM_KWNN_SUBMIT_WAIT))
			break;
		if (s.status == -EINPROGRESS) {
			cut++;
			if (wait_job(fd, &w, s.job, reply, 4096, -1) || w.status)
				break;
		} else if (s.status) {
			break;
		}
		done++;
	}
	setitimer(ITIMER_REAL, &off, NULL);
	CHECK("every job done", done == JOBS, "%d of %d", done, JOBS);
	CHECK("some waits were interrupted", cut > 0 && alarms > 0, "%d interrupted, %d signals", cut, (int)alarms);
	printf("interrupted %d of %d waits, %d signals\n", cut, JOBS, (int)alarms);
	// Had a job been submitted twice, its tensor's id would have been taken: the job would have failed above.
	close(fd);
	printf("done %d failure(s)\n", failures);
	return failures ? 1 : 0;
}

// What a job costs in the kernel and the host's submit call: jobs that do nothing, with buffers of each kind.
static int cost_main(void)
{
	static char reply[1 << 20];
	enum { RUNS = 2000 };
	int fd = open_device();
	const char *nothing = "[{\"op\":\"destroy\",\"ids\":[]}]";

	if (fd < 0 || run(fd, "[{\"op\":\"context\"}]", NULL, 0, reply, sizeof(reply))) {
		printf("no device\n");
		return 1;
	}
	struct drm_kwnn_bo_create bc = { .size = 32 << 20 };
	struct drm_kwnn_bo_mmap_offset mo = { 0 };
	if (ioctl(fd, DRM_IOCTL_KWNN_BO_CREATE, &bc))
		return 1;
	mo.handle = bc.handle;
	ioctl(fd, DRM_IOCTL_KWNN_BO_MMAP_OFFSET, &mo);
	char *bo = mmap(NULL, bc.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mo.offset);
	char *mem = mmap(NULL, 32 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (bo == MAP_FAILED || mem == MAP_FAILED)
		return 1;
	memset(mem, 1, 32 << 20);
	for (int kind = 0; kind < 2; kind++) {
		for (unsigned size = 0; size <= 16 << 20; size = size ? size * 16 : 4096) {
			struct drm_kwnn_buf bufs[2] = {
				{ .ptr = kind ? 0 : (uintptr_t)mem, .size = size, .flags = DRM_KWNN_BUF_READ, .handle = kind ? bc.handle : 0 },
				{ .ptr = kind ? 16 << 20 : (uintptr_t)mem + (16 << 20), .size = size, .flags = DRM_KWNN_BUF_WRITE, .handle = kind ? bc.handle : 0 },
			};
			int runs = size > 1 << 20 ? RUNS / 10 : RUNS;
			int64_t t0 = now_ns();

			if (!size && kind)
				continue;
			for (int i = 0; i < runs; i++)
				if (run(fd, nothing, bufs, size ? 2 : 0, reply, 256))
					return 1;
			printf("%-22s %8u bytes each: %7.1f us a job\n", !size ? "no buffers" : kind ? "2 of the device's" : "2 of the program's", size, (now_ns() - t0) / 1e3 / runs);
		}
	}
	return 0;
}

static int park_main(const char *out_path)
{
	char err[512];
	kwnn *nn = kwnn_open(NULL, err, sizeof(err));
	unsigned shape[] = { 2 };
	float x[2] = { 1, 2 }, y[2];
	const char *name = "y";

	if (!nn) {
		printf("no context: %s\n", err);
		return 1;
	}
	kwnn_builder *b = kwnn_builder_new(nn);
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);
	kwnn_operand o = kwnn_call(b, "neg", "[%o]", in);
	kwnn_graph *g = kwnn_build(b, &name, &o, 1);
	struct kwnn_io i0 = { "x", x, sizeof(x) }, o0 = { "y", y, sizeof(y) };
	if (!g || kwnn_compute(g, &i0, 1, &o0, 1)) {
		printf("no graph: %s\n", kwnn_error(nn));
		return 1;
	}
	printf("ready\n");
	fflush(stdout);
	while (!kwnn_compute(g, &i0, 1, &o0, 1))
		usleep(20000);
	FILE *f = fopen(out_path, "w");
	fprintf(f, "compute: %s\n", kwnn_error(nn));
	// The old file is of a device that is gone; a new one, if the new host has an accelerator, works.
	kwnn_close(nn);
	for (int i = 0; i < 100 && !kwnn_available(NULL, 0); i++)
		usleep(20000);
	nn = kwnn_open(NULL, err, sizeof(err));
	if (!nn) {
		fprintf(f, "again: %s\n", err);
	} else {
		b = kwnn_builder_new(nn);
		in = kwnn_input(b, "x", "float32", shape, 1);
		o = kwnn_call(b, "neg", "[%o]", in);
		g = kwnn_build(b, &name, &o, 1);
		fprintf(f, "again: %s\n", g && !kwnn_compute(g, &i0, 1, &o0, 1) && y[1] == -2 ? "a new context works" : kwnn_error(nn));
	}
	fclose(f);
	return 0;
}

static int pin(const char *cpu)
{
	cpu_set_t set;

	CPU_ZERO(&set);
	CPU_SET(atoi(cpu), &set);
	if (sched_setaffinity(0, sizeof(set), &set)) {
		perror("sched_setaffinity");
		return 1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	if (argc >= 2 && !strcmp(argv[1], "ioctl")) {
		if (argc > 2 && pin(argv[2]))
			return 1;
		return ioctl_main();
	}
	if (argc >= 4 && !strcmp(argv[1], "pin")) {
		if (pin(argv[2]))
			return 1;
		execvp(argv[3], argv + 3);
		perror(argv[3]);
		return 1;
	}
	if (argc == 2 && !strcmp(argv[1], "signal"))
		return signal_main();
	if (argc == 3 && !strcmp(argv[1], "park"))
		return park_main(argv[2]);
	if (argc == 2 && !strcmp(argv[1], "cost"))
		return cost_main();
	fprintf(stderr, "usage: nntest ioctl [CPU] | signal | park OUT | cost | pin CPU CMD [ARG...]\n");
	return 2;
}
