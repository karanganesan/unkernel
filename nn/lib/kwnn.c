// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// libkwnn: the user-space driver of kwnn (kwnn.h). It finds the
// accelerator as Mesa finds an NPU (the /dev/accel node whose DRM driver
// is "kwnn"), makes one context for each open file, and turns calls into
// the host's command stream (nn/PROTOCOL.md): JSON messages in jobs, with
// the caller's memory as the jobs' buffers.
//
// Nothing here names an operation, a data type or an option. Builder calls
// go by name with their arguments as JSON; what a context has (operations,
// each data type's size, limits) is what its "context" message answered.
//
// Builder calls are not sent one by one: they collect in a job that goes
// with the next describe or build, or when it is full. A constant's data is
// read during kwnn_constant(), as WebNN's constant() reads it: a small one
// is copied into the job, a large one goes at once, as a buffer of a job
// that carries what had collected before it.
//
// A job's buffers are the caller's memory as it is: the kernel pins its
// pages for the job. Memory from kwnn_alloc() is a buffer object of the
// device, mapped: jobs name it by handle, nothing is pinned for them, and
// its pages are adjacent wherever the device could have them, which the
// host reads and fills in place.
//
//   KWNN_DEVICE   the device file (default: the first /dev/accel/accel*
//                 whose driver is kwnn)
//   KWNN_OPTIONS  MLContextOptions (JSON) for kwnn_open(NULL)
//   KWNN_DEBUG    1: every job and its reply on stderr, with the ms since the context was opened

#define _GNU_SOURCE
#include "kwnn.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "kwnn_accel.h"

#define STREAM_VERSION 1
// A constant up to this size is copied into the job that collects; a larger one is sent at once.
#define SMALL_CONSTANT 65536
// Room for the reply of a job that answers little (an error's text fits).
#define SMALL_REPLY 4096
// A constant larger than this goes in parts (the kernel pins at most 1 GiB for a job).
#define PART_MAX ((size_t)512 << 20)

// ---------------------------------------------------------------------------
// Text: a growing buffer, and JSON into it.

struct sbuf {
	char *p;
	size_t n, cap;
	int oom;
};

static void sb_room(struct sbuf *s, size_t more)
{
	if (s->oom || s->n + more + 1 <= s->cap)
		return;
	size_t cap = s->cap ? s->cap * 2 : 256;
	while (cap < s->n + more + 1)
		cap *= 2;
	char *p = realloc(s->p, cap);
	if (!p) {
		s->oom = 1;
		return;
	}
	s->p = p;
	s->cap = cap;
}

static void sb_put(struct sbuf *s, const char *text, size_t len)
{
	sb_room(s, len);
	if (s->oom)
		return;
	memcpy(s->p + s->n, text, len);
	s->n += len;
	s->p[s->n] = 0;
}

static void sb_puts(struct sbuf *s, const char *text)
{
	sb_put(s, text, strlen(text));
}

// @text and a whole number after it. Not by printf(): a call of it takes 6 us on the guest's CPU, which is
// software, and a graph's messages carry hundreds of numbers.
static void sb_putu(struct sbuf *s, const char *text, unsigned long long v)
{
	char digits[24];
	unsigned i = sizeof(digits);

	do
		digits[--i] = '0' + v % 10;
	while (v /= 10);
	if (*text)
		sb_puts(s, text);
	sb_put(s, digits + i, sizeof(digits) - i);
}

static void sb_puti(struct sbuf *s, const char *text, long long v)
{
	if (v >= 0) {
		sb_putu(s, text, v);
		return;
	}
	sb_puts(s, text);
	sb_putu(s, "-", -(unsigned long long)v);
}

// A short command in @cmd: @text, a number, @tail. Its length (the callers' room is enough for theirs).
static int cmd_put(char *cmd, size_t room, const char *text, unsigned v, const char *tail)
{
	char digits[12];
	unsigned i = sizeof(digits);
	size_t n = strlen(text), t = strlen(tail);

	do
		digits[--i] = '0' + v % 10;
	while (v /= 10);
	if (n + sizeof(digits) - i + t + 1 > room)
		return 0;
	memcpy(cmd, text, n);
	memcpy(cmd + n, digits + i, sizeof(digits) - i);
	n += sizeof(digits) - i;
	memcpy(cmd + n, tail, t + 1);
	return (int)(n + t);
}

__attribute__((format(printf, 2, 3)))
static void sb_printf(struct sbuf *s, const char *fmt, ...)
{
	char tmp[128];
	va_list ap;

	va_start(ap, fmt);
	int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
	va_end(ap);
	if (n < 0)
		return;
	if ((size_t)n < sizeof(tmp)) {
		sb_put(s, tmp, n);
		return;
	}
	sb_room(s, n);
	if (s->oom)
		return;
	va_start(ap, fmt);
	vsnprintf(s->p + s->n, n + 1, fmt, ap);
	va_end(ap);
	s->n += n;
}

static void sb_string(struct sbuf *s, const char *text)
{
	sb_put(s, "\"", 1);
	for (const unsigned char *c = (const unsigned char *)text; *c; c++) {
		const unsigned char *run = c;

		// As they are, the characters up to one that needs an escape.
		while (*c >= 0x20 && *c != '"' && *c != '\\')
			c++;
		sb_put(s, (const char *)run, c - run);
		if (!*c)
			break;
		if (*c == '"' || *c == '\\') {
			char e[2] = { '\\', (char)*c };
			sb_put(s, e, 2);
		} else {
			sb_printf(s, "\\u%04x", *c);
		}
	}
	sb_put(s, "\"", 1);
}

// A number as JSON carries it, or the protocol's {"n": ...} for what JSON cannot.
static void sb_number(struct sbuf *s, double v)
{
	if (isnan(v))
		sb_puts(s, "{\"n\":\"nan\"}");
	else if (isinf(v))
		sb_puts(s, v > 0 ? "{\"n\":\"inf\"}" : "{\"n\":\"-inf\"}");
	else
		sb_printf(s, "%.17g", v);
}

static void sb_shape(struct sbuf *s, const unsigned *shape, unsigned rank)
{
	sb_put(s, "[", 1);
	for (unsigned i = 0; i < rank; i++)
		sb_putu(s, i ? "," : "", shape[i]);
	sb_put(s, "]", 1);
}

// ---------------------------------------------------------------------------
// JSON, read: values are spans of the reply's text.

static const char *js_ws(const char *p, const char *e)
{
	while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
		p++;
	return p;
}

// The end of the value at p, or NULL.
static const char *js_skip(const char *p, const char *e)
{
	p = js_ws(p, e);
	if (p >= e)
		return NULL;
	if (*p == '"') {
		for (p++; p < e; p++) {
			if (*p == '\\')
				p++;
			else if (*p == '"')
				return p + 1;
		}
		return NULL;
	}
	if (*p == '{' || *p == '[') {
		// The bracket that closes it: counted in one pass, strings stepped over. What lies between is not
		// checked (the text is the host's own), which is what makes a 23 KB reply quick to look into.
		for (int depth = 0; p < e; p++) {
			char c = *p;

			if (c == '"') {
				for (p++; p < e && *p != '"'; p++)
					if (*p == '\\')
						p++;
				if (p >= e)
					return NULL;
			} else if (c == '{' || c == '[') {
				depth++;
			} else if ((c == '}' || c == ']') && !--depth) {
				return p + 1;
			}
		}
		return NULL;
	}
	while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t')
		p++;
	return p;
}

// The members of an object or the elements of a list, one after another.
struct js_iter {
	const char *p, *e;
	int object, first;
	const char *key, *key_end;	// the key's text between its quotes (objects)
	const char *val, *val_end;
};

static int js_begin(struct js_iter *it, const char *p, const char *e)
{
	p = js_ws(p, e);
	if (p >= e || (*p != '{' && *p != '['))
		return -1;
	it->object = *p == '{';
	it->p = p + 1;
	it->e = e;
	it->first = 1;
	return 0;
}

// 1: a member or element; 0: the end; -1: not JSON.
static int js_next(struct js_iter *it)
{
	const char *p = js_ws(it->p, it->e);

	if (p >= it->e)
		return -1;
	if (*p == (it->object ? '}' : ']'))
		return 0;
	if (!it->first) {
		if (*p != ',')
			return -1;
		p = js_ws(p + 1, it->e);
	}
	it->first = 0;
	if (it->object) {
		const char *k = js_skip(p, it->e);
		if (!k || *p != '"')
			return -1;
		it->key = p + 1;
		it->key_end = k - 1;
		p = js_ws(k, it->e);
		if (p >= it->e || *p != ':')
			return -1;
		p = js_ws(p + 1, it->e);
	}
	it->val = p;
	it->val_end = js_skip(p, it->e);
	if (!it->val_end)
		return -1;
	it->p = it->val_end;
	return 1;
}

static int js_key_is(const struct js_iter *it, const char *name)
{
	size_t n = strlen(name);

	return (size_t)(it->key_end - it->key) == n && !memcmp(it->key, name, n);
}

// The member @name of the object at p: its span, or 0.
static int js_get(const char *p, const char *e, const char *name, const char **val, const char **val_end)
{
	struct js_iter it;

	if (!p || js_begin(&it, p, e) || !it.object)
		return 0;
	while (js_next(&it) == 1) {
		if (js_key_is(&it, name)) {
			*val = it.val;
			*val_end = it.val_end;
			return 1;
		}
	}
	return 0;
}

static void utf8_put(char **out, unsigned c)
{
	char *o = *out;

	if (c < 0x80) {
		*o++ = c;
	} else if (c < 0x800) {
		*o++ = 0xc0 | c >> 6;
		*o++ = 0x80 | (c & 0x3f);
	} else if (c < 0x10000) {
		*o++ = 0xe0 | c >> 12;
		*o++ = 0x80 | (c >> 6 & 0x3f);
		*o++ = 0x80 | (c & 0x3f);
	} else {
		*o++ = 0xf0 | c >> 18;
		*o++ = 0x80 | (c >> 12 & 0x3f);
		*o++ = 0x80 | (c >> 6 & 0x3f);
		*o++ = 0x80 | (c & 0x3f);
	}
	*out = o;
}

static unsigned hex4(const char *p)
{
	unsigned v = 0;

	for (int i = 0; i < 4; i++) {
		char c = p[i];
		v = v << 4 | (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : 0);
	}
	return v;
}

// A string value's text, unescaped, into @out (at most @max bytes with the NUL); its length.
static size_t js_string(const char *p, const char *e, char *out, size_t max)
{
	char *o = out, *end = out + max - 1;

	if (!max)
		return 0;
	if (p >= e || *p != '"') {
		// Not a string: the value's text as it is (null, a number).
		size_t n = (size_t)(e - p) < max - 1 ? (size_t)(e - p) : max - 1;
		memcpy(out, p, n);
		out[n] = 0;
		return n;
	}
	for (p++; p < e - 1 && o < end; p++) {
		if (*p != '\\') {
			*o++ = *p;
			continue;
		}
		p++;
		// (an escape may become four bytes)
		if (o + 4 > end)
			break;
		switch (*p) {
		case 'n': *o++ = '\n'; break;
		case 't': *o++ = '\t'; break;
		case 'r': *o++ = '\r'; break;
		case 'b': *o++ = '\b'; break;
		case 'f': *o++ = '\f'; break;
		case 'u': {
			if (p + 4 >= e)
				break;
			unsigned c = hex4(p + 1);
			p += 4;
			if (c >= 0xd800 && c < 0xdc00 && p + 6 < e && p[1] == '\\' && p[2] == 'u') {
				c = 0x10000 + ((c - 0xd800) << 10) + (hex4(p + 3) - 0xdc00);
				p += 6;
			}
			utf8_put(&o, c);
			break;
		}
		default: *o++ = *p;
		}
	}
	*o = 0;
	return o - out;
}

static char *js_strdup(const char *p, const char *e)
{
	size_t max = (size_t)(e - p) + 4;
	char *s = malloc(max);

	if (s)
		js_string(p, e, s, max);
	return s;
}

static double js_number(const char *p, const char *e)
{
	char tmp[40];
	size_t n = (size_t)(e - p) < sizeof(tmp) - 1 ? (size_t)(e - p) : sizeof(tmp) - 1;

	memcpy(tmp, p, n);
	tmp[n] = 0;
	return strtod(tmp, NULL);
}

static int js_desc(const char *p, const char *e, struct kwnn_desc *d)
{
	const char *v, *ve;
	struct js_iter it;

	memset(d, 0, sizeof(*d));
	if (!js_get(p, e, "dataType", &v, &ve))
		return -1;
	js_string(v, ve, d->type, sizeof(d->type));
	if (!js_get(p, e, "shape", &v, &ve) || js_begin(&it, v, ve))
		return -1;
	while (js_next(&it) == 1) {
		if (d->rank >= KWNN_MAX_RANK)
			return -1;
		d->shape[d->rank++] = (unsigned)js_number(it.val, it.val_end);
	}
	return 0;
}

// ---------------------------------------------------------------------------
// The device.

struct kwnn_type {
	char name[16];
	unsigned bits;
};

// Memory of the device (kwnn_alloc()): a buffer object, mapped.
struct kwnn_region {
	char *base;
	size_t size;
	uint32_t handle;
};

static int64_t now_ns(void);

struct kwnn {
	int fd;
	int debug;
	int64_t opened;	/* when, for the debug lines' times */
	int accelerated;
	char path[64];
	char err[512];
	char *description;
	char *limits;
	char **ops;
	unsigned nops;
	struct kwnn_type *types;
	unsigned ntypes;
	struct kwnn_region *regions;
	unsigned nregions;
	unsigned next_id;
	struct drm_kwnn_info info;
	char *reply;
	size_t reply_cap;
};

__attribute__((format(printf, 2, 3)))
static void set_error(kwnn *nn, const char *fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(nn->err, sizeof(nn->err), fmt, ap);
	va_end(ap);
}

static int is_kwnn(int fd)
{
	char name[16] = "";
	struct drm_version v = { .name = name, .name_len = sizeof(name) - 1 };

	if (ioctl(fd, DRM_IOCTL_VERSION, &v) < 0)
		return 0;
	name[v.name_len < sizeof(name) - 1 ? v.name_len : sizeof(name) - 1] = 0;
	return !strcmp(name, "kwnn");
}

// The accelerator, open: its fd and path, or a negative errno.
static int find_device(char *path, size_t pathlen)
{
	const char *env = getenv("KWNN_DEVICE");
	int err = -ENOENT;

	for (int i = 0; i < 64; i++) {
		char p[64];

		if (env && *env)
			snprintf(p, sizeof(p), "%s", env);
		else
			snprintf(p, sizeof(p), "/dev/accel/accel%d", i);
		int fd = open(p, O_RDWR | O_CLOEXEC | O_NONBLOCK);
		if (fd >= 0) {
			if (is_kwnn(fd)) {
				if (path)
					snprintf(path, pathlen, "%s", p);
				return fd;
			}
			close(fd);
		} else if (errno != ENOENT) {
			// There, and not to be opened (permissions, a host that has just lost it).
			err = -errno;
		}
		if (env && *env)
			break;
	}
	return err;
}

// A job's buffer for @size bytes at @data: by handle where they lie in the device's memory.
static struct drm_kwnn_buf make_buf(const kwnn *nn, const void *data, size_t size, unsigned flags)
{
	const char *p = data;

	for (unsigned i = 0; i < nn->nregions; i++) {
		const struct kwnn_region *r = &nn->regions[i];
		if (p >= r->base && p + size <= r->base + r->size)
			return (struct drm_kwnn_buf){ .ptr = p - r->base, .size = size, .flags = flags, .handle = r->handle };
	}
	return (struct drm_kwnn_buf){ .ptr = (uintptr_t)data, .size = size, .flags = flags };
}

void *kwnn_alloc(kwnn *nn, size_t size)
{
	struct drm_kwnn_bo_create create = { .size = size };
	struct drm_kwnn_bo_mmap_offset at = { 0 };
	struct drm_gem_close gone = { 0 };
	struct kwnn_region *r;
	void *p = MAP_FAILED;

	if (!size || ioctl(nn->fd, DRM_IOCTL_KWNN_BO_CREATE, &create) < 0) {
		set_error(nn, "device memory: %s", size ? strerror(errno) : "no size");
		return NULL;
	}
	gone.handle = at.handle = create.handle;
	r = realloc(nn->regions, (nn->nregions + 1) * sizeof(*r));
	if (r) {
		nn->regions = r;
		if (!ioctl(nn->fd, DRM_IOCTL_KWNN_BO_MMAP_OFFSET, &at))
			p = mmap(NULL, create.size, PROT_READ | PROT_WRITE, MAP_SHARED, nn->fd, at.offset);
	}
	if (p == MAP_FAILED) {
		set_error(nn, "device memory: %s", r ? strerror(errno) : "out of memory");
		ioctl(nn->fd, DRM_IOCTL_GEM_CLOSE, &gone);
		return NULL;
	}
	nn->regions[nn->nregions++] = (struct kwnn_region){ .base = p, .size = create.size, .handle = create.handle };
	return p;
}

void kwnn_free(kwnn *nn, void *memory)
{
	for (unsigned i = 0; memory && i < nn->nregions; i++) {
		struct kwnn_region *r = &nn->regions[i];
		struct drm_gem_close gone = { .handle = r->handle };

		if (r->base != memory)
			continue;
		// (a job that still has it keeps the memory itself alive)
		munmap(r->base, r->size);
		ioctl(nn->fd, DRM_IOCTL_GEM_CLOSE, &gone);
		*r = nn->regions[--nn->nregions];
		return;
	}
}

int kwnn_available(char *path, size_t pathlen)
{
	int fd = find_device(path, pathlen);

	if (fd < 0)
		return 0;
	close(fd);
	return 1;
}

static int64_t now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

// What a finished job says: its reply's "ok" list, or NULL with the error set.
#define REPLY_EMPTY "{\"ok\":[]}"	/* a job whose messages give no result */

static const char *job_reply(kwnn *nn, int status, unsigned len)
{
	const char *v, *ve, *e;

	if (status == -ENODEV) {
		set_error(nn, "the accelerator went away (the host's WebNN context can no longer be made)");
		return NULL;
	}
	if (status == -EIO) {
		set_error(nn, "the context was lost");
		return NULL;
	}
	if (status) {
		set_error(nn, "the job failed: %s", strerror(-status));
		return NULL;
	}
	nn->reply[len] = 0;
	if (nn->debug)
		fprintf(stderr, "kwnn: %9.3f < %.2000s\n", (now_ns() - nn->opened) / 1e6, nn->reply);
	// What an inference answers, every time: known without a look into it.
	if (len == sizeof(REPLY_EMPTY) - 1 && !memcmp(nn->reply, REPLY_EMPTY, len))
		return nn->reply + sizeof("{\"ok\":") - 1;
	e = nn->reply + len;
	if (js_get(nn->reply, e, "error", &v, &ve)) {
		char op[64] = "", name[64] = "", message[384] = "";
		const char *f, *fe;

		if (js_get(v, ve, "op", &f, &fe))
			js_string(f, fe, op, sizeof(op));
		if (js_get(v, ve, "name", &f, &fe))
			js_string(f, fe, name, sizeof(name));
		if (js_get(v, ve, "message", &f, &fe))
			js_string(f, fe, message, sizeof(message));
		set_error(nn, "%s%s%s: %s", op, *op ? ": " : "", name, message);
		return NULL;
	}
	if (!js_get(nn->reply, e, "ok", &v, &ve)) {
		set_error(nn, "not a reply: %.100s", nn->reply);
		return NULL;
	}
	return v;
}

static int reply_room(kwnn *nn, size_t room)
{
	if (nn->reply_cap >= room + 1)
		return 0;
	char *p = realloc(nn->reply, room + 1);
	if (!p) {
		set_error(nn, "out of memory");
		return -ENOMEM;
	}
	nn->reply = p;
	nn->reply_cap = room + 1;
	return 0;
}

// Wait for a job and take its reply: 0 with the status and length set, or a negative errno.
static int job_wait(kwnn *nn, unsigned job, int64_t deadline_ns, size_t room, int *status, unsigned *len)
{
	struct drm_kwnn_wait w = { .reply = (uintptr_t)nn->reply, .timeout_ns = deadline_ns, .job = job, .reply_size = room };

	while (ioctl(nn->fd, DRM_IOCTL_KWNN_WAIT, &w) < 0) {
		if (errno == EINTR)
			continue;
		return -errno;
	}
	*status = w.status;
	*len = w.reply_len < room ? w.reply_len : room;
	return 0;
}

// Run a job and wait for it: its "ok" list, or NULL with the error set.
static const char *job_run(kwnn *nn, const char *cmd, size_t len, const struct drm_kwnn_buf *bufs, unsigned nbufs, size_t room)
{
	struct drm_kwnn_submit s = {
		.cmd = (uintptr_t)cmd, .bufs = (uintptr_t)bufs, .cmd_size = len, .nbufs = nbufs,
		.reply_size = room, .flags = DRM_KWNN_SUBMIT_WAIT,
	};
	unsigned rlen;
	int status;

	if (reply_room(nn, room))
		return NULL;
	s.reply = (uintptr_t)nn->reply;
	if (nn->debug)
		fprintf(stderr, "kwnn: %9.3f > %.2000s (%u buffers)\n", (now_ns() - nn->opened) / 1e6, cmd, nbufs);
	if (len > nn->info.max_cmd_size || nbufs > nn->info.max_bufs) {
		set_error(nn, "a job of %zu bytes and %u buffers is more than the device takes (%u, %u)", len, nbufs, nn->info.max_cmd_size, nn->info.max_bufs);
		return NULL;
	}
	if (ioctl(nn->fd, DRM_IOCTL_KWNN_SUBMIT, &s) < 0) {
		if (errno == ENODEV)
			return job_reply(nn, -ENODEV, 0);
		set_error(nn, "submit: %s", strerror(errno));
		return NULL;
	}
	status = s.status;
	rlen = s.reply_len < room ? s.reply_len : room;
	if (status == -EINPROGRESS) {
		// A signal ended the wait; the job went on.
		int err = job_wait(nn, s.job, INT64_MAX, room, &status, &rlen);
		if (err) {
			set_error(nn, "wait: %s", strerror(-err));
			return NULL;
		}
	}
	return job_reply(nn, status, rlen);
}

unsigned kwnn_id(kwnn *nn)
{
	return ++nn->next_id;
}

const char *kwnn_job(kwnn *nn, const char *cmd, const void *bufs, unsigned nbufs)
{
	return job_run(nn, cmd, strlen(cmd), bufs, nbufs, nn->info.max_reply_size);
}

static int cmp_names(const void *a, const void *b)
{
	return strcmp(*(const char *const *)a, *(const char *const *)b);
}

// The "context" message's answer: what this context is.
static int read_context(kwnn *nn, const char *ok)
{
	const char *e = nn->reply + strlen(nn->reply), *v, *ve, *f, *fe;
	struct js_iter it;

	if (js_begin(&it, ok, e) || js_next(&it) != 1) {
		set_error(nn, "the host answered no context");
		return -EPROTO;
	}
	v = it.val;
	ve = it.val_end;
	if (!js_get(v, ve, "version", &f, &fe) || (int)js_number(f, fe) != STREAM_VERSION) {
		set_error(nn, "the host speaks another version of the command stream (this library: %d)", STREAM_VERSION);
		return -EPROTO;
	}
	nn->accelerated = -1;
	if (js_get(v, ve, "accelerated", &f, &fe))
		nn->accelerated = *f == 't';
	if (js_get(v, ve, "limits", &f, &fe))
		nn->limits = strndup(f, fe - f);
	if (js_get(v, ve, "types", &f, &fe) && !js_begin(&it, f, fe)) {
		while (js_next(&it) == 1) {
			struct kwnn_type *t = realloc(nn->types, (nn->ntypes + 1) * sizeof(*t));
			if (!t)
				return -ENOMEM;
			nn->types = t;
			t += nn->ntypes++;
			size_t n = (size_t)(it.key_end - it.key) < sizeof(t->name) - 1 ? (size_t)(it.key_end - it.key) : sizeof(t->name) - 1;
			memcpy(t->name, it.key, n);
			t->name[n] = 0;
			t->bits = (unsigned)js_number(it.val, it.val_end);
		}
	}
	if (js_get(v, ve, "operations", &f, &fe) && !js_begin(&it, f, fe)) {
		while (js_next(&it) == 1) {
			char **ops = realloc(nn->ops, (nn->nops + 1) * sizeof(*ops));
			if (!ops)
				return -ENOMEM;
			nn->ops = ops;
			ops[nn->nops] = js_strdup(it.val, it.val_end);
			if (!ops[nn->nops])
				return -ENOMEM;
			nn->nops++;
		}
		qsort(nn->ops, nn->nops, sizeof(*nn->ops), cmp_names);
	}
	if (!nn->limits) {
		set_error(nn, "out of memory");
		return -ENOMEM;
	}
	return 0;
}

kwnn *kwnn_open(const char *options, char *err, size_t errlen)
{
	struct drm_kwnn_dev_query q = { .type = DRM_KWNN_DEV_QUERY_INFO };
	struct sbuf cmd = { 0 };
	kwnn *nn = calloc(1, sizeof(*nn));
	const char *ok;

	if (err && errlen)
		*err = 0;
	if (!nn) {
		if (err)
			snprintf(err, errlen, "out of memory");
		return NULL;
	}
	nn->debug = getenv("KWNN_DEBUG") && *getenv("KWNN_DEBUG") == '1';
	nn->opened = now_ns();
	nn->fd = find_device(nn->path, sizeof(nn->path));
	if (nn->fd < 0) {
		if (nn->fd == -ENOENT)
			set_error(nn, "no accelerator: no /dev/accel device with the kwnn driver (the host has no WebNN, or it is off)");
		else
			set_error(nn, "the accelerator cannot be opened: %s", strerror(-nn->fd));
		goto fail;
	}
	q.size = sizeof(nn->info);
	q.pointer = (uintptr_t)&nn->info;
	if (ioctl(nn->fd, DRM_IOCTL_KWNN_DEV_QUERY, &q) < 0 || q.size < sizeof(nn->info)) {
		set_error(nn, "%s: no device information: %s", nn->path, strerror(errno));
		goto fail;
	}
	q = (struct drm_kwnn_dev_query){ .type = DRM_KWNN_DEV_QUERY_DESCRIPTION };
	if (!ioctl(nn->fd, DRM_IOCTL_KWNN_DEV_QUERY, &q) && q.size) {
		nn->description = calloc(1, q.size + 1);
		q.pointer = (uintptr_t)nn->description;
		if (nn->description)
			ioctl(nn->fd, DRM_IOCTL_KWNN_DEV_QUERY, &q);
	}
	if (!options || !*options)
		options = getenv("KWNN_OPTIONS");
	sb_puts(&cmd, "[{\"op\":\"context\"");
	if (options && *options) {
		sb_puts(&cmd, ",\"options\":");
		sb_puts(&cmd, options);
	}
	sb_puts(&cmd, "}]");
	if (cmd.oom) {
		set_error(nn, "out of memory");
		goto fail;
	}
	ok = job_run(nn, cmd.p, cmd.n, NULL, 0, nn->info.max_reply_size);
	free(cmd.p);
	cmd.p = NULL;
	if (!ok || read_context(nn, ok))
		goto fail;
	return nn;
fail:
	free(cmd.p);
	if (err)
		snprintf(err, errlen, "%s", nn->err);
	kwnn_close(nn);
	return NULL;
}

void kwnn_close(kwnn *nn)
{
	if (!nn)
		return;
	for (unsigned i = 0; i < nn->nregions; i++)
		munmap(nn->regions[i].base, nn->regions[i].size);
	free(nn->regions);
	if (nn->fd >= 0)
		close(nn->fd);
	for (unsigned i = 0; i < nn->nops; i++)
		free(nn->ops[i]);
	free(nn->ops);
	free(nn->types);
	free(nn->limits);
	free(nn->description);
	free(nn->reply);
	free(nn);
}

const char *kwnn_error(const kwnn *nn)
{
	return nn->err;
}

const char *kwnn_path(const kwnn *nn)
{
	return nn->path;
}

const char *kwnn_description(const kwnn *nn)
{
	return nn->description ? nn->description : "";
}

const char *kwnn_limits(const kwnn *nn)
{
	return nn->limits;
}

size_t kwnn_limit(const kwnn *nn, const char *path, char *out, size_t max)
{
	const char *p = nn->limits, *e = p + strlen(p);

	while (*path) {
		char name[64];
		size_t n = strcspn(path, ".");

		if (n >= sizeof(name))
			return 0;
		memcpy(name, path, n);
		name[n] = 0;
		if (!js_get(p, e, name, &p, &e))
			return 0;
		path += n + (path[n] == '.');
	}
	if (*p == '"')
		return js_string(p, e, out, max);
	size_t n = (size_t)(e - p) < max - 1 ? (size_t)(e - p) : max - 1;
	memcpy(out, p, n);
	out[n] = 0;
	return n;
}

int kwnn_accelerated(const kwnn *nn)
{
	return nn->accelerated;
}

int kwnn_fd(const kwnn *nn)
{
	return nn->fd;
}

unsigned kwnn_operations(const kwnn *nn, const char *const **names)
{
	if (names)
		*names = (const char *const *)nn->ops;
	return nn->nops;
}

int kwnn_has_operation(const kwnn *nn, const char *name)
{
	return nn->nops && bsearch(&name, nn->ops, nn->nops, sizeof(*nn->ops), cmp_names) != NULL;
}

unsigned kwnn_type_bits(const kwnn *nn, const char *type)
{
	for (unsigned i = 0; i < nn->ntypes; i++)
		if (!strcmp(nn->types[i].name, type))
			return nn->types[i].bits;
	return 0;
}

size_t kwnn_desc_size(const kwnn *nn, const struct kwnn_desc *desc)
{
	size_t n = 1, bits = kwnn_type_bits(nn, desc->type);

	for (unsigned i = 0; i < desc->rank; i++)
		n *= desc->shape[i];
	return (n * bits + 7) / 8;
}

// ---------------------------------------------------------------------------
// Builders.

struct kwnn_builder {
	kwnn *nn;
	unsigned id;
	int failed;
	// The job that collects: its messages (after the opening bracket), its buffers, and the copies they point to.
	struct sbuf cmd;
	struct drm_kwnn_buf *bufs;
	void **copies;
	unsigned nbufs, capbufs, ncopies;
};

static void builder_reset(kwnn_builder *b)
{
	for (unsigned i = 0; i < b->ncopies; i++)
		free(b->copies[i]);
	b->ncopies = 0;
	b->nbufs = 0;
	b->cmd.n = 0;
}

// Start a message in the collecting job.
static void msg_begin(kwnn_builder *b)
{
	sb_puts(&b->cmd, b->cmd.n ? "," : "[");
}

// Send what collected: the reply's "ok" list, or NULL (and the builder has failed).
static const char *builder_flush(kwnn_builder *b)
{
	const char *ok = "[]";

	if (b->failed)
		return NULL;
	if (b->cmd.oom) {
		set_error(b->nn, "out of memory");
		b->failed = 1;
	} else if (b->cmd.n) {
		sb_puts(&b->cmd, "]");
		ok = job_run(b->nn, b->cmd.p, b->cmd.n, b->bufs, b->nbufs, 65536);
		if (!ok)
			b->failed = 1;
	}
	builder_reset(b);
	return b->failed ? NULL : ok;
}

// Before another message: send first if the job is nearly full.
static int builder_room(kwnn_builder *b, unsigned bufs)
{
	if (b->failed)
		return -EIO;
	if (b->cmd.n + 4096 > b->nn->info.max_cmd_size / 2 || b->nbufs + bufs > b->nn->info.max_bufs)
		return builder_flush(b) ? 0 : -EIO;
	return 0;
}

// A buffer of the collecting job: its index, or -1.
static int builder_buf(kwnn_builder *b, const void *data, size_t size, int copy)
{
	if (b->nbufs == b->capbufs) {
		unsigned cap = b->capbufs ? b->capbufs * 2 : 16;
		struct drm_kwnn_buf *bufs = realloc(b->bufs, cap * sizeof(*bufs));
		void **copies = bufs ? realloc(b->copies, cap * sizeof(*copies)) : NULL;
		if (bufs)
			b->bufs = bufs;
		if (copies)
			b->copies = copies;
		if (!bufs || !copies)
			goto oom;
		b->capbufs = cap;
	}
	if (copy) {
		void *p = malloc(size);
		if (!p)
			goto oom;
		memcpy(p, data, size);
		b->copies[b->ncopies++] = p;
		data = p;
	}
	b->bufs[b->nbufs] = make_buf(b->nn, data, size, DRM_KWNN_BUF_READ);
	return b->nbufs++;
oom:
	set_error(b->nn, "out of memory");
	b->failed = 1;
	return -1;
}

kwnn_builder *kwnn_builder_new(kwnn *nn)
{
	kwnn_builder *b = calloc(1, sizeof(*b));

	if (!b) {
		set_error(nn, "out of memory");
		return NULL;
	}
	b->nn = nn;
	b->id = kwnn_id(nn);
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"builder\",\"id\":", b->id);
	sb_put(&b->cmd, "}", 1);
	return b;
}

static void builder_delete(kwnn_builder *b)
{
	builder_reset(b);
	free(b->cmd.p);
	free(b->bufs);
	free(b->copies);
	free(b);
}

void kwnn_builder_free(kwnn_builder *b)
{
	char cmd[64];

	if (!b)
		return;
	// What collected is dropped; the builder itself may have reached the host with an earlier job.
	builder_reset(b);
	int n = cmd_put(cmd, sizeof(cmd), "[{\"op\":\"destroy\",\"ids\":[", b->id, "]}]");
	char saved[sizeof(b->nn->err)];
	memcpy(saved, b->nn->err, sizeof(saved));
	job_run(b->nn, cmd, n, NULL, 0, SMALL_REPLY);
	memcpy(b->nn->err, saved, sizeof(saved));
	builder_delete(b);
}

kwnn_operand kwnn_input(kwnn_builder *b, const char *name, const char *type, const unsigned *shape, unsigned rank)
{
	unsigned id;

	if (builder_room(b, 0))
		return 0;
	id = kwnn_id(b->nn);
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"input\",\"b\":", b->id);
	sb_putu(&b->cmd, ",\"id\":", id);
	sb_puts(&b->cmd, ",\"name\":");
	sb_string(&b->cmd, name);
	sb_puts(&b->cmd, ",\"desc\":{\"dataType\":");
	sb_string(&b->cmd, type);
	sb_puts(&b->cmd, ",\"shape\":");
	sb_shape(&b->cmd, shape, rank);
	sb_puts(&b->cmd, "}}");
	return id;
}

static void constant_msg(kwnn_builder *b, unsigned id, const char *type, const unsigned *shape, unsigned rank)
{
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"constant\",\"b\":", b->id);
	sb_putu(&b->cmd, ",\"id\":", id);
	sb_puts(&b->cmd, ",\"desc\":{\"dataType\":");
	sb_string(&b->cmd, type);
	sb_puts(&b->cmd, ",\"shape\":");
	sb_shape(&b->cmd, shape, rank);
	sb_puts(&b->cmd, "}");
}

kwnn_operand kwnn_constant(kwnn_builder *b, const char *type, const unsigned *shape, unsigned rank, const void *data, size_t size)
{
	unsigned id;
	int buf;

	if (!size) {
		set_error(b->nn, "constant: no data");
		b->failed = 1;
		return 0;
	}
	if (builder_room(b, 1))
		return 0;
	id = kwnn_id(b->nn);
	if (size > PART_MAX) {
		// In parts, each a job of its own: a data object, filled, then taken by the constant.
		unsigned did = kwnn_id(b->nn);
		msg_begin(b);
		sb_putu(&b->cmd, "{\"op\":\"data\",\"id\":", did);
		sb_putu(&b->cmd, ",\"size\":", size);
		sb_put(&b->cmd, "}", 1);
		for (size_t off = 0; off < size; off += PART_MAX) {
			size_t n = size - off < PART_MAX ? size - off : PART_MAX;
			buf = builder_buf(b, (const char *)data + off, n, 0);
			if (buf < 0)
				return 0;
			msg_begin(b);
			sb_putu(&b->cmd, "{\"op\":\"append\",\"data\":", did);
			sb_putu(&b->cmd, ",\"buf\":", buf);
			sb_put(&b->cmd, "}", 1);
			if (!builder_flush(b))
				return 0;
		}
		constant_msg(b, id, type, shape, rank);
		sb_putu(&b->cmd, ",\"data\":", did);
		sb_put(&b->cmd, "}", 1);
		return id;
	}
	buf = builder_buf(b, data, size, size <= SMALL_CONSTANT);
	if (buf < 0)
		return 0;
	constant_msg(b, id, type, shape, rank);
	sb_putu(&b->cmd, ",\"buf\":", buf);
	sb_put(&b->cmd, "}", 1);
	// The caller's memory is read now, not later.
	if (size > SMALL_CONSTANT && !builder_flush(b))
		return 0;
	return id;
}

kwnn_operand kwnn_scalar(kwnn_builder *b, const char *type, double value)
{
	unsigned id;

	if (builder_room(b, 0))
		return 0;
	id = kwnn_id(b->nn);
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"constant\",\"b\":", b->id);
	sb_putu(&b->cmd, ",\"id\":", id);
	sb_puts(&b->cmd, ",\"dataType\":");
	sb_string(&b->cmd, type);
	sb_puts(&b->cmd, ",\"value\":");
	sb_number(&b->cmd, value);
	sb_puts(&b->cmd, "}");
	return id;
}

// kwnn_call()'s arguments (kwnn.h) as JSON.
static int format_args(struct sbuf *s, const char *fmt, va_list ap)
{
	for (const char *c = fmt; *c; c++) {
		if (*c == '\'') {
			sb_put(s, "\"", 1);
			continue;
		}
		if (*c != '%') {
			// As it is, up to the next character that means something.
			size_t n = strcspn(c, "'%");

			sb_put(s, c, n);
			c += n - 1;
			continue;
		}
		c++;
		if (*c == '*') {
			unsigned n = va_arg(ap, unsigned);

			c++;
			sb_put(s, "[", 1);
			if (*c == 'o' || *c == 'u') {
				const unsigned *v = va_arg(ap, const unsigned *);
				for (unsigned i = 0; i < n; i++) {
					sb_putu(s, *c == 'o' ? (i ? ",{\"$\":" : "{\"$\":") : i ? "," : "", v[i]);
					if (*c == 'o')
						sb_put(s, "}", 1);
				}
			} else if (*c == 'd') {
				const int *v = va_arg(ap, const int *);
				for (unsigned i = 0; i < n; i++)
					sb_puti(s, i ? "," : "", v[i]);
			} else if (*c == 'g') {
				const double *v = va_arg(ap, const double *);
				for (unsigned i = 0; i < n; i++) {
					if (i)
						sb_put(s, ",", 1);
					sb_number(s, v[i]);
				}
			} else {
				return -EINVAL;
			}
			sb_put(s, "]", 1);
			continue;
		}
		switch (*c) {
		case 'o': sb_putu(s, "{\"$\":", va_arg(ap, unsigned)), sb_put(s, "}", 1); break;
		case 'd': sb_puti(s, "", va_arg(ap, int)); break;
		case 'u': sb_putu(s, "", va_arg(ap, unsigned)); break;
		case 'g': sb_number(s, va_arg(ap, double)); break;
		case 'n': sb_puti(s, "{\"n\":\"", va_arg(ap, long long)), sb_puts(s, "\"}"); break;
		case 's': sb_string(s, va_arg(ap, const char *)); break;
		case 'b': sb_puts(s, va_arg(ap, int) ? "true" : "false"); break;
		case 'j': sb_puts(s, va_arg(ap, const char *)); break;
		case '%': sb_put(s, "%", 1); break;
		default: return -EINVAL;
		}
	}
	return 0;
}

static int call_v(kwnn_builder *b, kwnn_operand *results, unsigned n, int list, const char *operation, const char *args, va_list ap)
{
	if (builder_room(b, 0))
		return -EIO;
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"call\",\"b\":", b->id);
	sb_puts(&b->cmd, ",\"name\":");
	sb_string(&b->cmd, operation);
	if (list) {
		sb_puts(&b->cmd, ",\"ids\":[");
		for (unsigned i = 0; i < n; i++) {
			results[i] = kwnn_id(b->nn);
			sb_putu(&b->cmd, i ? "," : "", results[i]);
		}
		sb_puts(&b->cmd, "]");
	} else {
		results[0] = kwnn_id(b->nn);
		sb_putu(&b->cmd, ",\"id\":", results[0]);
	}
	sb_puts(&b->cmd, ",\"args\":");
	if (format_args(&b->cmd, args, ap)) {
		set_error(b->nn, "%s: a bad argument format: %s", operation, args);
		b->failed = 1;
		return -EINVAL;
	}
	sb_puts(&b->cmd, "}");
	return 0;
}

kwnn_operand kwnn_call(kwnn_builder *b, const char *operation, const char *args, ...)
{
	kwnn_operand result = 0;
	va_list ap;

	va_start(ap, args);
	int err = call_v(b, &result, 1, 0, operation, args, ap);
	va_end(ap);
	return err ? 0 : result;
}

int kwnn_calln(kwnn_builder *b, kwnn_operand *results, unsigned n, const char *operation, const char *args, ...)
{
	va_list ap;

	va_start(ap, args);
	int err = call_v(b, results, n, 1, operation, args, ap);
	va_end(ap);
	return err;
}

int kwnn_describe(kwnn_builder *b, kwnn_operand operand, struct kwnn_desc *desc)
{
	const char *ok, *e;
	struct js_iter it;

	if (builder_room(b, 0))
		return -EIO;
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"describe\",\"ids\":[", operand);
	sb_puts(&b->cmd, "]}");
	ok = builder_flush(b);
	if (!ok)
		return -EIO;
	// The only result of the job: a list with the one description.
	e = b->nn->reply + strlen(b->nn->reply);
	if (js_begin(&it, ok, e) || js_next(&it) != 1 || js_begin(&it, it.val, it.val_end) || js_next(&it) != 1 ||
	    js_desc(it.val, it.val_end, desc)) {
		set_error(b->nn, "describe: not a description");
		return -EPROTO;
	}
	return 0;
}

// ---------------------------------------------------------------------------
// Graphs.

struct kwnn_port {
	char *name;
	struct kwnn_desc desc;
};

struct kwnn_graph {
	kwnn *nn;
	unsigned id;
	struct kwnn_port *in, *out;
	unsigned nin, nout;
	// The lists kwnn_graph_inputs() and _outputs() hand out.
	const char **in_names, **out_names;
	struct kwnn_desc *in_descs, *out_descs;
	char *devices;
	double build_ms;
	// The compute job's command and buffers, kept between calls.
	struct sbuf cmd;
	struct drm_kwnn_buf *bufs;
	unsigned capbufs;
};

static int read_ports(const char *p, const char *e, struct kwnn_port **ports, unsigned *n)
{
	struct js_iter it;

	if (js_begin(&it, p, e))
		return -1;
	while (js_next(&it) == 1) {
		struct kwnn_port *q = realloc(*ports, (*n + 1) * sizeof(*q));
		if (!q)
			return -1;
		*ports = q;
		q += *n;
		// (a key is a JSON string: unescape it as one)
		q->name = js_strdup(it.key - 1, it.key_end + 1);
		if (!q->name || js_desc(it.val, it.val_end, &q->desc))
			return -1;
		(*n)++;
	}
	return 0;
}

void kwnn_graph_free(kwnn_graph *g)
{
	char cmd[64];

	if (!g)
		return;
	if (g->id) {
		int n = cmd_put(cmd, sizeof(cmd), "[{\"op\":\"destroy\",\"ids\":[", g->id, "]}]");
		char saved[sizeof(g->nn->err)];
		memcpy(saved, g->nn->err, sizeof(saved));
		job_run(g->nn, cmd, n, NULL, 0, SMALL_REPLY);
		memcpy(g->nn->err, saved, sizeof(saved));
	}
	for (unsigned i = 0; i < g->nin; i++)
		free(g->in[i].name);
	for (unsigned i = 0; i < g->nout; i++)
		free(g->out[i].name);
	free(g->in);
	free(g->out);
	free(g->in_names);
	free(g->out_names);
	free(g->in_descs);
	free(g->out_descs);
	free(g->devices);
	free(g->cmd.p);
	free(g->bufs);
	free(g);
}

kwnn_graph *kwnn_build(kwnn_builder *b, const char *const *names, const kwnn_operand *outputs, unsigned n)
{
	kwnn *nn = b->nn;
	kwnn_graph *g = NULL;
	const char *ok, *e, *v, *ve;
	struct js_iter it;
	unsigned id;

	if (builder_room(b, 0))
		goto out;
	id = kwnn_id(nn);
	msg_begin(b);
	sb_putu(&b->cmd, "{\"op\":\"build\",\"b\":", b->id);
	sb_putu(&b->cmd, ",\"id\":", id);
	sb_puts(&b->cmd, ",\"outputs\":{");
	for (unsigned i = 0; i < n; i++) {
		if (i)
			sb_puts(&b->cmd, ",");
		sb_string(&b->cmd, names[i]);
		sb_putu(&b->cmd, ":", outputs[i]);
	}
	sb_puts(&b->cmd, "}}");
	ok = builder_flush(b);
	if (!ok) {
		// The builder may be at the host with what an earlier job sent.
		kwnn_builder_free(b);
		return NULL;
	}
	g = calloc(1, sizeof(*g));
	if (!g) {
		set_error(nn, "out of memory");
		goto out;
	}
	g->nn = nn;
	g->id = id;
	e = nn->reply + strlen(nn->reply);
	if (js_begin(&it, ok, e) || js_next(&it) != 1)
		goto bad;
	ok = it.val;
	e = it.val_end;
	if (!js_get(ok, e, "inputs", &v, &ve) || read_ports(v, ve, &g->in, &g->nin) ||
	    !js_get(ok, e, "outputs", &v, &ve) || read_ports(v, ve, &g->out, &g->nout))
		goto bad;
	if (js_get(ok, e, "buildMs", &v, &ve))
		g->build_ms = js_number(v, ve);
	struct sbuf devices = { 0 };
	if (js_get(ok, e, "devices", &v, &ve) && !js_begin(&it, v, ve)) {
		while (js_next(&it) == 1) {
			char name[32];
			js_string(it.val, it.val_end, name, sizeof(name));
			if (devices.n)
				sb_puts(&devices, ",");
			sb_puts(&devices, name);
		}
	}
	g->devices = devices.p ? devices.p : strdup("");
	g->in_names = calloc(g->nin + 1, sizeof(*g->in_names));
	g->out_names = calloc(g->nout + 1, sizeof(*g->out_names));
	g->in_descs = calloc(g->nin + 1, sizeof(*g->in_descs));
	g->out_descs = calloc(g->nout + 1, sizeof(*g->out_descs));
	if (!g->devices || !g->in_names || !g->out_names || !g->in_descs || !g->out_descs) {
		set_error(nn, "out of memory");
		kwnn_graph_free(g);
		g = NULL;
		goto out;
	}
	for (unsigned i = 0; i < g->nin; i++) {
		g->in_names[i] = g->in[i].name;
		g->in_descs[i] = g->in[i].desc;
	}
	for (unsigned i = 0; i < g->nout; i++) {
		g->out_names[i] = g->out[i].name;
		g->out_descs[i] = g->out[i].desc;
	}
out:
	builder_delete(b);
	return g;
bad:
	set_error(nn, "build: not a graph's description");
	kwnn_graph_free(g);
	g = NULL;
	goto out;
}

unsigned kwnn_graph_inputs(const kwnn_graph *g, const char *const **names, const struct kwnn_desc **descs)
{
	if (names)
		*names = g->in_names;
	if (descs)
		*descs = g->in_descs;
	return g->nin;
}

unsigned kwnn_graph_outputs(const kwnn_graph *g, const char *const **names, const struct kwnn_desc **descs)
{
	if (names)
		*names = g->out_names;
	if (descs)
		*descs = g->out_descs;
	return g->nout;
}

const char *kwnn_graph_devices(const kwnn_graph *g)
{
	return g->devices;
}

double kwnn_graph_build_ms(const kwnn_graph *g)
{
	return g->build_ms;
}

// The job of these inferences: its command in the first graph's cmd, its buffers in its bufs, *@nbufs of them.
static int compute_job(const struct kwnn_run *runs, unsigned nruns, unsigned *nbufs)
{
	kwnn_graph *g = nruns ? runs[0].graph : NULL;
	unsigned n = 0, at = 0;

	if (!g)
		return -EINVAL;
	for (unsigned r = 0; r < nruns; r++) {
		if (!runs[r].graph || runs[r].graph->nn != g->nn) {
			set_error(g->nn, "compute: the graphs are not of one context");
			return -EINVAL;
		}
		n += runs[r].nin + runs[r].nout;
	}
	if (n > g->capbufs) {
		struct drm_kwnn_buf *bufs = realloc(g->bufs, n * sizeof(*bufs));
		if (!bufs) {
			set_error(g->nn, "out of memory");
			return -ENOMEM;
		}
		g->bufs = bufs;
		g->capbufs = n;
	}
	struct sbuf *s = &g->cmd;
	s->n = 0;
	for (unsigned r = 0; r < nruns; r++) {
		const struct kwnn_run *run = &runs[r];

		sb_putu(s, r ? ",{\"op\":\"compute\",\"graph\":" : "[{\"op\":\"compute\",\"graph\":", run->graph->id);
		sb_puts(s, ",\"inputs\":{");
		for (unsigned i = 0; i < run->nin; i++, at++) {
			g->bufs[at] = make_buf(g->nn, run->inputs[i].data, run->inputs[i].size, DRM_KWNN_BUF_READ);
			if (i)
				sb_puts(s, ",");
			sb_string(s, run->inputs[i].name);
			sb_putu(s, ":", at);
		}
		sb_puts(s, "},\"outputs\":{");
		for (unsigned i = 0; i < run->nout; i++, at++) {
			g->bufs[at] = make_buf(g->nn, run->outputs[i].data, run->outputs[i].size, DRM_KWNN_BUF_WRITE);
			if (i)
				sb_puts(s, ",");
			sb_string(s, run->outputs[i].name);
			sb_putu(s, ":", at);
		}
		sb_puts(s, "}}");
	}
	sb_puts(s, "]");
	if (s->oom) {
		set_error(g->nn, "out of memory");
		return -ENOMEM;
	}
	*nbufs = n;
	return 0;
}

int kwnn_compute_all(const struct kwnn_run *runs, unsigned n)
{
	unsigned nbufs;
	int err = compute_job(runs, n, &nbufs);
	kwnn_graph *g = err ? NULL : runs[0].graph;

	if (err)
		return err;
	return job_run(g->nn, g->cmd.p, g->cmd.n, g->bufs, nbufs, SMALL_REPLY) ? 0 : -EIO;
}

int kwnn_compute_all_async(const struct kwnn_run *runs, unsigned n)
{
	unsigned nbufs;
	int err = compute_job(runs, n, &nbufs);

	if (err)
		return err;
	kwnn_graph *g = runs[0].graph;
	kwnn *nn = g->nn;
	struct drm_kwnn_submit s = {
		.cmd = (uintptr_t)g->cmd.p, .bufs = (uintptr_t)g->bufs, .cmd_size = g->cmd.n, .nbufs = nbufs,
		.reply_size = SMALL_REPLY, .flags = DRM_KWNN_SUBMIT_EVENT,
	};
	if (nn->debug)
		fprintf(stderr, "kwnn: %9.3f > %s (%u buffers, not waited for)\n", (now_ns() - nn->opened) / 1e6, g->cmd.p, nbufs);
	if (ioctl(nn->fd, DRM_IOCTL_KWNN_SUBMIT, &s) < 0) {
		err = -errno;
		set_error(nn, "submit: %s", strerror(errno));
		return err;
	}
	return s.job;
}

int kwnn_compute(kwnn_graph *g, const struct kwnn_io *inputs, unsigned nin, const struct kwnn_io *outputs, unsigned nout)
{
	const struct kwnn_run run = { g, inputs, nin, outputs, nout };

	return kwnn_compute_all(&run, 1);
}

int kwnn_compute_async(kwnn_graph *g, const struct kwnn_io *inputs, unsigned nin, const struct kwnn_io *outputs, unsigned nout)
{
	const struct kwnn_run run = { g, inputs, nin, outputs, nout };

	return kwnn_compute_all_async(&run, 1);
}

int kwnn_done(kwnn *nn)
{
	struct drm_kwnn_event_done ev;
	ssize_t n = read(nn->fd, &ev, sizeof(ev));

	if (n < 0)
		return errno == EAGAIN || errno == EINTR ? 0 : -errno;
	if (n != sizeof(ev) || ev.base.type != DRM_KWNN_EVENT_DONE)
		return 0;
	return ev.job;
}

int kwnn_wait(kwnn *nn, int job, int timeout_ms)
{
	int64_t deadline = timeout_ms < 0 ? INT64_MAX : timeout_ms == 0 ? 0 : now_ns() + (int64_t)timeout_ms * 1000000;
	unsigned len;
	int status, err;

	if (reply_room(nn, SMALL_REPLY))
		return -ENOMEM;
	err = job_wait(nn, job, deadline, SMALL_REPLY, &status, &len);
	if (err) {
		if (err != -ETIMEDOUT)
			set_error(nn, "wait: %s", strerror(-err));
		return err;
	}
	return job_reply(nn, status, len) ? 0 : -EIO;
}

// ---------------------------------------------------------------------------
// Tensors.

struct kwnn_tensor {
	kwnn *nn;
	unsigned id;
	size_t size;
};

kwnn_tensor *kwnn_tensor_new(kwnn *nn, const struct kwnn_desc *desc, unsigned flags)
{
	struct sbuf cmd = { 0 };
	kwnn_tensor *t = calloc(1, sizeof(*t));

	if (!t) {
		set_error(nn, "out of memory");
		return NULL;
	}
	t->nn = nn;
	t->id = kwnn_id(nn);
	t->size = kwnn_desc_size(nn, desc);
	sb_putu(&cmd, "[{\"op\":\"tensor\",\"id\":", t->id);
	sb_puts(&cmd, ",\"desc\":{\"dataType\":");
	sb_string(&cmd, desc->type);
	sb_puts(&cmd, ",\"shape\":");
	sb_shape(&cmd, desc->shape, desc->rank);
	sb_printf(&cmd, ",\"readable\":%s,\"writable\":%s}}]", flags & KWNN_TENSOR_READABLE ? "true" : "false",
		  flags & KWNN_TENSOR_WRITABLE ? "true" : "false");
	if (cmd.oom || !job_run(nn, cmd.p, cmd.n, NULL, 0, SMALL_REPLY)) {
		if (cmd.oom)
			set_error(nn, "out of memory");
		free(cmd.p);
		free(t);
		return NULL;
	}
	free(cmd.p);
	return t;
}

void kwnn_tensor_free(kwnn_tensor *t)
{
	char cmd[64];

	if (!t)
		return;
	int n = cmd_put(cmd, sizeof(cmd), "[{\"op\":\"destroy\",\"ids\":[", t->id, "]}]");
	char saved[sizeof(t->nn->err)];
	memcpy(saved, t->nn->err, sizeof(saved));
	job_run(t->nn, cmd, n, NULL, 0, SMALL_REPLY);
	memcpy(t->nn->err, saved, sizeof(saved));
	free(t);
}

size_t kwnn_tensor_size(const kwnn_tensor *t)
{
	return t->size;
}

// A tensor's write or read; @op is the message up to the tensor's number.
static int tensor_io(kwnn_tensor *t, const char *op, void *data, size_t size, unsigned flags)
{
	struct drm_kwnn_buf buf = make_buf(t->nn, data, size, flags);
	char cmd[80];
	int n = cmd_put(cmd, sizeof(cmd), op, t->id, ",\"buf\":0}]");

	return job_run(t->nn, cmd, n, &buf, 1, SMALL_REPLY) ? 0 : -EIO;
}

int kwnn_tensor_write(kwnn_tensor *t, const void *data, size_t size)
{
	return tensor_io(t, "[{\"op\":\"write\",\"tensor\":", (void *)data, size, DRM_KWNN_BUF_READ);
}

int kwnn_tensor_read(kwnn_tensor *t, void *data, size_t size)
{
	return tensor_io(t, "[{\"op\":\"read\",\"tensor\":", data, size, DRM_KWNN_BUF_WRITE);
}

int kwnn_dispatch(kwnn_graph *g, const struct kwnn_binding *inputs, unsigned nin, const struct kwnn_binding *outputs, unsigned nout)
{
	struct sbuf cmd = { 0 };
	int err;

	sb_putu(&cmd, "[{\"op\":\"dispatch\",\"graph\":", g->id);
	sb_puts(&cmd, ",\"inputs\":{");
	for (unsigned i = 0; i < nin; i++) {
		if (i)
			sb_puts(&cmd, ",");
		sb_string(&cmd, inputs[i].name);
		sb_putu(&cmd, ":", inputs[i].tensor->id);
	}
	sb_puts(&cmd, "},\"outputs\":{");
	for (unsigned i = 0; i < nout; i++) {
		if (i)
			sb_puts(&cmd, ",");
		sb_string(&cmd, outputs[i].name);
		sb_putu(&cmd, ":", outputs[i].tensor->id);
	}
	sb_puts(&cmd, "}}]");
	if (cmd.oom) {
		set_error(g->nn, "out of memory");
		err = -ENOMEM;
	} else {
		err = job_run(g->nn, cmd.p, cmd.n, NULL, 0, SMALL_REPLY) ? 0 : -EIO;
	}
	free(cmd.p);
	return err;
}
