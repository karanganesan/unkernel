// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
/*
 * A program of the guest's own, as someone there would write it: built
 * against the kw layer's libkwnn (its kwnn.h, libkwnn.so.1 and kwnn.pc,
 * guest/base/build.sh) and the device's uAPI header, not against nn/lib's
 * sources. test/nn.test.ts builds it for each libc with the flags the
 * layer's pkg-config file gives and runs it in that libc's distro image:
 *
 *	cc app.c $(pkg-config --cflags --libs kwnn) -o app && ./app
 *
 * It prints "ok NAME" lines and "app: N passed, M failed"; exit 1 if any
 * failed, 3 without an accelerator.
 */
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>

#include <kwnn.h>
#include <drm/kwnn_accel.h>

static int passed, failed;

static void check(const char *name, int ok)
{
	printf("%s %s\n", ok ? "ok  " : "FAIL", name);
	ok ? passed++ : failed++;
}

int main(void)
{
	char err[256];
	kwnn *nn = kwnn_open(NULL, err, sizeof(err));
	unsigned shape[] = { 2, 3 }, three[] = { 3 };
	float in[6] = { 1, 2, 3, 4, 5, 6 }, w[3] = { 1, -2, 3 }, out[6], *mem;
	const char *names[] = { "y" };
	struct kwnn_io x_io = { "x", in, sizeof(in) }, y_io = { "y", out, sizeof(out) };
	struct drm_version version = { 0 };
	struct drm_kwnn_info info = { 0 };
	struct drm_kwnn_dev_query query = { .type = DRM_KWNN_DEV_QUERY_INFO, .size = sizeof(info), .pointer = (uintptr_t)&info };
	char driver[16] = "";
	struct kwnn_desc desc;
	kwnn_builder *b;
	kwnn_operand x, y;
	kwnn_graph *g;

	if (!nn) {
		printf("app: no accelerator: %s\n", err);
		return 3;
	}
	printf("app: %s on %s\n", kwnn_description(nn), kwnn_path(nn));

	/* y = relu(x * w - 1), the operations by their names; the build takes the builder. */
	b = kwnn_builder_new(nn);
	x = kwnn_input(b, "x", "float32", shape, 2);
	y = kwnn_call(b, "mul", "[%o, %o]", x, kwnn_constant(b, "float32", three, 1, w, sizeof(w)));
	y = kwnn_call(b, "relu", "[%o]", kwnn_call(b, "add", "[%o, %o]", y, kwnn_scalar(b, "float32", -1)));
	g = kwnn_build(b, names, &y, 1);
	check("a graph is built", g != NULL);
	if (!g)
		printf("     %s\n", kwnn_error(nn));
	check("it computes", g && !kwnn_compute(g, &x_io, 1, &y_io, 1) &&
	      out[0] == 0 && out[1] == 0 && out[2] == 8 && out[3] == 3 && out[4] == 0 && out[5] == 17);

	/* The same in the device's memory, which the host reads and fills in place. */
	mem = kwnn_alloc(nn, 2 * sizeof(in));
	check("the device's memory", mem != NULL);
	if (mem && g) {
		struct kwnn_io mx = { "x", mem, sizeof(in) }, my = { "y", mem + 6, sizeof(out) };

		memcpy(mem, in, sizeof(in));
		check("it computes there", !kwnn_compute(g, &mx, 1, &my, 1) && !memcmp(mem + 6, out, sizeof(out)));
		kwnn_free(nn, mem);
	}
	/* Calls go to the host with the next describe or build: what it refuses shows there. */
	b = kwnn_builder_new(nn);
	x = kwnn_input(b, "x", "float32", shape, 2);
	y = kwnn_call(b, "noSuchOperation", "[%o]", x);
	check("what the host refuses is said", kwnn_describe(b, y, &desc) < 0 && strstr(kwnn_error(nn), "noSuchOperation"));
	kwnn_builder_free(b);

	/* The device by its uAPI header, as a program without the library would ask it. */
	version.name = driver, version.name_len = sizeof(driver) - 1;
	check("the uAPI header: the driver's name", !ioctl(kwnn_fd(nn), DRM_IOCTL_VERSION, &version) && !strcmp(driver, "kwnn"));
	check("the uAPI header: a job's limits", !ioctl(kwnn_fd(nn), DRM_IOCTL_KWNN_DEV_QUERY, &query) && info.max_cmd_size >= 4096 && info.max_bufs >= 16);

	kwnn_graph_free(g);
	kwnn_close(nn);
	printf("app: %d passed, %d failed\n", passed, failed);
	return failed ? 1 : 0;
}
