// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
/*
 * kwnn: the guest's tool for its neural network accelerator (kwnn, the
 * host's WebNN; .agents/nn.md), on libkwnn (nn/lib). `kwbox nn` in the kw
 * layer.
 *
 *   kwnn [-d KIND | -o JSON] COMMAND ...
 *
 * -d asks the browser for a kind of device, one of default, cpu, gpu and
 * npu (kwnn-tool.h says with which options); -o gives the context's
 * options as they are (MLContextOptions, JSON). Both are hints: info and
 * devices say what the browser gave.
 *
 *   kwnn info [-v | --limits]   the device and what its context can do: -v
 *                               lists every operation with the data types
 *                               of its first operand, --limits prints
 *                               opSupportLimits() as JSON
 *   kwnn test                   small graphs of each kind, checked against
 *                               C: operations by name, constants of every
 *                               size, tensors, jobs not waited for, and
 *                               what the browser refuses. Operations the
 *                               context lacks are skipped
 *   kwnn bench [-n RUNS] [-c CPU] [round] [data] [conv]
 *                               a job's round trip, tensor data in and out
 *                               (MiB/s), and a convolution against the
 *                               same one in C on the guest's CPU, on CPU
 *                               CPU alone where one is named; all
 *                               three, or the ones named
 *   kwnn blur [-s SIGMA] [-c] [-p WAY] [-b BANDS] [-v] IN.ppm OUT.ppm
 *                               a Gaussian blur of a picture (binary PPM)
 *                               as a WebNN graph; -c also runs it in C on
 *                               the guest's CPU and compares. IN may be
 *                               test:WxH, a generated picture. The graph
 *                               is built the way that runs fastest on
 *                               this device, found by trying the ways on
 *                               a small picture (-v says what each took);
 *                               -p builds one of them: plain, sliced,
 *                               folded, sliced+split, folded+split. And
 *                               the picture is cut into as many bands of
 *                               rows, a graph each, computed together, as
 *                               are fastest here, found by trying on the
 *                               picture (-v); -b says how many, 1 to 8
 *                               (kwnn-tool.h)
 *
 *   kwnn devices [-s SIGMA] [WxH]
 *                               each kind of device in turn: whether the
 *                               browser makes a context for it, what it
 *                               says the context runs on, and what a blur
 *                               takes there (640x480, sigma 4 unless
 *                               given), built the fastest way for it,
 *                               in as many bands as are fastest there
 *
 *   kwnn gui [...]              a window with the blur, the tests and the
 *                               device's description (kwnn-gui.c; in kwbox,
 *                               where this file is built with -DKWNN_GUI)
 *
 * Exit status: 0; 1 a failure; 2 usage; 3 no accelerator (the host has no
 * WebNN, or it is off), which every command says in one line.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <sched.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/ioctl.h>
#include <drm/drm.h>

#include "kwnn-tool.h"

#ifdef KWNN_GUI
int kwnn_gui_main(int argc, char **argv);
#endif

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* The context's options, from -d or -o; NULL: the library's (KWNN_OPTIONS, else none). */
static const char *context_options;
static const char *asked = "default";

static kwnn *open_or_exit(void)
{
	char err[512];
	kwnn *nn = kwnn_open(context_options, err, sizeof(err));

	if (!nn) {
		fprintf(stderr, "kwnn: %s\n", err);
		exit(kwnn_available(NULL, 0) ? 1 : 3);
	}
	return nn;
}

static int cmp_double(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;

	return x < y ? -1 : x > y;
}

static double median(double *v, int n)
{
	qsort(v, n, sizeof(*v), cmp_double);
	return n & 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// --- info -------------------------------------------------------------------

static int info_main(int argc, char **argv)
{
	int verbose = argc > 1 && !strcmp(argv[1], "-v"), limits = argc > 1 && !strcmp(argv[1], "--limits");
	kwnn *nn = open_or_exit();
	const char *const *ops;
	unsigned nops = kwnn_operations(nn, &ops);
	char text[4096], dname[64] = "", ddesc[128] = "";
	struct drm_version v = { .name = dname, .name_len = sizeof(dname) - 1, .desc = ddesc, .desc_len = sizeof(ddesc) - 1 };

	if (limits) {
		puts(kwnn_limits(nn));
		kwnn_close(nn);
		return 0;
	}
	if (ioctl(kwnn_fd(nn), DRM_IOCTL_VERSION, &v) < 0)
		printf("device        %s (no device: a host on a socket, KWNN_LINK)\n", kwnn_path(nn));
	else
		printf("device        %s (%s %d.%d.%d: %s)\n", kwnn_path(nn), dname, v.version_major, v.version_minor, v.version_patchlevel, ddesc);
	printf("host          %s\n", kwnn_description(nn));
	if (context_options)
		printf("asked for     %s: %s\n", asked, context_options);
	printf("accelerated   %s\n", kwnn_accelerated(nn) < 0 ? "the browser does not say" : kwnn_accelerated(nn) ? "yes" : "no");
	printf("operations    %u\n", nops);
	if (kwnn_limit(nn, "input.dataTypes", text, sizeof(text))) {
		// Each type of input tensors with its measured size.
		printf("data types   ");
		for (char *t = strtok(text, "[]\",\n "); t; t = strtok(NULL, "[]\",\n ")) {
			unsigned bits = kwnn_type_bits(nn, t);
			if (bits)
				printf(" %s (%u bits)", t, bits);
			else
				printf(" %s (in graphs only)", t);
		}
		printf("\n");
	}
	if (kwnn_limit(nn, "preferredInputLayout", text, sizeof(text)))
		printf("layout        %s preferred\n", text);
	if (kwnn_limit(nn, "maxTensorByteLength", text, sizeof(text)))
		printf("largest       %s bytes in a tensor\n", text);
	if (verbose) {
		for (unsigned i = 0; i < nops; i++) {
			// The first operand's types: the limits' first member that has any.
			char path[96], first[32] = "";
			const char *limits_text = kwnn_limits(nn), *at;
			snprintf(path, sizeof(path), "\"%s\":{\"", ops[i]);
			at = strstr(limits_text, path);
			if (at)
				sscanf(at + strlen(path), "%31[^\"]", first);
			snprintf(path, sizeof(path), "%s.%s.dataTypes", ops[i], first);
			if (!*first || !kwnn_limit(nn, path, text, sizeof(text)))
				snprintf(text, sizeof(text), "(no limits listed)");
			printf("  %-24s %s %s\n", ops[i], first, text);
		}
	}
	kwnn_close(nn);
	return 0;
}

// --- test -------------------------------------------------------------------

static int failures, skipped, passed;
static kwnn_test_hook *test_hook;
static void *test_hook_arg;

static void result(const char *name, int ok, const char *detail)
{
	if (ok)
		passed++;
	else
		failures++;
	if (test_hook)
		test_hook(test_hook_arg, !!ok, name, detail ? detail : "");
	else
		printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name, detail && *detail ? ": " : "", detail ? detail : "");
}

static int has(kwnn *nn, const char *first, ...)
{
	// (the names are the test's: it skips itself where the context lacks one)
	const char *missing = NULL;
	va_list ap;

	va_start(ap, first);
	for (const char *n = first; n; n = va_arg(ap, const char *))
		if (!kwnn_has_operation(nn, n) && !missing)
			missing = n;
	va_end(ap);
	if (missing) {
		if (test_hook)
			test_hook(test_hook_arg, -1, missing, "the browser has no such operation");
		else
			printf("skip (no %s)\n", missing);
		skipped++;
	}
	return !missing;
}

static int near(const float *a, const float *b, unsigned n, float tol)
{
	for (unsigned i = 0; i < n; i++)
		if (!(fabsf(a[i] - b[i]) <= tol))
			return 0;
	return 1;
}

// y = op(x) for one float32 input and output of @n elements each.
static int run1(kwnn *nn, kwnn_graph *g, const float *x, unsigned nx, float *y, unsigned ny)
{
	struct kwnn_io in = { "x", (void *)x, nx * sizeof(float) }, out = { "y", y, ny * sizeof(float) };

	return kwnn_compute(g, &in, 1, &out, 1);
}

static kwnn_graph *build1(kwnn_builder *b, kwnn_operand y)
{
	const char *names[] = { "y" };

	return kwnn_build(b, names, &y, 1);
}

static void test_arithmetic(kwnn *nn)
{
	if (!has(nn, "add", "mul", "relu", NULL))
		return;
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 2, 3 }, wshape[] = { 3 };
	float w[] = { 1, -2, 3 }, x[] = { 1, 2, 3, 4, 5, 6 }, y[6], want[] = { 0, 0, 8, 3, 0, 17 };
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 2);
	kwnn_operand k = kwnn_constant(b, "float32", wshape, 1, w, sizeof(w));
	kwnn_operand m = kwnn_call(b, "mul", "[%o, %o]", in, k);
	kwnn_operand a = kwnn_call(b, "add", "[%o, %o, {'label': 'bias'}]", m, kwnn_scalar(b, "float32", -1));
	kwnn_graph *g = build1(b, kwnn_call(b, "relu", "[%o]", a));
	int ok = g && !run1(nn, g, x, 6, y, 6) && near(y, want, 6, 0);

	result("arithmetic: relu(x * w - 1), broadcast, a scalar constant", ok, ok ? kwnn_graph_devices(g) : kwnn_error(nn));
	kwnn_graph_free(g);
}

static void test_describe(kwnn *nn)
{
	if (!has(nn, "reshape", "transpose", NULL))
		return;
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 2, 3, 4 }, to[] = { 6, 4 };
	struct kwnn_desc d = { 0 };
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 3);
	kwnn_operand r = kwnn_call(b, "transpose", "[%o]", kwnn_call(b, "reshape", "[%o, %*u]", in, 2u, to));
	int ok = !kwnn_describe(b, r, &d) && d.rank == 2 && d.shape[0] == 4 && d.shape[1] == 6 && !strcmp(d.type, "float32");
	char text[64];

	snprintf(text, sizeof(text), "%s [%u, %u]", d.type, d.shape[0], d.shape[1]);
	result("describe: the browser's shape inference", ok, ok ? text : kwnn_error(nn));
	kwnn_builder_free(b);
}

static void test_numbers(kwnn *nn)
{
	if (!has(nn, "clamp", NULL))
		return;
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 4 };
	float x[] = { -1e30f, -1, 2.5f, 1e30f }, y[4], want[] = { -1e30f, -1, 2, 2 };
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);
	kwnn_graph *g = build1(b, kwnn_call(b, "clamp", "[%o, {'minValue': %g, 'maxValue': %g}]", in, -INFINITY, 2.0));
	int ok = g && !run1(nn, g, x, 4, y, 4) && near(y, want, 4, 0);

	result("numbers: an infinity in an option", ok, ok ? "" : kwnn_error(nn));
	kwnn_graph_free(g);
}

static void test_conv(kwnn *nn)
{
	if (!has(nn, "conv2d", NULL))
		return;
	enum { H = 9, W = 11, C = 3, K = 3, O = 4 };
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 1, H, W, C }, fshape[] = { O, K, K, C }, pad[] = { 1, 1, 1, 1 };
	static float x[H * W * C], f[O * K * K * C], y[H * W * O], want[H * W * O];

	for (unsigned i = 0; i < sizeof(x) / sizeof(*x); i++)
		x[i] = (float)((i * 37) % 17) - 8;
	for (unsigned i = 0; i < sizeof(f) / sizeof(*f); i++)
		f[i] = (float)((i * 29) % 7) - 3;
	for (int o = 0; o < O; o++)
		for (int r = 0; r < H; r++)
			for (int c = 0; c < W; c++) {
				float acc = 0;
				for (int i = 0; i < K; i++)
					for (int j = 0; j < K; j++) {
						int rr = r + i - 1, cc = c + j - 1;
						if (rr < 0 || rr >= H || cc < 0 || cc >= W)
							continue;
						for (int ch = 0; ch < C; ch++)
							acc += x[(rr * W + cc) * C + ch] * f[((o * K + i) * K + j) * C + ch];
					}
				want[(r * W + c) * O + o] = acc;
			}
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 4);
	kwnn_operand filter = kwnn_constant(b, "float32", fshape, 4, f, sizeof(f));
	kwnn_graph *g = build1(b, kwnn_call(b, "conv2d", "[%o, %o, {'inputLayout': 'nhwc', 'filterLayout': 'ohwi', 'padding': %*u}]", in, filter, 4u, pad));
	int ok = g && !run1(nn, g, x, H * W * C, y, H * W * O) && near(y, want, H * W * O, 1e-3f);

	result("conv2d: 3x3, padded, nhwc, against C", ok, ok ? "" : kwnn_error(nn));
	kwnn_graph_free(g);
}

static void test_lists(kwnn *nn)
{
	if (!has(nn, "split", "concat", NULL))
		return;
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 6 };
	float x[] = { 1, 2, 3, 4, 5, 6 }, y[6], want[] = { 5, 6, 3, 4, 1, 2 };
	kwnn_operand parts[3], back[3];
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);
	int err = kwnn_calln(b, parts, 3, "split", "[%o, %u]", in, 3u);

	back[0] = parts[2], back[1] = parts[1], back[2] = parts[0];
	kwnn_graph *g = err ? NULL : build1(b, kwnn_call(b, "concat", "[%*o, %u]", 3u, back, 0u));
	int ok = g && !run1(nn, g, x, 6, y, 6) && near(y, want, 6, 0);

	result("lists: split gives three operands, concat takes a list", ok, ok ? "" : kwnn_error(nn));
	if (err)
		kwnn_builder_free(b);
	kwnn_graph_free(g);
}

static void test_constants(kwnn *nn)
{
	if (!has(nn, "add", NULL))
		return;
	// A constant copied into the job, one sent at once, and many in one builder.
	enum { BIG = 300000, MANY = 200 };
	float *big = malloc(BIG * sizeof(float)), *y = malloc(BIG * sizeof(float)), x = 0.5f;
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { BIG }, one[] = { 1 }, none = 0;
	kwnn_operand in = kwnn_input(b, "x", "float32", &none, 0);
	kwnn_operand sum = kwnn_constant(b, "float32", shape, 1, big, BIG * sizeof(float));
	int ok;

	for (int i = 0; i < BIG; i++)
		big[i] = i;
	// (the big constant was read during kwnn_constant(): what is there now is not what the graph has)
	sum = kwnn_constant(b, "float32", shape, 1, big, BIG * sizeof(float));
	memset(big, 0, BIG * sizeof(float));
	for (int i = 0; i < MANY; i++) {
		float v = 1;
		sum = kwnn_call(b, "add", "[%o, %o]", sum, kwnn_constant(b, "float32", one, 1, &v, sizeof(v)));
	}
	kwnn_graph *g = build1(b, kwnn_call(b, "add", "[%o, %o]", sum, in));
	struct kwnn_io i0 = { "x", &x, sizeof(x) }, o0 = { "y", y, BIG * sizeof(float) };
	ok = g && !kwnn_compute(g, &i0, 1, &o0, 1);
	for (int i = 0; ok && i < BIG; i += 997)
		ok = y[i] == (float)i + MANY + 0.5f;
	result("constants: 1.2 MB read during the call, 200 small ones in one job", ok, ok ? "" : kwnn_error(nn));
	kwnn_graph_free(g);
	free(big);
	free(y);
}

static void test_tensors(kwnn *nn)
{
	if (!has(nn, "mul", NULL))
		return;
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 3 };
	struct kwnn_desc d = { "float32", 1, { 3 } };
	float x[] = { 1, 2, 3 }, y[3] = { 0 }, want[] = { 16, 32, 48 };
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);
	kwnn_graph *g = build1(b, kwnn_call(b, "mul", "[%o, %o]", in, kwnn_scalar(b, "float32", 2)));
	kwnn_tensor *t0 = kwnn_tensor_new(nn, &d, KWNN_TENSOR_READABLE | KWNN_TENSOR_WRITABLE);
	kwnn_tensor *t1 = kwnn_tensor_new(nn, &d, KWNN_TENSOR_READABLE | KWNN_TENSOR_WRITABLE);
	int ok = g && t0 && t1 && !kwnn_tensor_write(t0, x, sizeof(x));

	// Four dispatches from one tensor to the other and back: nothing crosses in between.
	for (int i = 0; ok && i < 4; i++) {
		struct kwnn_binding bi = { "x", i & 1 ? t1 : t0 }, bo = { "y", i & 1 ? t0 : t1 };
		ok = !kwnn_dispatch(g, &bi, 1, &bo, 1);
	}
	ok = ok && !kwnn_tensor_read(t0, y, sizeof(y)) && near(y, want, 3, 0);
	result("tensors: written once, dispatched four times, read once", ok, ok ? "" : kwnn_error(nn));
	kwnn_tensor_free(t0);
	kwnn_tensor_free(t1);
	kwnn_graph_free(g);
}

static void test_async(kwnn *nn)
{
	if (!has(nn, "add", NULL))
		return;
	enum { JOBS = 8 };
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 2 };
	float x[JOBS][2], y[JOBS][2];
	int jobs[JOBS], ok = 1, events = 0;
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);
	kwnn_graph *g = build1(b, kwnn_call(b, "add", "[%o, %o]", in, in));

	for (int i = 0; g && i < JOBS; i++) {
		struct kwnn_io i0 = { "x", x[i], sizeof(x[i]) }, o0 = { "y", y[i], sizeof(y[i]) };
		x[i][0] = i, x[i][1] = -i;
		jobs[i] = kwnn_compute_async(g, &i0, 1, &o0, 1);
		ok = ok && jobs[i] > 0;
	}
	// Each job's event, through poll(), then its end.
	while (g && ok && events < JOBS) {
		struct pollfd p = { .fd = kwnn_fd(nn), .events = POLLIN };
		if (poll(&p, 1, 5000) <= 0) {
			ok = 0;
			break;
		}
		for (int job; (job = kwnn_done(nn)) > 0; events++)
			ok = ok && !kwnn_wait(nn, job, 0);
	}
	for (int i = 0; g && ok && i < JOBS; i++)
		ok = y[i][0] == 2 * i && y[i][1] == -2 * i;
	result("jobs not waited for: eight at once, each one's event through poll()", g && ok, g && ok ? "" : kwnn_error(nn));
	kwnn_graph_free(g);
}

static void test_together(kwnn *nn)
{
	if (!has(nn, "add", NULL) || !has(nn, "mul", NULL))
		return;
	// Three graphs in one job, each with its part of one array: all dispatched, then the job is done.
	enum { GRAPHS = 3 };
	unsigned shape[] = { 2 };
	float x[2 * GRAPHS], y[2 * GRAPHS];
	kwnn_graph *g[GRAPHS] = { NULL };
	struct kwnn_io ins[GRAPHS], outs[GRAPHS];
	struct kwnn_run runs[GRAPHS];
	int ok = 1, job;

	for (int i = 0; i < GRAPHS; i++) {
		kwnn_builder *b = kwnn_builder_new(nn);
		kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);

		g[i] = build1(b, kwnn_call(b, i ? "mul" : "add", "[%o, %o]", in, i ? kwnn_scalar(b, "float32", i + 2) : in));
		ok = ok && g[i];
		x[2 * i] = i + 1, x[2 * i + 1] = -i - 1;
		ins[i] = (struct kwnn_io){ "x", &x[2 * i], 2 * sizeof(float) }, outs[i] = (struct kwnn_io){ "y", &y[2 * i], 2 * sizeof(float) };
		runs[i] = (struct kwnn_run){ g[i], &ins[i], 1, &outs[i], 1 };
	}
	ok = ok && !kwnn_compute_all(runs, GRAPHS);
	for (int i = 0; ok && i < GRAPHS; i++)
		ok = y[2 * i] == (i ? i + 2 : 2) * (i + 1) && y[2 * i + 1] == -y[2 * i];
	// The same not waited for, the other way round.
	memset(y, 0, sizeof(y));
	for (int i = 0; i < GRAPHS / 2; i++) {
		struct kwnn_run r = runs[i];
		runs[i] = runs[GRAPHS - 1 - i], runs[GRAPHS - 1 - i] = r;
	}
	job = ok ? kwnn_compute_all_async(runs, GRAPHS) : 0;
	ok = ok && job > 0 && !kwnn_wait(nn, job, 5000);
	while (kwnn_done(nn) > 0)
		;	/* (its event) */
	for (int i = 0; ok && i < GRAPHS; i++)
		ok = y[2 * i] == (i ? i + 2 : 2) * (i + 1) && y[2 * i + 1] == -y[2 * i];
	result("graphs together: three in one job, waited for and not", ok, ok ? "" : kwnn_error(nn));
	for (int i = 0; i < GRAPHS; i++)
		kwnn_graph_free(g[i]);
}

static void test_refusals(kwnn *nn)
{
	// A name that is no operation, and arguments the browser refuses, each in its own words.
	kwnn_builder *b = kwnn_builder_new(nn);
	unsigned shape[] = { 2, 3 };
	kwnn_operand in = kwnn_input(b, "x", "float32", shape, 2);
	kwnn_graph *g = build1(b, kwnn_call(b, "noSuchOperation", "[%o]", in));
	int ok = !g && strstr(kwnn_error(nn), "noSuchOperation");

	result("refusals: an operation the browser does not have", ok, kwnn_error(nn));
	kwnn_graph_free(g);
	if (!kwnn_has_operation(nn, "matmul"))
		return;
	b = kwnn_builder_new(nn);
	in = kwnn_input(b, "x", "float32", shape, 2);
	g = build1(b, kwnn_call(b, "matmul", "[%o, %o]", in, in));
	ok = !g && strstr(kwnn_error(nn), "matmul: ") && strstr(kwnn_error(nn), "Error");
	result("refusals: shapes that do not multiply", ok, kwnn_error(nn));
	kwnn_graph_free(g);
	// The context still works.
	b = kwnn_builder_new(nn);
	in = kwnn_input(b, "x", "float32", shape, 2);
	g = build1(b, kwnn_call(b, "matmul", "[%o, %o]", in, kwnn_call(b, "transpose", "[%o]", in)));
	result("refusals: the context goes on", g != NULL, g ? "" : kwnn_error(nn));
	kwnn_graph_free(g);
}

int kwnn_run_tests(kwnn *nn, kwnn_test_hook *hook, void *arg)
{
	failures = skipped = passed = 0;
	test_hook = hook;
	test_hook_arg = arg;
	test_arithmetic(nn);
	test_describe(nn);
	test_numbers(nn);
	test_conv(nn);
	test_lists(nn);
	test_constants(nn);
	test_tensors(nn);
	test_async(nn);
	test_together(nn);
	test_refusals(nn);
	test_hook = NULL;
	return failures;
}

static int test_main(void)
{
	kwnn *nn = open_or_exit();

	printf("kwnn test: %s on %s\n", kwnn_description(nn), kwnn_path(nn));
	kwnn_run_tests(nn, NULL, NULL);
	kwnn_close(nn);
	printf("kwnn test: %d passed, %d skipped, %d failure(s)\n", passed, skipped, failures);
	return failures ? 1 : 0;
}

// --- blur -------------------------------------------------------------------

static int blur_main(int argc, char **argv)
{
	double sigma = 4;
	int cpu = 0, verbose = 0, w = 0, h = 0, k, arg = 1, bands = 0;
	const struct blur_plan *way = NULL;
	struct blur_tuning tuning = { 0 };

	for (; arg < argc && argv[arg][0] == '-' && argv[arg][1]; arg++) {
		if (!strcmp(argv[arg], "-s") && arg + 1 < argc)
			sigma = atof(argv[++arg]);
		else if (!strcmp(argv[arg], "-b") && arg + 1 < argc && atoi(argv[arg + 1]) >= 1 && atoi(argv[arg + 1]) <= BLUR_BANDS)
			bands = atoi(argv[++arg]);
		else if (!strcmp(argv[arg], "-c"))
			cpu = 1;
		else if (!strcmp(argv[arg], "-v"))
			verbose = 1;
		else if (!strcmp(argv[arg], "-p") && arg + 1 < argc && (way = blur_plan_named(argv[arg + 1])))
			arg++;
		else
			return 2;
	}
	if (argc - arg != 2 || !(sigma >= 0.3 && sigma <= 64))
		return 2;
	uint8_t *src = sscanf(argv[arg], "test:%dx%d", &w, &h) == 2 && w > 0 && h > 0 && (long long)w * h <= 64 << 20
		? test_picture(w, h) : read_ppm(argv[arg], &w, &h);
	if (!src)
		return 1;
	float *g = gaussian(sigma, &k);
	if (k / 2 >= w || k / 2 >= h) {
		fprintf(stderr, "kwnn: sigma %g is too wide for a %dx%d picture\n", sigma, w, h);
		return 1;
	}
	size_t n = (size_t)w * h * 4;
	uint8_t *ref = cpu ? malloc(n) : NULL;
	kwnn *nn = open_or_exit();
	// The picture and the result in the device's memory: the browser reads and writes them where they lie.
	uint8_t *pic = kwnn_alloc(nn, n), *dst = kwnn_alloc(nn, n);
	float *fin = NULL, *fout = NULL;
	struct blur bl;
	double t0 = now_ms(), first, best = 1e30;

	if (!pic || !dst) {
		fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
		return 1;
	}
	memcpy(pic, src, n);
	free(src);
	src = pic;
	t0 = now_ms();
	if (blur_graph(nn, &bl, w, h, g, k, &tuning, way, bands))
		return 1;
	double built = now_ms() - t0 - tuning.ms;
	// How many bands, unless -b said: each count built and timed on memory like the picture's.
	while (!bands && blur_bands_step(nn, &bl, &tuning, w, h, g, k))
		;
	if (tuning.bands_built[k > BLUR_CHUNK])
		built = tuning.bands_built[k > BLUR_CHUNK];
	if (!bl.bytes_in)
		fin = kwnn_alloc(nn, n * sizeof(float));
	if (!bl.bytes_out)
		fout = kwnn_alloc(nn, n * sizeof(float));
	if ((!bl.bytes_in && !fin) || (!bl.bytes_out && !fout)) {
		fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
		return 1;
	}
	t0 = now_ms();
	if (blur_run(&bl, src, dst, w, h, fin, fout)) {
		fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
		return 1;
	}
	first = now_ms() - t0;
	for (int i = 0; i < 5; i++) {
		t0 = now_ms();
		if (blur_run(&bl, src, dst, w, h, fin, fout)) {
			fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
			return 1;
		}
		double t = now_ms() - t0;
		best = t < best ? t : best;
	}
	char cut[32] = "";
	double browser = 0;

	if (bl.bands > 1)
		snprintf(cut, sizeof(cut), " in %d bands", bl.bands);
	for (int i = 0; i < bl.bands; i++)
		browser += kwnn_graph_build_ms(bl.graphs[i]);
	printf("%dx%d, sigma %g (%d taps), graph %s%s, padding %s, %s in, %s out, on %s\n", w, h, sigma, k, blur_plan_name(&bl.plan), cut, bl.padding,
	       bl.bytes_in ? "bytes" : "float32", bl.bytes_out ? "bytes" : "float32",
	       *kwnn_graph_devices(bl.graphs[0]) ? kwnn_graph_devices(bl.graphs[0]) : "the host's choice");
	if (tuning.ntried && (verbose || tuning.ntried > 1)) {
		printf("tuned         in %.1f ms on a %dx%d picture:", tuning.ms, tuning.probe_w, tuning.probe_h);
		for (unsigned i = 0; i < tuning.ntried; i++) {
			if (tuning.tried[i].ms < 0)
				printf("%s %s refused", i ? "," : "", blur_plan_name(&tuning.tried[i].plan));
			else
				printf("%s %s %.1f ms", i ? "," : "", blur_plan_name(&tuning.tried[i].plan), tuning.tried[i].ms);
		}
		printf("\n");
	}
	if (!bands && (verbose || bl.bands > 1)) {
		const double *ms = tuning.bands_ms[k > BLUR_CHUNK];

		printf("bands         in %.1f ms on the picture:", tuning.bands_took[k > BLUR_CHUNK]);
		for (unsigned i = 0, said = 0; i < BLUR_BAND_COUNTS; i++)
			if (ms[i] >= 0)
				printf("%s %d %.1f ms", said++ ? "," : "", blur_band_counts[i], ms[i]);
		printf("\n");
	}
	printf("accelerator   build %.1f ms (%.1f ms in the browser), first run %.1f ms, then %.1f ms\n", built, browser, first, best);
	if (cpu) {
		int worst = 0;
		t0 = now_ms();
		blur_cpu(src, ref, w, h, g, k);
		double t = now_ms() - t0;
		for (size_t i = 0; i < n; i++) {
			int d = abs(dst[i] - ref[i]);
			worst = d > worst ? d : worst;
		}
		printf("guest CPU     %.1f ms in C: the accelerator is %.1f times as fast; the pictures differ by at most %d of 255\n", t,
		       t / best, worst);
		// (float32 arithmetic agrees to within 1; a device that computes in half precision may be a level or two off)
		if (worst > 3 && !strcmp(bl.padding, "reflection")) {
			fprintf(stderr, "kwnn: the two blurs differ\n");
			return 1;
		}
	}
	if (write_ppm(argv[arg + 1], dst, w, h))
		return 1;
	blur_free(&bl);
	blur_tuning_reset(nn, &tuning);
	kwnn_close(nn);
	return 0;
}

// --- devices ----------------------------------------------------------------

static int devices_main(int argc, char **argv)
{
	double sigma = 4;
	int w = 640, h = 480, k, arg = 1, made = 0;

	for (; arg < argc; arg++) {
		if (!strcmp(argv[arg], "-s") && arg + 1 < argc)
			sigma = atof(argv[++arg]);
		else if (sscanf(argv[arg], "%dx%d", &w, &h) != 2)
			return 2;
	}
	if (!(sigma >= 0.3 && sigma <= 64) || w < 8 || h < 8 || (long long)w * h > 64 << 20)
		return 2;
	float *g = gaussian(sigma, &k);
	if (k / 2 >= w || k / 2 >= h) {
		fprintf(stderr, "kwnn: sigma %g is too wide for a %dx%d picture\n", sigma, w, h);
		return 1;
	}
	if (!kwnn_available(NULL, 0)) {
		fprintf(stderr, "kwnn: no accelerator: no /dev/accel device with the kwnn driver (the host has no WebNN, or it is off)\n");
		return 3;
	}
	size_t n = (size_t)w * h * 4;
	uint8_t *pic = test_picture(w, h);

	printf("kwnn devices: a %dx%d blur, sigma %g (%d taps), on each kind of device the browser is asked for\n", w, h, sigma, k);
	printf("%-9s %-12s %-12s %-14s %-6s %10s  %s\n", "asked", "accelerated", "ran on", "graph", "bands", "a blur", "tuned and built in");
	for (unsigned i = 0; i < KWNN_KINDS; i++) {
		char err[512];
		kwnn *nn = kwnn_open(kwnn_kinds[i].options, err, sizeof(err));
		struct blur_tuning tuning = { 0 };
		struct blur bl;
		double best = 1e30, t0;

		if (!nn) {
			printf("%-9s no context: %s\n", kwnn_kinds[i].name, err);
			continue;
		}
		uint8_t *src = kwnn_alloc(nn, n), *dst = kwnn_alloc(nn, n);
		float *fin = malloc(n * sizeof(float)), *fout = malloc(n * sizeof(float));
		if (!src || !dst || !fin || !fout) {
			printf("%-9s %s\n", kwnn_kinds[i].name, src && dst ? "out of memory" : kwnn_error(nn));
			kwnn_close(nn);
			continue;
		}
		memcpy(src, pic, n);
		t0 = now_ms();
		if (blur_graph(nn, &bl, w, h, g, k, &tuning, NULL, 0)) {
			printf("%-9s the blur cannot be built: %s\n", kwnn_kinds[i].name, kwnn_error(nn));
			kwnn_close(nn);
			continue;
		}
		while (blur_bands_step(nn, &bl, &tuning, w, h, g, k))
			;
		double built = now_ms() - t0;
		for (int run = 0; run < 8; run++) {
			t0 = now_ms();
			if (blur_run(&bl, src, dst, w, h, fin, fout)) {
				best = -1;
				break;
			}
			if (run)
				best = now_ms() - t0 < best ? now_ms() - t0 : best;
		}
		if (best < 0)
			printf("%-9s the blur fails: %s\n", kwnn_kinds[i].name, kwnn_error(nn));
		else
			printf("%-9s %-12s %-12s %-14s %-6d %7.1f ms  %.0f ms\n", kwnn_kinds[i].name,
			       kwnn_accelerated(nn) < 0 ? "not said" : kwnn_accelerated(nn) ? "yes" : "no",
			       *kwnn_graph_devices(bl.graphs[0]) ? kwnn_graph_devices(bl.graphs[0]) : "not said", blur_plan_name(&bl.plan), bl.bands, best, built);
		made += best >= 0;
		free(fin), free(fout);
		blur_tuning_reset(nn, &tuning);
		kwnn_close(nn);
	}
	free(pic), free(g);
	return made ? 0 : 1;
}

// --- bench ------------------------------------------------------------------

static int bench_main(int argc, char **argv)
{
	int runs = 50, round = 0, data = 0, conv = 0;

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-n") && i + 1 < argc)
			runs = atoi(argv[++i]);
		else if (!strcmp(argv[i], "-c") && i + 1 < argc) {
			// On one CPU: a job from another than CPU 0 goes there first (the host's calls are CPU 0's).
			cpu_set_t set;
			int cpu = atoi(argv[++i]);

			CPU_ZERO(&set);
			if (cpu < 0 || cpu >= CPU_SETSIZE)
				return 2;
			CPU_SET(cpu, &set);
			if (sched_setaffinity(0, sizeof(set), &set)) {
				fprintf(stderr, "kwnn: CPU %s: %s\n", argv[i], strerror(errno));
				return 1;
			}
		}
		else if (!strcmp(argv[i], "round"))
			round = 1;
		else if (!strcmp(argv[i], "data"))
			data = 1;
		else if (!strcmp(argv[i], "conv"))
			conv = 1;
		else
			return 2;
	}
	if (runs < 1)
		return 2;
	if (!round && !data && !conv)
		round = data = conv = 1;
	kwnn *nn = open_or_exit();
	double *t = malloc(runs * sizeof(*t));

	printf("kwnn bench: %s, %d runs each\n", kwnn_description(nn), runs);
	if (round && kwnn_has_operation(nn, "add")) {
		// The cost of a job: four floats in, four out, in the program's memory and in the device's.
		kwnn_builder *b = kwnn_builder_new(nn);
		unsigned shape[] = { 4 };
		float mine[8] = { 1, 2, 3, 4 }, *dev = kwnn_alloc(nn, sizeof(mine));
		double us[2] = { 0, 0 };
		kwnn_operand in = kwnn_input(b, "x", "float32", shape, 1);
		kwnn_graph *g = build1(b, kwnn_call(b, "add", "[%o, %o]", in, in));
		if (!g) {
			fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
			return 1;
		}
		// (the two kinds in turn, three times, and the best median of each: the host's own timing varies)
		for (int pass = 0; pass < 6; pass++) {
			int k = pass & 1;
			float *x = k ? dev : mine;
			if (!x)
				continue;
			memcpy(x, mine, 4 * sizeof(float));
			run1(nn, g, x, 4, x + 4, 4);
			for (int i = 0; i < runs; i++) {
				double t0 = now_ms();
				if (run1(nn, g, x, 4, x + 4, 4) || x[7] != 8) {
					fprintf(stderr, "kwnn: the round trip failed: %s\n", kwnn_error(nn));
					return 1;
				}
				t[i] = now_ms() - t0;
			}
			double m = median(t, runs) * 1000;
			us[k] = us[k] && us[k] < m ? us[k] : m;
		}
		printf("round trip    %.0f us (median; write, dispatch and read of 16 bytes in one job); %.0f us in the device's memory\n", us[0], us[1]);
		kwnn_graph_free(g);
		kwnn_free(nn, dev);
	}
	if (data && kwnn_has_operation(nn, "identity") && limit_has(nn, "input.dataTypes", "uint8")) {
		for (unsigned mib = 1; mib <= 16; mib *= 4) {
			// Bytes through the device and back, untouched: the program's memory, then the device's.
			kwnn_builder *b = kwnn_builder_new(nn);
			unsigned n = mib << 20, shape[] = { n };
			kwnn_operand in = kwnn_input(b, "x", "uint8", shape, 1);
			kwnn_graph *g = build1(b, kwnn_call(b, "identity", "[%o]", in));
			int rounds = runs < 20 ? runs : 20;

			uint8_t *mem[2][2] = { { malloc(n), malloc(n) }, { kwnn_alloc(nn, n), kwnn_alloc(nn, n) } };
			double best[2] = { 0, 0 };

			if (!g || !mem[0][0] || !mem[0][1] || !mem[1][0] || !mem[1][1]) {
				fprintf(stderr, "kwnn: %u MiB: %s\n", mib, kwnn_error(nn));
				return 1;
			}
			for (int pass = 0; pass < 4; pass++) {
				int k = pass & 1;
				uint8_t *x = mem[k][0], *y = mem[k][1];
				struct kwnn_io i0 = { "x", x, n }, o0 = { "y", y, n };

				for (unsigned i = 0; i < n; i++)
					x[i] = (uint8_t)((i + pass) * 2654435761u >> 24);
				if (kwnn_compute(g, &i0, 1, &o0, 1) || memcmp(x, y, n)) {
					fprintf(stderr, "kwnn: %u MiB through identity: %s\n", mib, *kwnn_error(nn) ? kwnn_error(nn) : "the bytes came back changed");
					return 1;
				}
				for (int i = 0; i < rounds; i++) {
					double t0 = now_ms();
					if (kwnn_compute(g, &i0, 1, &o0, 1))
						return 1;
					t[i] = now_ms() - t0;
				}
				double ms = median(t, rounds);
				best[k] = best[k] && best[k] < ms ? best[k] : ms;
			}
			for (int k = 0; k < 2; k++)
				printf("data          %2u MiB in and out in %6.2f ms: %4.0f MiB/s each way (%s memory)\n", mib, best[k], mib / (best[k] / 1000),
				       k ? "the device's" : "the program's");
			free(mem[0][0]), free(mem[0][1]);
			kwnn_free(nn, mem[1][0]), kwnn_free(nn, mem[1][1]);
			kwnn_graph_free(g);
		}
	}
	if (conv && kwnn_has_operation(nn, "conv2d")) {
		// A 3x3 convolution of 32 channels on 128x128, here and in C.
		enum { H = 128, W = 128, C = 32 };
		kwnn_builder *b = kwnn_builder_new(nn);
		unsigned shape[] = { 1, H, W, C }, fshape[] = { C, 3, 3, C }, pad[] = { 1, 1, 1, 1 };
		size_t n = (size_t)H * W * C;
		float *x = kwnn_alloc(nn, n * sizeof(float)), *y = kwnn_alloc(nn, n * sizeof(float)), *ref = calloc(n, sizeof(float));
		float *f = malloc((size_t)C * 9 * C * sizeof(float));

		if (!x || !y) {
			fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
			return 1;
		}
		int rounds = runs < 10 ? runs : 10;

		for (size_t i = 0; i < n; i++)
			x[i] = (float)((i * 37) % 255) / 255;
		for (size_t i = 0; i < (size_t)C * 9 * C; i++)
			f[i] = ((float)((i * 29) % 13) - 6) / 64;
		kwnn_operand in = kwnn_input(b, "x", "float32", shape, 4);
		kwnn_operand filter = kwnn_constant(b, "float32", fshape, 4, f, (size_t)C * 9 * C * sizeof(float));
		kwnn_graph *g = build1(b, kwnn_call(b, "conv2d", "[%o, %o, {'inputLayout': 'nhwc', 'filterLayout': 'ohwi', 'padding': %*u}]", in, filter, 4u, pad));
		if (!g || run1(nn, g, x, n, y, n)) {
			fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
			return 1;
		}
		for (int i = 0; i < rounds; i++) {
			double t0 = now_ms();
			if (run1(nn, g, x, n, y, n))
				return 1;
			t[i] = now_ms() - t0;
		}
		double ms = median(t, rounds), macs = (double)H * W * C * 9 * C;
		double t0 = now_ms();
		for (int o = 0; o < C; o++)
			for (int r = 0; r < H; r++)
				for (int i = 0; i < 3; i++) {
					int rr = r + i - 1;
					if (rr < 0 || rr >= H)
						continue;
					for (int c = 0; c < W; c++)
						for (int j = 0; j < 3; j++) {
							int cc = c + j - 1;
							if (cc < 0 || cc >= W)
								continue;
							const float *px = x + ((size_t)rr * W + cc) * C, *fk = f + (((size_t)o * 3 + i) * 3 + j) * C;
							float acc = 0;
							for (int ch = 0; ch < C; ch++)
								acc += px[ch] * fk[ch];
							ref[((size_t)r * W + c) * C + o] += acc;
						}
				}
		double cpu = now_ms() - t0;
		printf("convolution   %.1f ms on the accelerator (%.2f G multiply-adds/s), %.1f ms in C on the guest's CPU: %.1f times as fast%s\n", ms,
		       macs / ms / 1e6, cpu, cpu / ms, near(y, ref, n, 1e-2f) ? "" : "; THE RESULTS DIFFER");
		kwnn_graph_free(g);
		kwnn_free(nn, x), kwnn_free(nn, y), free(ref), free(f);
	}
	kwnn_close(nn);
	return 0;
}

#ifdef KWNN_GUI
extern int kwnn_gui_kind;
#endif

int main(int argc, char **argv)
{
	int r = 2;

	// kwnn [-d KIND | -o JSON] COMMAND ...
	while (argc > 2 && (!strcmp(argv[1], "-d") || !strcmp(argv[1], "-o"))) {
		if (argv[1][1] == 'o') {
			context_options = argv[2], asked = "these options";
		} else {
			unsigned i = 0;

			while (i < KWNN_KINDS && strcmp(argv[2], kwnn_kinds[i].name))
				i++;
			if (i == KWNN_KINDS) {
				argc = 0;
				break;
			}
			context_options = kwnn_kinds[i].options, asked = kwnn_kinds[i].name;
#ifdef KWNN_GUI
			kwnn_gui_kind = i;
#endif
		}
		argv[2] = argv[0], argv += 2, argc -= 2;
	}
	const char *cmd = argc > 1 ? argv[1] : argc ? "info" : "";

	if (!strcmp(cmd, "info"))
		r = info_main(argc - 1, argv + 1);
	else if (!strcmp(cmd, "test") && argc == 2)
		r = test_main();
	else if (!strcmp(cmd, "bench"))
		r = bench_main(argc - 1, argv + 1);
	else if (!strcmp(cmd, "blur"))
		r = blur_main(argc - 1, argv + 1);
	else if (!strcmp(cmd, "devices"))
		r = devices_main(argc - 1, argv + 1);
#ifdef KWNN_GUI
	else if (!strcmp(cmd, "gui"))
		return kwnn_gui_main(argc - 1, argv + 1);
#endif
	if (r == 2)
		fprintf(stderr, "usage: kwnn [-d default|cpu|gpu|npu | -o JSON] [info [-v | --limits] | test | bench [-n RUNS] [-c CPU] [round] [data] [conv] | "
				"blur [-s SIGMA] [-c] [-p WAY] [-b BANDS] [-v] IN.ppm|test:WxH OUT.ppm | devices [-s SIGMA] [WxH] | gui [--log] [--size WxH] [PICTURE.ppm]]\n");
	return r;
}
