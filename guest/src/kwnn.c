// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
/*
 * kwnn: the guest's tool for its neural network accelerator (kwnn, the
 * host's WebNN; .agents/nn.md), on libkwnn (nn/lib). `kwbox nn` in the kw
 * layer.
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
 *   kwnn bench [-n RUNS] [round] [data] [conv]
 *                               a job's round trip, tensor data in and out
 *                               (MiB/s), and a convolution against the
 *                               same one in C on the guest's CPU; all
 *                               three, or the ones named
 *   kwnn blur [-s SIGMA] [-c] IN.ppm OUT.ppm
 *                               a Gaussian blur of a picture (binary PPM)
 *                               as a WebNN graph; -c also runs it in C on
 *                               the guest's CPU and compares. IN may be
 *                               test:WxH, a generated picture
 *
 * Exit status: 0; 1 a failure; 2 usage; 3 no accelerator (the host has no
 * WebNN, or it is off), which every command says in one line.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/ioctl.h>
#include <drm/drm.h>

#include "../../nn/lib/kwnn.h"

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static kwnn *open_or_exit(void)
{
	char err[512];
	kwnn *nn = kwnn_open(NULL, err, sizeof(err));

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
	ioctl(kwnn_fd(nn), DRM_IOCTL_VERSION, &v);
	printf("device        %s (%s %d.%d.%d: %s)\n", kwnn_path(nn), dname, v.version_major, v.version_minor, v.version_patchlevel, ddesc);
	printf("host          %s\n", kwnn_description(nn));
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

static void result(const char *name, int ok, const char *detail)
{
	if (ok)
		passed++;
	else
		failures++;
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

static int test_main(void)
{
	kwnn *nn = open_or_exit();

	printf("kwnn test: %s on %s\n", kwnn_description(nn), kwnn_path(nn));
	test_arithmetic(nn);
	test_describe(nn);
	test_numbers(nn);
	test_conv(nn);
	test_lists(nn);
	test_constants(nn);
	test_tensors(nn);
	test_async(nn);
	test_refusals(nn);
	kwnn_close(nn);
	printf("kwnn test: %d passed, %d skipped, %d failure(s)\n", passed, skipped, failures);
	return failures ? 1 : 0;
}

// --- blur -------------------------------------------------------------------

// A separable Gaussian of RGBA bytes: sigma's kernel, reflected at the borders.
static float *gaussian(double sigma, int *taps)
{
	int r = (int)ceil(3 * sigma), k = 2 * r + 1;
	float *g = malloc(k * sizeof(*g));
	double sum = 0;

	for (int i = 0; i < k; i++)
		sum += g[i] = (float)exp(-((i - r) * (double)(i - r)) / (2 * sigma * sigma));
	for (int i = 0; i < k; i++)
		g[i] = (float)(g[i] / sum);
	*taps = k;
	return g;
}

static void blur_cpu(const uint8_t *src, uint8_t *dst, int w, int h, const float *g, int k)
{
	int r = k / 2;
	float *tmp = malloc((size_t)w * h * 4 * sizeof(float)), *line = malloc((size_t)(w > h ? w : h) * 4 * sizeof(float));

	for (int y = 0; y < h; y++) {
		const uint8_t *row = src + (size_t)y * w * 4;
		float *out = tmp + (size_t)y * w * 4;
		for (int x = 0; x < w; x++) {
			float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
			for (int i = 0; i < k; i++) {
				int xx = x + i - r;
				xx = xx < 0 ? -xx : xx >= w ? 2 * w - 2 - xx : xx;
				const uint8_t *p = row + xx * 4;
				a0 += p[0] * g[i], a1 += p[1] * g[i], a2 += p[2] * g[i], a3 += p[3] * g[i];
			}
			out[x * 4] = a0, out[x * 4 + 1] = a1, out[x * 4 + 2] = a2, out[x * 4 + 3] = a3;
		}
	}
	for (int y = 0; y < h; y++) {
		memset(line, 0, (size_t)w * 4 * sizeof(float));
		for (int i = 0; i < k; i++) {
			int yy = y + i - r;
			yy = yy < 0 ? -yy : yy >= h ? 2 * h - 2 - yy : yy;
			const float *row = tmp + (size_t)yy * w * 4;
			for (int x = 0; x < w * 4; x++)
				line[x] += row[x] * g[i];
		}
		uint8_t *out = dst + (size_t)y * w * 4;
		for (int x = 0; x < w * 4; x++) {
			float v = line[x] < 0 ? 0 : line[x] > 255 ? 255 : line[x];
			out[x] = (uint8_t)lrintf(v);
		}
	}
	free(tmp);
	free(line);
}

static int limit_has(kwnn *nn, const char *path, const char *type)
{
	char text[1024], quoted[40];

	if (!kwnn_limit(nn, path, text, sizeof(text)))
		return 0;
	snprintf(quoted, sizeof(quoted), "\"%s\"", type);
	return strstr(text, quoted) != NULL;
}

// The blur as a graph, as far as this context can: bytes in and out where it casts them.
struct blur {
	kwnn_graph *graph;
	int bytes_in, bytes_out;
	const char *padding;
};

static int blur_graph(kwnn *nn, struct blur *bl, int w, int h, const float *g, int k)
{
	static const char *const modes[] = { "reflection", "edge", "constant" };
	unsigned r = k / 2, shape[] = { 1, h, w, 4 }, begin[] = { 0, r, r, 0 }, row[] = { 4, 1, k, 1 }, col[] = { 4, k, 1, 1 };
	float *filter = malloc((size_t)4 * k * sizeof(float));
	char why[512] = "";

	for (int c = 0; c < 4; c++)
		memcpy(filter + c * k, g, k * sizeof(float));
	bl->bytes_in = limit_has(nn, "cast.input.dataTypes", "uint8") && limit_has(nn, "input.dataTypes", "uint8");
	bl->bytes_out = limit_has(nn, "cast.output.dataTypes", "uint8") && limit_has(nn, "output.dataTypes", "uint8") &&
			kwnn_has_operation(nn, "clamp") && kwnn_has_operation(nn, "roundEven");
	bl->graph = NULL;
	// Reflection keeps the borders from darkening; a context without it pads with the edge, or zeros.
	for (unsigned m = 0; m < 3 && !bl->graph; m++) {
		kwnn_builder *b = kwnn_builder_new(nn);
		const char *conv = "[%o, %o, {'inputLayout': 'nhwc', 'filterLayout': 'ohwi', 'groups': 4}]";
		const char *names[] = { "blurred" };
		kwnn_operand y = kwnn_input(b, "image", bl->bytes_in ? "uint8" : "float32", shape, 4);

		if (bl->bytes_in)
			y = kwnn_call(b, "cast", "[%o, 'float32']", y);
		y = kwnn_call(b, "pad", "[%o, %*u, %*u, {'mode': %s}]", y, 4u, begin, 4u, begin, modes[m]);
		y = kwnn_call(b, "conv2d", conv, y, kwnn_constant(b, "float32", row, 4, filter, (size_t)4 * k * sizeof(float)));
		y = kwnn_call(b, "conv2d", conv, y, kwnn_constant(b, "float32", col, 4, filter, (size_t)4 * k * sizeof(float)));
		if (bl->bytes_out) {
			y = kwnn_call(b, "clamp", "[%o, {'minValue': 0, 'maxValue': 255}]", y);
			y = kwnn_call(b, "cast", "[%o, 'uint8']", kwnn_call(b, "roundEven", "[%o]", y));
		}
		bl->graph = kwnn_build(b, names, &y, 1);
		bl->padding = modes[m];
		if (!bl->graph && !*why)
			snprintf(why, sizeof(why), "%s", kwnn_error(nn));
	}
	free(filter);
	if (!bl->graph)
		fprintf(stderr, "kwnn: the blur cannot be built here: %s\n", why);
	return bl->graph ? 0 : -1;
}

// One blur of @src into @dst (RGBA bytes) on the graph.
static int blur_run(struct blur *bl, const uint8_t *src, uint8_t *dst, int w, int h, float *fin, float *fout)
{
	size_t n = (size_t)w * h * 4;
	struct kwnn_io in = { "image", (void *)src, n }, out = { "blurred", dst, n };

	if (!bl->bytes_in) {
		for (size_t i = 0; i < n; i++)
			fin[i] = src[i];
		in.data = fin;
		in.size = n * sizeof(float);
	}
	if (!bl->bytes_out) {
		out.data = fout;
		out.size = n * sizeof(float);
	}
	if (kwnn_compute(bl->graph, &in, 1, &out, 1))
		return -1;
	if (!bl->bytes_out)
		for (size_t i = 0; i < n; i++)
			dst[i] = (uint8_t)lrintf(fout[i] < 0 ? 0 : fout[i] > 255 ? 255 : fout[i]);
	return 0;
}

// A picture with edges, gradients and fine detail, so that a blur shows.
static uint8_t *test_picture(int w, int h)
{
	uint8_t *p = malloc((size_t)w * h * 4);

	for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++) {
			uint8_t *px = p + ((size_t)y * w + x) * 4;
			int check = ((x / 32) ^ (y / 32)) & 1;
			double dx = x - w * 0.5, dy = y - h * 0.5, d = sqrt(dx * dx + dy * dy);
			int ring = fmod(d, 48) < 6;
			px[0] = ring ? 255 : (uint8_t)(x * 255 / (w > 1 ? w - 1 : 1));
			px[1] = ring ? 255 : check ? 220 : 40;
			px[2] = ring ? 255 : (uint8_t)(y * 255 / (h > 1 ? h - 1 : 1));
			px[3] = 255;
			if (((x + y) & 15) == 0)
				px[0] = px[1] = px[2] = 0;
		}
	return p;
}

static uint8_t *read_ppm(const char *path, int *w, int *h)
{
	FILE *f = fopen(path, "rb");
	int max = 0;
	uint8_t *rgba = NULL;

	if (!f) {
		fprintf(stderr, "kwnn: %s: %s\n", path, strerror(errno));
		return NULL;
	}
	// P6, then width, height and the largest value, with comments between them.
	char magic[3] = "";
	int vals[3], n = 0, c;
	if (fscanf(f, "%2s", magic) == 1 && !strcmp(magic, "P6")) {
		while (n < 3) {
			c = fgetc(f);
			if (c == '#') {
				while ((c = fgetc(f)) != '\n' && c != EOF)
					;
			} else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
				continue;
			} else if (c == EOF) {
				break;
			} else {
				ungetc(c, f);
				if (fscanf(f, "%d", &vals[n]) != 1)
					break;
				n++;
			}
		}
		fgetc(f);
	}
	if (n == 3) {
		*w = vals[0], *h = vals[1], max = vals[2];
	}
	if (n != 3 || max != 255 || *w <= 0 || *h <= 0 || (long long)*w * *h > 64 << 20) {
		fprintf(stderr, "kwnn: %s is not a binary PPM (P6) of 8-bit samples\n", path);
		fclose(f);
		return NULL;
	}
	rgba = malloc((size_t)*w * *h * 4);
	for (long i = 0; i < (long)*w * *h; i++) {
		uint8_t rgb[3];
		if (fread(rgb, 1, 3, f) != 3) {
			fprintf(stderr, "kwnn: %s is cut short\n", path);
			free(rgba);
			fclose(f);
			return NULL;
		}
		rgba[i * 4] = rgb[0], rgba[i * 4 + 1] = rgb[1], rgba[i * 4 + 2] = rgb[2], rgba[i * 4 + 3] = 255;
	}
	fclose(f);
	return rgba;
}

static int write_ppm(const char *path, const uint8_t *rgba, int w, int h)
{
	FILE *f = fopen(path, "wb");

	if (!f) {
		fprintf(stderr, "kwnn: %s: %s\n", path, strerror(errno));
		return -1;
	}
	fprintf(f, "P6\n%d %d\n255\n", w, h);
	for (long i = 0; i < (long)w * h; i++)
		fwrite(rgba + i * 4, 1, 3, f);
	return fclose(f);
}

static int blur_main(int argc, char **argv)
{
	double sigma = 4;
	int cpu = 0, w = 0, h = 0, k, arg = 1;

	for (; arg < argc && argv[arg][0] == '-' && argv[arg][1]; arg++) {
		if (!strcmp(argv[arg], "-s") && arg + 1 < argc)
			sigma = atof(argv[++arg]);
		else if (!strcmp(argv[arg], "-c"))
			cpu = 1;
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
	if (blur_graph(nn, &bl, w, h, g, k))
		return 1;
	if (!bl.bytes_in)
		fin = kwnn_alloc(nn, n * sizeof(float));
	if (!bl.bytes_out)
		fout = kwnn_alloc(nn, n * sizeof(float));
	if ((!bl.bytes_in && !fin) || (!bl.bytes_out && !fout)) {
		fprintf(stderr, "kwnn: %s\n", kwnn_error(nn));
		return 1;
	}
	double built = now_ms() - t0;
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
	printf("%dx%d, sigma %g (%d taps), padding %s, %s in, %s out, on %s\n", w, h, sigma, k, bl.padding,
	       bl.bytes_in ? "bytes" : "float32", bl.bytes_out ? "bytes" : "float32",
	       *kwnn_graph_devices(bl.graph) ? kwnn_graph_devices(bl.graph) : "the host's choice");
	printf("accelerator   build %.1f ms (%.1f ms in the browser), first run %.1f ms, then %.1f ms\n", built,
	       kwnn_graph_build_ms(bl.graph), first, best);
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
		if (worst > 1 && !strcmp(bl.padding, "reflection")) {
			fprintf(stderr, "kwnn: the two blurs differ\n");
			return 1;
		}
	}
	if (write_ppm(argv[arg + 1], dst, w, h))
		return 1;
	kwnn_graph_free(bl.graph);
	kwnn_close(nn);
	return 0;
}

// --- bench ------------------------------------------------------------------

static int bench_main(int argc, char **argv)
{
	int runs = 50, round = 0, data = 0, conv = 0;

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-n") && i + 1 < argc)
			runs = atoi(argv[++i]);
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
				if (run1(nn, g, x, 4, x + 4, 4) || x[7] != 8)
					return 1;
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

int main(int argc, char **argv)
{
	const char *cmd = argc > 1 ? argv[1] : "info";
	int r = 2;

	if (!strcmp(cmd, "info"))
		r = info_main(argc - 1, argv + 1);
	else if (!strcmp(cmd, "test") && argc == 2)
		r = test_main();
	else if (!strcmp(cmd, "bench"))
		r = bench_main(argc - 1, argv + 1);
	else if (!strcmp(cmd, "blur"))
		r = blur_main(argc - 1, argv + 1);
	if (r == 2)
		fprintf(stderr, "usage: kwnn [info [-v | --limits] | test | bench [-n RUNS] [round] [data] [conv] | blur [-s SIGMA] [-c] IN.ppm|test:WxH OUT.ppm]\n");
	return r;
}
