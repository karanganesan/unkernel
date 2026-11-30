// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
/*
 * What kwnn's command (kwnn.c) and its window (kwnn-gui.c) share: the blur
 * as a WebNN graph and in C, the pictures it works on, and the tool's
 * tests with a hook for their results.
 */
#ifndef KWNN_TOOL_H
#define KWNN_TOOL_H

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../nn/lib/kwnn.h"

#include <time.h>

/*
 * What to ask a browser for a kind of device (the tool's -d, the window's D). MLContextOptions is the
 * browser's affair and still changing (.agents/nn.md, WebNN): these are the members that today's Chromium
 * (deviceType) and the draft (powerPreference, accelerated) read, and a browser ignores the ones it does
 * not have. A hint, as WebNN has it: the browser says what it gave (kwnn_accelerated(), a graph's
 * kwnn_graph_devices()). Any other options go as they are (the tool's -o, KWNN_OPTIONS).
 */
static const struct kwnn_kind {
	const char *name, *options;
} kwnn_kinds[] = {
	{ "default", NULL },
	{ "cpu", "{\"deviceType\":\"cpu\",\"accelerated\":false}" },
	{ "gpu", "{\"deviceType\":\"gpu\",\"powerPreference\":\"high-performance\",\"accelerated\":true}" },
	{ "npu", "{\"deviceType\":\"npu\",\"powerPreference\":\"low-power\",\"accelerated\":true}" },
};
#define KWNN_KINDS (sizeof(kwnn_kinds) / sizeof(kwnn_kinds[0]))

/* A test's result: 1 passed, 0 failed, -1 skipped (kwnn.c). */
typedef void kwnn_test_hook(void *arg, int result, const char *name, const char *detail);
/* Run the tool's tests on @nn, each result to @hook; returns how many failed. */
int kwnn_run_tests(kwnn *nn, kwnn_test_hook *hook, void *arg);

static double blur_now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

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

// The same blur in C, in two passes over rows [y0, y1): pass 0 blurs the
// rows of @src along x into @tmp (floats), pass 1 the columns of @tmp into
// @dst. A program with something else to do meanwhile does it in pieces.
static void blur_cpu_rows(const uint8_t *src, float *tmp, uint8_t *dst, int w, int h, const float *g, int k, int pass, int y0, int y1)
{
	int r = k / 2;

	if (!pass) {
		for (int y = y0; y < y1; y++) {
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
		return;
	}
	float *line = malloc((size_t)w * 4 * sizeof(float));
	for (int y = y0; y < y1; y++) {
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
	free(line);
}

static void blur_cpu(const uint8_t *src, uint8_t *dst, int w, int h, const float *g, int k)
{
	float *tmp = malloc((size_t)w * h * 4 * sizeof(float));

	blur_cpu_rows(src, tmp, dst, w, h, g, k, 0, 0, h);
	blur_cpu_rows(src, tmp, dst, w, h, g, k, 1, 0, h);
	free(tmp);
}

static int limit_has(kwnn *nn, const char *path, const char *type)
{
	char text[1024], quoted[40];

	if (!kwnn_limit(nn, path, text, sizeof(text)))
		return 0;
	snprintf(quoted, sizeof(quoted), "\"%s\"", type);
	return strstr(text, quoted) != NULL;
}

/*
 * The blur as a graph. The same blur can be built in several ways, and
 * which is fastest is the device's affair, so it is measured, not known:
 * blur_graph() builds each way the context takes on a small picture, runs
 * it, keeps the fastest (blur_tune()), and builds that one for the picture.
 * The ways differ in:
 *
 *   reflect  the borders mirrored by slices, reversed and joined, on the
 *            bytes, instead of pad's reflection
 *   fold     the pixels across a pass as the channels of one depthwise
 *            convolution (a picture seen as [1, H, 1, 4W]: one output
 *            position a row, wide vectors), instead of 4 channels at
 *            every pixel
 *   chunk    a kernel longer than this many taps as a sum of shorter
 *            convolutions, each over its own part
 *   quant    quantizeLinear for the way back to bytes (it rounds to even
 *            and saturates), instead of clamp, roundEven and cast
 *
 * On Chromium's LiteRT (XNNPACK on the CPU) "folded" is 3 times as fast as
 * "plain" up to 25 taps and 8 times beyond (.agents/nn.md, The demo); what
 * a GPU or an NPU prefers, the tuning finds. Every way gives the same
 * pixels as blur_cpu() to within 1 of 255.
 *
 * And the picture can be cut into bands of rows, a graph for each, which
 * takes its band with the rows above and below that the kernel reaches
 * and gives the band blurred; one job computes them all
 * (kwnn_compute_all()). A browser that computes graphs at the same time
 * (Chromium's does, on the CPU a graph a thread) is then done sooner, and
 * the pixels are the same. How many bands is measured as well, on the
 * picture itself (blur_bands_step()).
 */
#define BLUR_CHUNK 25	/* the longest kernel XNNPACK's depthwise convolution takes in one pass: a candidate, kept where it measures faster */

struct blur_plan {
	int reflect, fold, chunk, quant;
};

static const struct blur_plan blur_plans[] = {
	{ .reflect = 1, .fold = 1, .chunk = BLUR_CHUNK, .quant = 1 },	/* folded+split */
	{ .reflect = 1, .fold = 0, .chunk = BLUR_CHUNK, .quant = 1 },	/* sliced+split */
	{ .reflect = 1, .fold = 1, .quant = 1 },			/* folded */
	{ .reflect = 1, .fold = 0, .quant = 1 },			/* sliced */
	{ 0 },								/* plain */
};
#define BLUR_PLANS (sizeof(blur_plans) / sizeof(blur_plans[0]))

static const char *blur_plan_name(const struct blur_plan *p)
{
	return p->fold ? p->chunk ? "folded+split" : "folded" : p->reflect ? p->chunk ? "sliced+split" : "sliced" : "plain";
}

static const struct blur_plan *blur_plan_named(const char *name)
{
	for (unsigned i = 0; i < BLUR_PLANS; i++)
		if (!strcmp(name, blur_plan_name(&blur_plans[i])))
			return &blur_plans[i];
	return NULL;
}

#define BLUR_BANDS 8	/* at most */
static const int blur_band_counts[] = { 1, 2, 3, 4, 6, BLUR_BANDS };	/* the counts tried, in this order */
#define BLUR_BAND_COUNTS (sizeof(blur_band_counts) / sizeof(blur_band_counts[0]))

/*
 * What tuning found: the fastest way for kernels up to BLUR_CHUNK taps,
 * and for longer ones, and what the last tuning of the ways tried; and for
 * each of the two the bands that are fastest on a picture of
 * bands_w x bands_h.
 */
struct blur_tuning {
	int have[2];
	struct blur_plan plan[2];
	unsigned ntried;
	struct {
		struct blur_plan plan;
		double ms;	/* a run on the small picture; < 0: it cannot be built here */
	} tried[BLUR_PLANS];
	int probe_w, probe_h;
	double ms;	/* what the tuning took */
	struct blur *caps;	/* what the context takes, asked once (blur_caps()) */
	/* The bands (blur_bands_step()): the count kept so far, the next to try (an index, BLUR_BAND_COUNTS: all tried), what each took. */
	int bands[2], bands_next[2], bands_w, bands_h;
	double bands_ms[2][BLUR_BAND_COUNTS], bands_took[2], bands_built[2];	/* (built: what building the count kept took, 0: it was not built here) */
	void *room_in, *room_out;	/* the device's memory for the timed runs */
	size_t room;
};

struct blur {
	kwnn_graph *graphs[BLUR_BANDS];	/* one for each band */
	int bands, cut[BLUR_BANDS + 1];	/* band i is rows [cut[i], cut[i + 1]) */
	int reach;	/* the rows above and below a band that its graph takes too: the kernel's half */
	int bytes_in, bytes_out;
	const char *padding;
	struct blur_plan plan;
	/* what the context takes (blur_caps()) */
	int can_reflect, reflect_bytes, can_fold, can_quant, can_round;
};

static void blur_free(struct blur *bl)
{
	for (int i = 0; i < bl->bands; i++)
		kwnn_graph_free(bl->graphs[i]);
	bl->bands = 0;
}

/* Forget what was tuned (for another context); @nn is the context it was tuned on, NULL if that is gone. */
static void blur_tuning_reset(kwnn *nn, struct blur_tuning *t)
{
	if (nn)
		kwnn_free(nn, t->room_in), kwnn_free(nn, t->room_out);
	free(t->caps);
	memset(t, 0, sizeof(*t));
}

static void blur_caps(kwnn *nn, struct blur *bl)
{
	static const char *const moves[] = { "slice.input.dataTypes", "reverse.input.dataTypes", "concat.inputs.dataTypes" };

	bl->can_quant = kwnn_has_operation(nn, "quantizeLinear") && limit_has(nn, "quantizeLinear.zeroPoint.dataTypes", "uint8") &&
			limit_has(nn, "quantizeLinear.input.dataTypes", "float32");
	bl->bytes_in = limit_has(nn, "cast.input.dataTypes", "uint8") && limit_has(nn, "input.dataTypes", "uint8");
	bl->can_round = limit_has(nn, "cast.output.dataTypes", "uint8") && kwnn_has_operation(nn, "clamp") && kwnn_has_operation(nn, "roundEven");
	bl->bytes_out = limit_has(nn, "output.dataTypes", "uint8") && (bl->can_quant || bl->can_round);
	bl->can_reflect = kwnn_has_operation(nn, "slice") && kwnn_has_operation(nn, "reverse") && kwnn_has_operation(nn, "concat");
	bl->reflect_bytes = bl->bytes_in;
	for (unsigned i = 0; i < 3; i++)
		bl->reflect_bytes = bl->reflect_bytes && limit_has(nn, moves[i], "uint8");
	bl->can_fold = kwnn_has_operation(nn, "transpose") && kwnn_has_operation(nn, "reshape");
}

// A convolution's filter: the @len taps at @g for each of @c channels. Its room is kept: a constant's bytes are
// read during kwnn_constant(), and memory that was written before costs no page faults, which were most of a
// build's time on the guest's side (5 ms for 256 KB of new pages). Filled by doubling, a few large copies.
static float *blur_filter(const float *g, size_t len, size_t c)
{
	static float *room;
	static size_t have;
	size_t n = len * c;

	if (n > have) {
		float *p = realloc(room, n * sizeof(float));

		if (!p)
			return NULL;
		room = p, have = n;
	}
	memcpy(room, g, len * sizeof(float));
	for (size_t at = len; at < n;) {
		size_t more = at < n - at ? at : n - at;

		memcpy(room + at, room, more * sizeof(float));
		at += more;
	}
	return room;
}

// @y, of @dims (nhwc), with @before mirrored elements before it and @after after it along @axis; @dims grows.
static kwnn_operand blur_reflect(kwnn_builder *b, kwnn_operand y, unsigned axis, unsigned before, unsigned after, unsigned dims[4])
{
	unsigned start[4] = { 0, 0, 0, 0 }, size[4] = { dims[0], dims[1], dims[2], dims[3] };
	kwnn_operand lo = 0, hi = 0;

	if (before) {
		start[axis] = 1, size[axis] = before;
		lo = kwnn_call(b, "slice", "[%o, %*u, %*u]", y, 4u, start, 4u, size);
		lo = kwnn_call(b, "reverse", "[%o, {'axes': [%u]}]", lo, axis);
	}
	if (after) {
		start[axis] = dims[axis] - 1 - after, size[axis] = after;
		hi = kwnn_call(b, "slice", "[%o, %*u, %*u]", y, 4u, start, 4u, size);
		hi = kwnn_call(b, "reverse", "[%o, {'axes': [%u]}]", hi, axis);
	}
	dims[axis] += before + after;
	if (before && after)
		return kwnn_call(b, "concat", "[[%o, %o, %o], %u]", lo, y, hi, axis);
	if (before)
		return kwnn_call(b, "concat", "[[%o, %o], %u]", lo, y, axis);
	return after ? kwnn_call(b, "concat", "[[%o, %o], %u]", y, hi, axis) : y;
}

// A depthwise convolution of @y, of @dims (nhwc), with the kernel g[0..k) along @axis (1 or 2), where @dims
// shrinks by k - 1: in pieces of at most @chunk taps (0: in one), each over its own part of @y, summed.
// With @zeros (so many before and after), the convolution pads by itself, with zeros (whole kernels only).
static kwnn_operand blur_conv(kwnn_builder *b, kwnn_operand y, const float *g, int k, unsigned axis, unsigned dims[4], int chunk, const unsigned *zeros)
{
	unsigned c = dims[3], n = dims[axis] - (k - 1);
	int step = chunk > 0 && chunk < k ? chunk : k;
	kwnn_operand sum = 0;

	if (zeros) {
		unsigned shape[4] = { c, axis == 1 ? k : 1, axis == 2 ? k : 1, 1 };
		unsigned pads[4] = { axis == 1 ? zeros[0] : 0, axis == 1 ? zeros[1] : 0, axis == 2 ? zeros[0] : 0, axis == 2 ? zeros[1] : 0 };
		float *f = blur_filter(g, k, c);

		if (!f)
			return 0;
		dims[axis] = n + zeros[0] + zeros[1];
		return kwnn_call(b, "conv2d", "[%o, %o, {'inputLayout': 'nhwc', 'filterLayout': 'ohwi', 'groups': %u, 'padding': %*u}]", y,
				 kwnn_constant(b, "float32", shape, 4, f, (size_t)c * k * sizeof(float)), c, 4u, pads);
	}

	for (int at = 0; at < k; at += step) {
		int len = k - at < step ? k - at : step;
		unsigned shape[4] = { c, axis == 1 ? len : 1, axis == 2 ? len : 1, 1 }, start[4] = { 0, 0, 0, 0 }, size[4] = { dims[0], dims[1], dims[2], c };
		float *f = blur_filter(g + at, len, c);
		kwnn_operand part = y, o;

		if (!f)
			return 0;
		start[axis] = at, size[axis] = n + len - 1;
		if (step < k)
			part = kwnn_call(b, "slice", "[%o, %*u, %*u]", y, 4u, start, 4u, size);
		o = kwnn_call(b, "conv2d", "[%o, %o, {'inputLayout': 'nhwc', 'filterLayout': 'ohwi', 'groups': %u}]", part,
			      kwnn_constant(b, "float32", shape, 4, f, (size_t)c * len * sizeof(float)), c);
		sum = sum ? kwnn_call(b, "add", "[%o, %o]", sum, o) : o;
	}
	dims[axis] = n;
	return sum;
}

// The blur of rows [y0, y1) of a @w x @h picture built one way: a graph that takes those rows with up to k / 2
// rows of the picture above and below them (what the picture does not have is mirrored, as its sides are) and
// gives the rows blurred. @mode is pad's where the plan pads. NULL where the context refuses it (kwnn_error()
// says why).
static kwnn_graph *blur_way(kwnn *nn, const struct blur *bl, int w, int h, int y0, int y1, const float *g, int k, const struct blur_plan *plan, const char *mode)
{
	unsigned r = k / 2, above = y0 < (int)r ? y0 : r, below = h - y1 < (int)r ? h - y1 : r, before = r - above, after = r - below;
	unsigned dims[4] = { 1, y1 - y0 + above + below, w, 4 }, begin[4] = { 0, before, r, 0 }, end[4] = { 0, after, r, 0 };
	unsigned swap[4] = { 0, 2, 1, 3 }, ones[4] = { 1, 1, 1, 1 }, shape[4], sides[2] = { r, r }, ends[2] = { before, after };
	const char *names[] = { "blurred" };
	const float one = 1;
	const uint8_t zero = 0;
	kwnn_builder *b = kwnn_builder_new(nn);
	kwnn_operand y;
	int floats = !bl->bytes_in;

	if (!b)
		return NULL;
	y = kwnn_input(b, "image", floats ? "float32" : "uint8", dims, 4);
	if (plan->reflect) {
		if (!floats && !bl->reflect_bytes)
			y = kwnn_call(b, "cast", "[%o, 'float32']", y), floats = 1;
		y = blur_reflect(b, y, 2, r, r, dims);
		y = blur_reflect(b, y, 1, before, after, dims);
	}
	if (!floats)
		y = kwnn_call(b, "cast", "[%o, 'float32']", y);
	int zeros = !plan->reflect && !strcmp(mode, "zeros");	/* no pad at all: the convolutions pad, with zeros */

	if (!plan->reflect && !zeros) {
		y = kwnn_call(b, "pad", "[%o, %*u, %*u, {'mode': %s}]", y, 4u, begin, 4u, end, mode);
		dims[1] += before + after, dims[2] += 2 * r;
	}
	// y: float32 [1, y1 - y0 + 2r, w + 2r, 4]
	if (plan->fold) {
		// along x: the picture turned, each column's pixels the channels
		y = kwnn_call(b, "transpose", "[%o, {'permutation': %*u}]", y, 4u, swap);
		shape[0] = 1, shape[1] = dims[2], shape[2] = 1, shape[3] = dims[1] * 4;
		y = kwnn_call(b, "reshape", "[%o, %*u]", y, 4u, shape);
		y = blur_conv(b, y, g, k, 1, shape, plan->chunk, NULL);
		dims[2] = shape[1];
		shape[2] = dims[1], shape[3] = 4;
		y = kwnn_call(b, "reshape", "[%o, %*u]", y, 4u, shape);
		y = kwnn_call(b, "transpose", "[%o, {'permutation': %*u}]", y, 4u, swap);
		// along y: each row's pixels the channels
		shape[0] = 1, shape[1] = dims[1], shape[2] = 1, shape[3] = dims[2] * 4;
		y = kwnn_call(b, "reshape", "[%o, %*u]", y, 4u, shape);
		y = blur_conv(b, y, g, k, 1, shape, plan->chunk, NULL);
		dims[1] = shape[1];
		y = kwnn_call(b, "reshape", "[%o, %*u]", y, 4u, dims);
	} else {
		y = blur_conv(b, y, g, k, 2, dims, plan->chunk, zeros ? sides : NULL);
		y = blur_conv(b, y, g, k, 1, dims, plan->chunk, zeros ? ends : NULL);
	}
	if (bl->bytes_out && bl->can_quant && (plan->quant || !bl->can_round)) {
		y = kwnn_call(b, "quantizeLinear", "[%o, %o, %o]", y, kwnn_constant(b, "float32", ones, 4, &one, sizeof(one)),
			      kwnn_constant(b, "uint8", ones, 4, &zero, sizeof(zero)));
	} else if (bl->bytes_out) {
		y = kwnn_call(b, "clamp", "[%o, {'minValue': 0, 'maxValue': 255}]", y);
		y = kwnn_call(b, "cast", "[%o, 'uint8']", kwnn_call(b, "roundEven", "[%o]", y));
	}
	return kwnn_build(b, names, &y, 1);
}

// The blur built one way in @bands bands of about as many rows each: bl->graphs. -1 where the context refuses it.
static int blur_make(kwnn *nn, struct blur *bl, int w, int h, const float *g, int k, const struct blur_plan *plan, const char *mode, int bands)
{
	bl->plan = *plan;
	bl->reach = k / 2;
	bl->bands = 0;
	for (int i = 0; i <= bands; i++)
		bl->cut[i] = (int)((int64_t)i * h / bands);
	for (int i = 0; i < bands; i++) {
		bl->graphs[i] = blur_way(nn, bl, w, h, bl->cut[i], bl->cut[i + 1], g, k, plan, mode);
		if (!bl->graphs[i]) {
			blur_free(bl);
			return -1;
		}
		bl->bands = i + 1;
	}
	return 0;
}

// Can the picture be cut into so many bands for this kernel: each at least as many rows as the kernel reaches, and 16?
static int blur_bands_fit(int h, int k, int bands)
{
	return bands == 1 || (bands <= BLUR_BANDS && h / bands >= k / 2 && h / bands >= 16);
}

// Can @plan be built for this picture at all (before the context is asked)?
static int blur_plan_fits(const struct blur *bl, const struct blur_plan *plan, int w, int h, int k)
{
	if (plan->reflect && (!bl->can_reflect || k / 2 >= w - 1 || k / 2 >= h - 1))
		return 0;
	if (plan->fold && !bl->can_fold)
		return 0;
	return 1;
}

static int blur_run(struct blur *bl, const uint8_t *src, uint8_t *dst, int w, int h, float *fin, float *fout);

/*
 * Find the fastest way for kernels of @k taps: each way that fits, built
 * for a picture of at most 256x256, run five times (once where a run
 * takes a tenth of a second), the fastest of its last four kept. Ways
 * that differ only in how they cut a kernel are one way when the kernel
 * is short.
 */
static void blur_tune(kwnn *nn, struct blur *bl, struct blur_tuning *t, int w, int h, const float *g, int k)
{
	int pw = w > 256 ? 256 : w, ph = h > 256 ? 256 : h, class = k > BLUR_CHUNK, best = -1;
	size_t n = (size_t)pw * ph * 4;
	double t0 = blur_now_ms();
	uint8_t *src = malloc(n), *dst = malloc(n);
	float *fin = malloc(n * sizeof(float)), *fout = malloc(n * sizeof(float));

	// Any picture will do for the timing: one made without the guest's (software) floating point.
	for (size_t i = 0; src && i < n; i++)
		src[i] = (uint8_t)(i * 2654435761u >> 24);
	t->ntried = 0;
	t->probe_w = pw, t->probe_h = ph;
	for (unsigned i = 0; src && dst && fin && fout && i < BLUR_PLANS; i++) {
		const struct blur_plan *plan = &blur_plans[i];
		struct blur probe = *bl;
		double ms = -1;

		if ((!class && !plan->chunk && plan->reflect) || !blur_plan_fits(bl, plan, pw, ph, k))
			continue;
		int built = !blur_make(nn, &probe, pw, ph, g, k, plan, "reflection", 1);

		for (int run = 0; built && run < 5; run++) {
			double r0 = blur_now_ms(), took;

			if (blur_run(&probe, src, dst, pw, ph, fin, fout)) {
				ms = -1;
				break;
			}
			took = blur_now_ms() - r0;
			if (run == 0 && took <= 100)
				continue;	/* the first run prepares the graph; a slow one ranks by it all the same */
			ms = ms < 0 || took < ms ? took : ms;
			if (run == 0)
				break;
		}
		if (built)
			blur_free(&probe);
		t->tried[t->ntried].plan = *plan;
		t->tried[t->ntried++].ms = ms;
		if (ms >= 0 && (best < 0 || ms < t->tried[best].ms))
			best = t->ntried - 1;
	}
	free(src), free(dst), free(fin), free(fout);
	t->plan[class] = best >= 0 ? t->tried[best].plan : blur_plans[BLUR_PLANS - 1];
	t->have[class] = 1;
	t->ms = blur_now_ms() - t0;
}

// The bands a blur of this picture and kernel is built in when none are asked for: as many as were found fastest
// for such a kernel on this picture so far, or fewer where it reaches too far for those; one before any were tried.
static int blur_bands_for(const struct blur_tuning *t, int w, int h, int k)
{
	int bands = t && t->bands_w == w && t->bands_h == h && t->bands[k > BLUR_CHUNK] ? t->bands[k > BLUR_CHUNK] : 1;

	while (!blur_bands_fit(h, k, bands))
		bands--;
	return bands;
}

// Is the search for the bands of such kernels on this picture over (blur_bands_step())?
static int blur_bands_settled(const struct blur_tuning *t, int w, int h, int k)
{
	return t->bands_w == w && t->bands_h == h && t->bands_next[k > BLUR_CHUNK] >= (int)BLUR_BAND_COUNTS;
}

/*
 * The blur for a @w x @h picture and the kernel g[0..k): the way @forced
 * names, or the fastest (tuned here once, remembered in @t), and where
 * that one cannot be built for this picture the next that can; last the
 * plain way with whatever padding the context has. In @bands bands; 0: as
 * many as were found fastest for such a picture and kernel so far (@t,
 * blur_bands_step()), one without. 0, or -1 with a line on stderr.
 */
static int blur_graph(kwnn *nn, struct blur *bl, int w, int h, const float *g, int k, struct blur_tuning *t, const struct blur_plan *forced, int bands)
{
	static const char *const modes[] = { "reflection", "edge", "constant", "zeros" };
	int class = k > BLUR_CHUNK, built = 0;
	char why[512] = "";

	if (t && t->caps) {
		*bl = *t->caps;
	} else {
		blur_caps(nn, bl);
		if (t && (t->caps = malloc(sizeof(*bl))))
			*t->caps = *bl;
	}
	bl->bands = 0;
	bl->padding = "reflection";
	if (!forced && t && !t->have[class])
		blur_tune(nn, bl, t, w, h, g, k);
	if (!bands)
		bands = blur_bands_for(t, w, h, k);
	while (!blur_bands_fit(h, k, bands))
		bands--;
	const struct blur_plan *first = forced ? forced : t ? &t->plan[class] : &blur_plans[0];
	// The chosen way; where this picture cannot have it, the others that mirror by slices, in their order.
	for (int i = -1; first->reflect && i < (int)BLUR_PLANS - 1 && !built; i++) {
		const struct blur_plan *plan = i < 0 ? first : &blur_plans[i];

		if (!plan->reflect || !blur_plan_fits(bl, plan, w, h, k))
			continue;
		built = !blur_make(nn, bl, w, h, g, k, plan, NULL, bands);
		if (!built && !*why)
			snprintf(why, sizeof(why), "%s", kwnn_error(nn));
	}
	// Reflection keeps the borders from darkening; a context without it pads with the edge, or zeros; one
	// without pad lets the convolutions pad, which is zeros too.
	for (unsigned m = 0; m < 4 && !built; m++) {
		built = !blur_make(nn, bl, w, h, g, k, &blur_plans[BLUR_PLANS - 1], modes[m], bands);
		bl->padding = modes[m];
		if (!built && !*why)
			snprintf(why, sizeof(why), "%s", kwnn_error(nn));
	}
	if (!built)
		fprintf(stderr, "kwnn: the blur cannot be built here: %s\n", why);
	return built ? 0 : -1;
}

/*
 * A blur's job: each band's graph with its rows of @src (and those above
 * and below that it takes) and its rows of @dst, or of @fin and @fout
 * where the context has no tensors of bytes. Returns the runs' count.
 */
static unsigned blur_runs(const struct blur *bl, const uint8_t *src, uint8_t *dst, int w, int h, float *fin, float *fout,
			  struct kwnn_run runs[BLUR_BANDS], struct kwnn_io ios[2 * BLUR_BANDS])
{
	size_t row = (size_t)w * 4;

	for (int i = 0; i < bl->bands; i++) {
		int y0 = bl->cut[i], y1 = bl->cut[i + 1], above = y0 < bl->reach ? y0 : bl->reach, below = h - y1 < bl->reach ? h - y1 : bl->reach;
		size_t from = (size_t)(y0 - above) * row, nin = (size_t)(y1 - y0 + above + below) * row, to = (size_t)y0 * row, nout = (size_t)(y1 - y0) * row;
		struct kwnn_io *in = &ios[2 * i], *out = in + 1;

		in->name = "image", out->name = "blurred";
		if (bl->bytes_in)
			in->data = (void *)(src + from), in->size = nin;
		else
			in->data = fin + from, in->size = nin * sizeof(float);
		if (bl->bytes_out)
			out->data = dst + to, out->size = nout;
		else
			out->data = fout + to, out->size = nout * sizeof(float);
		runs[i] = (struct kwnn_run){ bl->graphs[i], in, 1, out, 1 };
	}
	return bl->bands;
}

// One blur of @src into @dst (RGBA bytes) on the graphs.
static int blur_run(struct blur *bl, const uint8_t *src, uint8_t *dst, int w, int h, float *fin, float *fout)
{
	size_t n = (size_t)w * h * 4;
	struct kwnn_run runs[BLUR_BANDS];
	struct kwnn_io ios[2 * BLUR_BANDS];

	if (!bl->bytes_in)
		for (size_t i = 0; i < n; i++)
			fin[i] = src[i];
	if (kwnn_compute_all(runs, blur_runs(bl, src, dst, w, h, fin, fout, runs, ios)))
		return -1;
	if (!bl->bytes_out)
		for (size_t i = 0; i < n; i++)
			dst[i] = (uint8_t)lrintf(fout[i] < 0 ? 0 : fout[i] > 255 ? 255 : fout[i]);
	return 0;
}

// What a blur on the graphs takes, the data in the device's memory @in and @out as they are: the least of three
// runs after a first one, which prepares the graphs; of one run where it takes 30 ms, and the first run itself
// where that takes a quarter of a second. < 0 where it fails.
static double blur_time(struct blur *bl, void *in, void *out, int w, int h)
{
	struct kwnn_run runs[BLUR_BANDS];
	struct kwnn_io ios[2 * BLUR_BANDS];
	unsigned n = blur_runs(bl, in, out, w, h, in, out, runs, ios);
	double ms = -1;

	for (int run = 0; run < 4; run++) {
		double t0 = blur_now_ms(), took;

		if (kwnn_compute_all(runs, n))
			return -1;
		took = blur_now_ms() - t0;
		if (run == 0 && took <= 250)
			continue;
		ms = ms < 0 || took < ms ? took : ms;
		if (took > 30)
			break;
	}
	return ms;
}

/*
 * One step of finding how many bands are fastest for this picture and
 * this class of kernel: @bl, the blur as it is built, is timed, and then
 * with each call the next count is built and timed, and takes @bl's place
 * where it is faster by a tenth (less is what two timings differ by
 * anyway); the first that is not ends the search.
 * The timed runs are on memory of the device that the guest never
 * touches (any data takes as long). Returns 1 while there is more to try.
 */
static int blur_bands_step(kwnn *nn, struct blur *bl, struct blur_tuning *t, int w, int h, const float *g, int k)
{
	int class = k > BLUR_CHUNK, at;
	size_t n = (size_t)w * h * 4 * (bl->bytes_in && bl->bytes_out ? 1 : sizeof(float));
	double t0 = blur_now_ms(), ms, built;
	struct blur next;

	if (t->bands_w != w || t->bands_h != h) {
		memset(t->bands, 0, sizeof(t->bands)), memset(t->bands_next, 0, sizeof(t->bands_next));
		memset(t->bands_took, 0, sizeof(t->bands_took)), memset(t->bands_built, 0, sizeof(t->bands_built));
		t->bands_w = w, t->bands_h = h;
	}
	at = t->bands_next[class];
	if (at >= (int)BLUR_BAND_COUNTS)
		return 0;
	if (t->room < n) {
		kwnn_free(nn, t->room_in), kwnn_free(nn, t->room_out);
		t->room_in = kwnn_alloc(nn, n), t->room_out = kwnn_alloc(nn, n);
		t->room = t->room_in && t->room_out ? n : 0;
	}
	if (!t->room)
		goto settled;
	if (!at) {
		// The blur as it is: the time to beat.
		for (at = 0; at < (int)BLUR_BAND_COUNTS && blur_band_counts[at] != bl->bands; at++)
			;
		if (at == (int)BLUR_BAND_COUNTS || (ms = blur_time(bl, t->room_in, t->room_out, w, h)) < 0)
			goto settled;
		for (int i = 0; i < (int)BLUR_BAND_COUNTS; i++)
			t->bands_ms[class][i] = -1;
		t->bands_ms[class][at] = ms;
		t->bands[class] = bl->bands;
		t->bands_next[class] = at + 1;
		if (at + 1 == (int)BLUR_BAND_COUNTS || !blur_bands_fit(h, k, blur_band_counts[at + 1]))
			goto settled;
		t->bands_took[class] += blur_now_ms() - t0;
		return 1;
	}
	next = *bl;
	if (!blur_bands_fit(h, k, blur_band_counts[at]) || blur_make(nn, &next, w, h, g, k, &bl->plan, bl->padding, blur_band_counts[at]))
		goto settled;
	built = blur_now_ms() - t0;
	ms = blur_time(&next, t->room_in, t->room_out, w, h);
	t->bands_ms[class][at] = ms;
	for (int i = 0; ms >= 0 && i < at; i++)
		if (t->bands_ms[class][i] >= 0 && ms > t->bands_ms[class][i] * 0.9)
			ms = -1;
	if (ms < 0) {
		blur_free(&next);
		goto settled;
	}
	blur_free(bl);
	*bl = next;
	t->bands[class] = bl->bands;
	t->bands_built[class] = built;
	t->bands_next[class] = at + 1;
	t->bands_took[class] += blur_now_ms() - t0;
	return at + 1 < (int)BLUR_BAND_COUNTS;
settled:
	t->bands[class] = t->bands[class] ? t->bands[class] : bl->bands;
	t->bands_next[class] = BLUR_BAND_COUNTS;
	t->bands_took[class] += blur_now_ms() - t0;
	return 0;
}

// A picture with edges, gradients and fine detail, so that a blur shows: a gradient, a chequerboard, rings
// 6 wide every 48 from the centre (a pixel at distance d is on one when fmod(d, 48) < 6) and dark diagonals.
// In integers, since the guest's floats are software: with X = 2x - w, Y = 2y - h and q = X*X + Y*Y the
// distance is sqrt(q) / 2, so the pixel is on a ring when q < (96 m + 12)^2 for m = floor(sqrt(q) / 96).
static uint8_t *test_picture(int w, int h)
{
	uint8_t *p = malloc((size_t)w * h * 4);

	for (int y = 0; p && y < h; y++) {
		int64_t s = 0;	/* floor(sqrt(q)) of the pixel before: the next one's is near */

		for (int x = 0; x < w; x++) {
			uint8_t *px = p + ((size_t)y * w + x) * 4;
			int check = ((x / 32) ^ (y / 32)) & 1, ring;
			int64_t X = 2 * x - w, Y = 2 * y - h, q = X * X + Y * Y, edge;

			while (s * s > q)
				s--;
			while ((s + 1) * (s + 1) <= q)
				s++;
			edge = 96 * (s / 96) + 12;
			ring = q < edge * edge;
			px[0] = ring ? 255 : (uint8_t)(x * 255 / (w > 1 ? w - 1 : 1));
			px[1] = ring ? 255 : check ? 220 : 40;
			px[2] = ring ? 255 : (uint8_t)(y * 255 / (h > 1 ? h - 1 : 1));
			px[3] = 255;
			if (((x + y) & 15) == 0)
				px[0] = px[1] = px[2] = 0;
		}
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

#endif /* KWNN_TOOL_H */
