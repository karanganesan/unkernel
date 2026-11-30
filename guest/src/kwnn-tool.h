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

/* A test's result: 1 passed, 0 failed, -1 skipped (kwnn.c). */
typedef void kwnn_test_hook(void *arg, int result, const char *name, const char *detail);
/* Run the tool's tests on @nn, each result to @hook; returns how many failed. */
int kwnn_run_tests(kwnn *nn, kwnn_test_hook *hook, void *arg);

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

#endif /* KWNN_TOOL_H */
