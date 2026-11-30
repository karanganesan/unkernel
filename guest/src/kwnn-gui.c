// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
/*
 * kwnn gui: a window on the guest's neural network accelerator (kwnn, the
 * host's WebNN; .agents/nn.md), `kwbox nn gui`. It draws on the display
 * (/dev/fb0, kwfb) and reads the evdev keyboard and pointer (kwinput), as
 * glimmer does, so it runs in every image and in the base shell; it needs
 * a display (the page, or the CLI's --display).
 *
 *   kwnn gui [--log] [--size WxH] [--device KIND] [PICTURE.ppm]
 *
 * Three pages (1, 2, 3 or Tab, or a click on their names):
 *
 *   Blur   a picture and its Gaussian blur, computed by the accelerator as
 *          a WebNN graph (kwnn-tool.h: bytes in, two convolutions, bytes
 *          out, built the way and in as many bands of the picture, a
 *          graph each, as measure fastest on this device).
 *          Left and Right, or the slider, change sigma (the graphs of
 *          twelve kernels are kept, and those of the sigmas next to the
 *          current one are built while the window has nothing to do, so
 *          that a step waits for its blur alone, and sends no picture:
 *          the graphs hold it); Space lets the picture
 *          drift, blurred again for every frame, and counts the frames; C
 *          computes the same blur in C on the guest's CPU, a few rows at
 *          a time, and compares time and result. Every blur is a job not
 *          waited for: the window stays live and takes the job's event
 *          from the device's file with poll(). While the picture drifts
 *          two are in flight, so that the accelerator never waits for the
 *          window. Only what changed is drawn, and the pictures are kept
 *          as the display's pixels: a blur goes from the device's memory
 *          to the display by rows.
 *   Test   the tool's tests (kwnn.c: operations by name, constants,
 *          tensors, events, what the browser refuses), one line each;
 *          R runs them again.
 *   Info   the device, what the host says it is, the data types with
 *          their sizes, and every operation the browser has.
 *
 * D asks the browser for the next kind of device (default, cpu, gpu, npu:
 * kwnn-tool.h; --device, or the tool's -d, starts with one): a new context,
 * whose graphs say where they ran. Esc or Q quits. Without an accelerator
 * (a browser without WebNN) it says so, with the reason kwnn_open() gave,
 * and the blur runs in C alone.
 *
 * The picture is the tool's generated one unless a PPM is given; it is
 * blurred at --size (default: what the blur page has room for, at most
 * 640x400) and shown at a whole multiple of its size, or shrunk to fit.
 * --log prints what happens, a line each starting "kwnn gui: " (ready, the
 * slider's box, each blur's time and, after a change of sigma, the time
 * from that input to the blur on the display, the graphs built ahead, the
 * C blur's time, the tests' counts), for the tests
 * (test/nn/gui-check.mjs, test/nn/check.mjs --gui).
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <linux/fb.h>
#include <linux/input.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "kwnn-tool.h"

#define BITS(n) (((n) + 8 * sizeof(long) - 1) / (8 * sizeof(long)))
#define TEST(bit, arr) (((arr)[(bit) / (8 * sizeof(long))] >> ((bit) % (8 * sizeof(long)))) & 1)

enum { BG = 0x0f1318, PANEL = 0x181e26, EDGE = 0x2b3441, TEXT = 0xdbe2ea, DIM = 0x8693a6, ACCENT = 0x4cc2ff, GOOD = 0x5fd38d, BAD = 0xff6b6b, WARN = 0xf2c94c };

/* 5x7 glyphs, ASCII 32..126; bit 4 is the leftmost column. */
static const uint8_t font[95][7] = {
	['!' - 32] = { 4, 4, 4, 4, 4, 0, 4 }, ['"' - 32] = { 10, 10, 10, 0, 0, 0, 0 }, ['#' - 32] = { 10, 10, 31, 10, 31, 10, 10 },
	['$' - 32] = { 4, 15, 20, 14, 5, 30, 4 }, ['%' - 32] = { 24, 25, 2, 4, 8, 19, 3 }, ['&' - 32] = { 12, 18, 20, 8, 21, 18, 13 },
	['\'' - 32] = { 4, 4, 8, 0, 0, 0, 0 }, ['(' - 32] = { 2, 4, 8, 8, 8, 4, 2 }, [')' - 32] = { 8, 4, 2, 2, 2, 4, 8 },
	['*' - 32] = { 0, 4, 21, 14, 21, 4, 0 }, ['+' - 32] = { 0, 4, 4, 31, 4, 4, 0 }, [',' - 32] = { 0, 0, 0, 0, 12, 4, 8 },
	['-' - 32] = { 0, 0, 0, 31, 0, 0, 0 }, ['.' - 32] = { 0, 0, 0, 0, 0, 12, 12 }, ['/' - 32] = { 0, 1, 2, 4, 8, 16, 0 },
	['0' - 32] = { 14, 17, 19, 21, 25, 17, 14 }, ['1' - 32] = { 4, 12, 4, 4, 4, 4, 14 }, ['2' - 32] = { 14, 17, 1, 2, 4, 8, 31 },
	['3' - 32] = { 31, 2, 4, 2, 1, 17, 14 }, ['4' - 32] = { 2, 6, 10, 18, 31, 2, 2 }, ['5' - 32] = { 31, 16, 30, 1, 1, 17, 14 },
	['6' - 32] = { 6, 8, 16, 30, 17, 17, 14 }, ['7' - 32] = { 31, 1, 2, 4, 8, 8, 8 }, ['8' - 32] = { 14, 17, 17, 14, 17, 17, 14 },
	['9' - 32] = { 14, 17, 17, 15, 1, 2, 12 }, [':' - 32] = { 0, 12, 12, 0, 12, 12, 0 }, [';' - 32] = { 0, 12, 12, 0, 12, 4, 8 },
	['<' - 32] = { 2, 4, 8, 16, 8, 4, 2 }, ['=' - 32] = { 0, 0, 31, 0, 31, 0, 0 }, ['>' - 32] = { 8, 4, 2, 1, 2, 4, 8 },
	['?' - 32] = { 14, 17, 1, 2, 4, 0, 4 }, ['@' - 32] = { 14, 17, 1, 13, 21, 21, 14 },
	['A' - 32] = { 14, 17, 17, 31, 17, 17, 17 }, ['B' - 32] = { 30, 17, 17, 30, 17, 17, 30 }, ['C' - 32] = { 14, 17, 16, 16, 16, 17, 14 },
	['D' - 32] = { 28, 18, 17, 17, 17, 18, 28 }, ['E' - 32] = { 31, 16, 16, 30, 16, 16, 31 }, ['F' - 32] = { 31, 16, 16, 30, 16, 16, 16 },
	['G' - 32] = { 14, 17, 16, 23, 17, 17, 15 }, ['H' - 32] = { 17, 17, 17, 31, 17, 17, 17 }, ['I' - 32] = { 14, 4, 4, 4, 4, 4, 14 },
	['J' - 32] = { 7, 2, 2, 2, 2, 18, 12 }, ['K' - 32] = { 17, 18, 20, 24, 20, 18, 17 }, ['L' - 32] = { 16, 16, 16, 16, 16, 16, 31 },
	['M' - 32] = { 17, 27, 21, 21, 17, 17, 17 }, ['N' - 32] = { 17, 17, 25, 21, 19, 17, 17 }, ['O' - 32] = { 14, 17, 17, 17, 17, 17, 14 },
	['P' - 32] = { 30, 17, 17, 30, 16, 16, 16 }, ['Q' - 32] = { 14, 17, 17, 17, 21, 18, 13 }, ['R' - 32] = { 30, 17, 17, 30, 20, 18, 17 },
	['S' - 32] = { 15, 16, 16, 14, 1, 1, 30 }, ['T' - 32] = { 31, 4, 4, 4, 4, 4, 4 }, ['U' - 32] = { 17, 17, 17, 17, 17, 17, 14 },
	['V' - 32] = { 17, 17, 17, 17, 17, 10, 4 }, ['W' - 32] = { 17, 17, 17, 21, 21, 21, 10 }, ['X' - 32] = { 17, 17, 10, 4, 10, 17, 17 },
	['Y' - 32] = { 17, 17, 17, 10, 4, 4, 4 }, ['Z' - 32] = { 31, 1, 2, 4, 8, 16, 31 },
	['[' - 32] = { 14, 8, 8, 8, 8, 8, 14 }, ['\\' - 32] = { 0, 16, 8, 4, 2, 1, 0 }, [']' - 32] = { 14, 2, 2, 2, 2, 2, 14 },
	['^' - 32] = { 4, 10, 17, 0, 0, 0, 0 }, ['_' - 32] = { 0, 0, 0, 0, 0, 0, 31 }, ['`' - 32] = { 8, 4, 2, 0, 0, 0, 0 },
	['a' - 32] = { 0, 0, 14, 1, 15, 17, 15 }, ['b' - 32] = { 16, 16, 22, 25, 17, 17, 30 }, ['c' - 32] = { 0, 0, 14, 16, 16, 17, 14 },
	['d' - 32] = { 1, 1, 13, 19, 17, 17, 15 }, ['e' - 32] = { 0, 0, 14, 17, 31, 16, 14 }, ['f' - 32] = { 6, 9, 8, 28, 8, 8, 8 },
	['g' - 32] = { 0, 0, 15, 17, 15, 1, 14 }, ['h' - 32] = { 16, 16, 22, 25, 17, 17, 17 }, ['i' - 32] = { 4, 0, 12, 4, 4, 4, 14 },
	['j' - 32] = { 2, 0, 6, 2, 2, 18, 12 }, ['k' - 32] = { 16, 16, 18, 20, 24, 20, 18 }, ['l' - 32] = { 12, 4, 4, 4, 4, 4, 14 },
	['m' - 32] = { 0, 0, 26, 21, 21, 17, 17 }, ['n' - 32] = { 0, 0, 22, 25, 17, 17, 17 }, ['o' - 32] = { 0, 0, 14, 17, 17, 17, 14 },
	['p' - 32] = { 0, 0, 30, 17, 17, 30, 16 }, ['q' - 32] = { 0, 0, 15, 17, 17, 15, 1 }, ['r' - 32] = { 0, 0, 22, 25, 16, 16, 16 },
	['s' - 32] = { 0, 0, 14, 16, 14, 1, 30 }, ['t' - 32] = { 8, 8, 28, 8, 8, 9, 6 }, ['u' - 32] = { 0, 0, 17, 17, 17, 19, 13 },
	['v' - 32] = { 0, 0, 17, 17, 17, 10, 4 }, ['w' - 32] = { 0, 0, 17, 17, 21, 21, 10 }, ['x' - 32] = { 0, 0, 17, 10, 4, 10, 17 },
	['y' - 32] = { 0, 0, 17, 17, 15, 1, 14 }, ['z' - 32] = { 0, 0, 31, 2, 4, 8, 31 },
	['{' - 32] = { 2, 4, 4, 8, 4, 4, 2 }, ['|' - 32] = { 4, 4, 4, 4, 4, 4, 4 }, ['}' - 32] = { 8, 4, 4, 2, 4, 4, 8 },
	['~' - 32] = { 0, 0, 8, 21, 2, 0, 0 },
};

/* The display, and the picture of the window that is drawn into before it is shown. */
static uint32_t *fb, *back;
static void *map;
static size_t map_len;
static int W, H, stride, S = 1;
#define CW (6 * S)	/* a character's width */
#define LH (10 * S)	/* a line's height */

static int kfd = -1, mfd = -1, mabs, tty_raw, logging;
static struct input_absinfo abs_x, abs_y;
static struct termios tty_saved;
static volatile sig_atomic_t quit;
static int px, py, pdown, pclick;	/* the pointer, its button, a press since the last look */
/*
 * What of the window is stale: all of it, or on the blur page its two
 * pictures, the blur alone, the slider, what it says under the slider; and
 * the pointer's place.
 */
enum { D_ALL = 1, D_PICTURES = 2, D_STATUS = 4, D_POINTER = 8, D_RESULT = 16, D_SLIDER = 32 };
static int dirty = D_ALL;

static double now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

__attribute__((format(printf, 1, 2)))
static void say(const char *fmt, ...)
{
	va_list ap;

	if (!logging)
		return;
	printf("kwnn gui: ");
	va_start(ap, fmt);
	vprintf(fmt, ap);
	va_end(ap);
	printf("\n");
	fflush(stdout);
}

static void rect(int x, int y, int w, int h, uint32_t c)
{
	int x1 = x + w > W ? W : x + w, y1 = y + h > H ? H : y + h;
	uint32_t *first;

	x = x < 0 ? 0 : x, y = y < 0 ? 0 : y;
	if (x >= x1 || y >= y1)
		return;
	first = back + (size_t)y * W + x;
	for (int i = 0; i < x1 - x; i++)
		first[i] = c;
	/* The rows below are the first one: a copy each, which the guest's CPU does in larger steps than a loop here. */
	for (int j = y + 1; j < y1; j++) {
		uint32_t *row = back + (size_t)j * W + x;

		if (x1 - x >= 16)
			memcpy(row, first, (size_t)(x1 - x) * 4);
		else
			for (int i = 0; i < x1 - x; i++)
				row[i] = c;
	}
}

static void box(int x, int y, int w, int h, uint32_t c)
{
	rect(x, y, w, S, c), rect(x, y + h - S, w, S, c), rect(x, y, S, h, c), rect(x + w - S, y, S, h, c);
}

/* Text at the window's scale, cut off at @max characters; returns the x after it. \177 is a space that flow() does not break at. */
static int text_n(int x, int y, const char *s, uint32_t c, int max)
{
	/* Rows inside the window: a character that is inside too is drawn without asking for each dot. */
	int inside = y >= 0 && y + 7 * S <= H;

	for (; *s && max-- > 0; s++, x += CW) {
		const uint8_t *g = font[*s >= 32 && *s < 127 ? *s - 32 : *s == 127 ? 0 : '?' - 32];

		if (inside && x >= 0 && x + 5 * S <= W) {
			for (int row = 0; row < 7; row++) {
				uint32_t *line = back + (size_t)(y + row * S) * W + x;

				for (int col = 0, bits = g[row]; bits; col++, bits = (bits << 1) & 31)
					if (bits & 16)
						for (int dy = 0; dy < S; dy++)
							for (int dx = 0; dx < S; dx++)
								line[(size_t)dy * W + col * S + dx] = c;
			}
			continue;
		}
		for (int row = 0; row < 7; row++)
			for (int col = 0; col < 5; col++)
				if (g[row] & (16 >> col))
					rect(x + col * S, y + row * S, S, S, c);
	}
	return x;
}

static int text(int x, int y, const char *s, uint32_t c)
{
	return text_n(x, y, s, c, 1 << 20);
}

__attribute__((format(printf, 4, 5)))
static int textf(int x, int y, uint32_t c, const char *fmt, ...)
{
	char buf[256];
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	return text(x, y, buf, c);
}

/*
 * A piece of what a page says: text in one colour; @brk starts a line (2: a
 * line of its own, cut at the window's edge); @bar puts a bar filled to
 * that many percent after it (-1: none).
 */
struct piece {
	uint32_t c;
	int brk, bar;
	char s[120];
};

__attribute__((format(printf, 5, 6)))
static struct piece *piece(struct piece *p, uint32_t c, int brk, int bar, const char *fmt, ...)
{
	va_list ap;

	p->c = c, p->brk = brk, p->bar = bar;
	va_start(ap, fmt);
	vsnprintf(p->s, sizeof(p->s), fmt, ap);
	va_end(ap);
	return p + 1;
}

/*
 * Flow @n pieces between the window's margins from line @y on, a word that
 * would pass the right margin going on at the left of the next line;
 * @paint 0 only counts. Returns the lines they take.
 */
static int flow(const struct piece *p, int n, int y, int paint)
{
	int left = 12 * S, right = W - 12 * S, x = left, lines = 0;

	for (int i = 0; i < n; i++, p++) {
		const char *t = p->s;

		if (p->brk) {
			if (lines)
				y += LH;
			x = left, lines++;
		}
		if (p->brk == 2) {
			if (paint)
				text_n(x, y, t, p->c, (right - left) / CW);
			continue;
		}
		while (*t) {
			int gap = (int)strspn(t, " "), len = (int)strcspn(t + gap, " ");

			if (x > left && x + (gap + len) * CW > right)
				x = left, y += LH, lines++;
			else
				x += gap * CW;
			if (paint)
				text_n(x, y, t + gap, p->c, len);
			x += len * CW, t += gap + len;
		}
		if (p->bar >= 0) {
			if (x > left && x + 20 * CW > right)
				x = left, y += LH, lines++;
			if (paint)
				rect(x, y, 20 * CW, 7 * S, EDGE), rect(x, y, 20 * CW * p->bar / 100, 7 * S, WARN);
			x += 20 * CW;
		}
	}
	return lines;
}

/*
 * A picture on the page. Its pixels are the display's (blue, green, red
 * and a byte the display ignores) and are not drawn into the window's
 * picture: put() copies them to the display from where they are, a row at
 * a time where the picture is shown at its size. So a blur goes from the
 * device's memory to the display in one copy.
 */
static struct shown {
	int x, y, w, h;		/* its place in the window */
	const uint8_t *px;	/* @pw by @ph pixels */
	int pw, ph, zoom;	/* a pixel is @zoom by @zoom; 0: the picture is shrunk to fit */
	int *col;		/* shrunk: the pixel of each column shown */
} shown[2];
static int nshown;

/*
 * A picture in a box of the page: at the largest whole multiple of its
 * size that fits, or shrunk to fit (nearest pixels). The page's pictures
 * are given from left to right.
 */
static void picture(int x, int y, int w, int h, const uint8_t *px, int pw, int ph)
{
	struct shown *p = &shown[nshown];
	int zoom = w / pw < h / ph ? w / pw : h / ph, dw = pw * zoom, dh = ph * zoom;

	if (nshown == sizeof(shown) / sizeof(shown[0]))
		return;
	if (!zoom) {
		int *col;

		dw = w, dh = (int)((int64_t)w * ph / pw);
		if (dh > h)
			dh = h, dw = (int)((int64_t)h * pw / ph);
		if (dw < 1 || dh < 1 || !(col = realloc(p->col, dw * sizeof(*col))))
			return;
		p->col = col;
		for (int i = 0; i < dw; i++)
			col[i] = (int)((int64_t)i * pw / dw) * 4;
	}
	p->x = x + (w - dw) / 2, p->y = y + (h - dh) / 2, p->w = dw, p->h = dh;
	p->px = px, p->pw = pw, p->ph = ph, p->zoom = zoom;
	nshown++;
	box(p->x - S, p->y - S, dw + 2 * S, dh + 2 * S, EDGE);
}

/* Columns [a, b) of the display's row @y, which are the picture's. */
static void picture_row(const struct shown *p, int y, int a, int b)
{
	uint32_t *out = fb + (size_t)y * stride;
	int j = y - p->y;

	if (p->zoom == 1) {
		memcpy(out + a, p->px + ((size_t)j * p->pw + (a - p->x)) * 4, (size_t)(b - a) * 4);
	} else if (p->zoom) {
		const uint8_t *row = p->px + (size_t)(j / p->zoom) * p->pw * 4;

		for (int i = a; i < b; i++)
			memcpy(out + i, row + (size_t)((i - p->x) / p->zoom) * 4, 4);
	} else {
		const uint8_t *row = p->px + (size_t)((int64_t)j * p->ph / p->h) * p->pw * 4;

		for (int i = a; i < b; i++)
			memcpy(out + i, row + p->col[i - p->x], 4);
	}
}

/* Columns [x0, x1) of rows [y0, y1) to the display: the window's picture, and the page's pictures from where they are. */
static void put(int x0, int y0, int x1, int y1)
{
	x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0, x1 = x1 > W ? W : x1, y1 = y1 > H ? H : y1;
	for (int y = y0; y < y1; y++) {
		uint32_t *out = fb + (size_t)y * stride;
		const uint32_t *from = back + (size_t)y * W;
		int x = x0;

		for (int i = 0; i < nshown; i++) {
			const struct shown *p = &shown[i];
			int a = p->x > x ? p->x : x, b = p->x + p->w < x1 ? p->x + p->w : x1;

			if (y < p->y || y >= p->y + p->h || a >= b)
				continue;
			if (a > x)
				memcpy(out + x, from + x, (size_t)(a - x) * 4);
			if (p->zoom > 1 && y > y0 && (y - p->y) % p->zoom)
				memcpy(out + a, out - stride + a, (size_t)(b - a) * 4);	/* the row above is the same */
			else
				picture_row(p, y, a, b);
			x = b;
		}
		if (x < x1)
			memcpy(out + x, from + x, (size_t)(x1 - x) * 4);
	}
}

static int ptr_x = -1, ptr_y;	/* where the pointer is on the display (-1: nowhere) */

static void pointer(void)
{
	static const char *const arrow[] = { "#.......", "##......", "#o#.....", "#oo#....", "#ooo#...", "#oooo#..", "#ooooo#.", "#oooooo#", "#ooo####", "#o#o#...", "##.#o#..", "...#o#..", "....#..." };

	for (int j = 0; j < 13 * S; j++)
		for (int i = 0; i < 8 * S; i++) {
			char c = arrow[j / S][i / S];
			if (c != '.' && ptr_x + i < W && ptr_y + j < H)
				fb[(size_t)(ptr_y + j) * stride + ptr_x + i] = c == '#' ? 0x000000 : 0xffffff;
		}
}

/* Show a part of the window, with the pointer on top where it is in that part. */
static void show(int x0, int y0, int x1, int y1)
{
	put(x0, y0, x1, y1);
	if (ptr_x >= 0 && x0 < ptr_x + 8 * S && x1 > ptr_x && y0 < ptr_y + 13 * S && y1 > ptr_y)
		pointer();
}

/* The pointer where it is now; where it was, what was under it. */
static void show_pointer(void)
{
	int x = ptr_x, y = ptr_y;

	if (mfd < 0 || (x == px && y == py))
		return;
	ptr_x = -1;
	if (x >= 0)
		put(x, y, x + 8 * S, y + 13 * S);
	ptr_x = px, ptr_y = py;
	pointer();
}

/* ---- the display and the input devices, as glimmer has them ---- */

static int open_display(void)
{
	struct fb_var_screeninfo var;
	struct fb_fix_screeninfo fix;
	int fd = open("/dev/fb0", O_RDWR | O_CLOEXEC);

	if (fd < 0) {
		fprintf(stderr, errno == EBUSY ? "kwnn: /dev/fb0 is busy: another program has the display; quit it first\n"
			: "kwnn: cannot open /dev/fb0: %s (the window needs a display: the page, or the CLI's --display)\n", strerror(errno));
		return -1;
	}
	if (ioctl(fd, FBIOGET_VSCREENINFO, &var) || ioctl(fd, FBIOGET_FSCREENINFO, &fix) || var.bits_per_pixel != 32 ||
	    var.red.offset != 16 || var.xres < 320 || var.yres < 200) {
		fprintf(stderr, "kwnn: /dev/fb0 is not an XRGB8888 display of at least 320x200\n");
		close(fd);
		return -1;
	}
	map_len = fix.smem_len;
	map = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (map == MAP_FAILED) {
		fprintf(stderr, "kwnn: mmap /dev/fb0: %s\n", strerror(errno));
		return -1;
	}
	fb = map;
	W = var.xres, H = var.yres, stride = fix.line_length / 4;
	S = W >= 1600 && H >= 900 ? 3 : W >= 900 && H >= 540 ? 2 : 1;
	back = malloc((size_t)W * H * 4);
	return back ? 0 : -1;
}

static void open_input(void)
{
	int rfd = -1;

	for (int i = 0; i < 16; i++) {
		unsigned long ev[BITS(EV_MAX + 1)] = { 0 }, keys[BITS(KEY_MAX + 1)] = { 0 }, rel[BITS(REL_MAX + 1)] = { 0 }, ab[BITS(ABS_MAX + 1)] = { 0 };
		char path[32];

		snprintf(path, sizeof(path), "/dev/input/event%d", i);
		int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
		if (fd < 0)
			continue;
		ioctl(fd, EVIOCGBIT(0, sizeof(ev)), ev);
		ioctl(fd, EVIOCGBIT(EV_KEY, sizeof(keys)), keys);
		ioctl(fd, EVIOCGBIT(EV_REL, sizeof(rel)), rel);
		ioctl(fd, EVIOCGBIT(EV_ABS, sizeof(ab)), ab);
		/* The pointer is the absolute one if there is one (the page then takes no pointer lock). */
		if (kfd < 0 && TEST(EV_KEY, ev) && TEST(KEY_ESC, keys) && TEST(KEY_SPACE, keys))
			kfd = fd;
		else if (mfd < 0 && TEST(EV_ABS, ev) && TEST(ABS_X, ab) && TEST(ABS_Y, ab) && TEST(BTN_LEFT, keys) &&
			 !ioctl(fd, EVIOCGABS(ABS_X), &abs_x) && !ioctl(fd, EVIOCGABS(ABS_Y), &abs_y))
			mfd = fd, mabs = 1;
		else if (rfd < 0 && TEST(EV_REL, ev) && TEST(REL_X, rel))
			rfd = fd;
		else
			close(fd);
	}
	if (mfd < 0)
		mfd = rfd;
	else if (rfd >= 0)
		close(rfd);
	px = W / 2, py = H / 2;
	/* The keyboard is read as a device: what it types must not reach the shell behind. */
	struct termios t;
	if (kfd >= 0 && isatty(0) && !tcgetattr(0, &tty_saved)) {
		t = tty_saved;
		t.c_lflag &= ~(ICANON | ECHO);
		t.c_cc[VMIN] = 0, t.c_cc[VTIME] = 0;
		tty_raw = !tcsetattr(0, TCSANOW, &t);
	}
}

static void cleanup(void)
{
	if (map) {
		memset(map, 0, map_len);
		munmap(map, map_len);
		map = NULL;
	}
	if (tty_raw) {
		tcflush(0, TCIFLUSH);
		tcsetattr(0, TCSANOW, &tty_saved);
		tty_raw = 0;
	}
}

static void on_signal(int sig)
{
	quit = 1;
}

/* Keys pressed since the last call (their codes into @keys); the pointer is updated. */
static int read_input(unsigned short *keys, int max)
{
	struct input_event e[64];
	int n = 0, moved = 0;
	ssize_t got;

	while (kfd >= 0 && (got = read(kfd, e, sizeof(e))) > 0)
		for (size_t i = 0; i < (size_t)got / sizeof(e[0]); i++)
			if (e[i].type == EV_KEY && e[i].value == 1 && n < max)
				keys[n++] = e[i].code;
	while (mfd >= 0 && (got = read(mfd, e, sizeof(e))) > 0)
		for (size_t i = 0; i < (size_t)got / sizeof(e[0]); i++) {
			if (e[i].type == EV_ABS && e[i].code == ABS_X && abs_x.maximum > abs_x.minimum)
				px = (int)((int64_t)(e[i].value - abs_x.minimum) * W / (abs_x.maximum - abs_x.minimum + 1)), moved = 1;
			else if (e[i].type == EV_ABS && e[i].code == ABS_Y && abs_y.maximum > abs_y.minimum)
				py = (int)((int64_t)(e[i].value - abs_y.minimum) * H / (abs_y.maximum - abs_y.minimum + 1)), moved = 1;
			else if (e[i].type == EV_REL && e[i].code == REL_X)
				px += e[i].value, moved = 1;
			else if (e[i].type == EV_REL && e[i].code == REL_Y)
				py += e[i].value, moved = 1;
			else if (e[i].type == EV_KEY && e[i].code == BTN_LEFT) {
				pdown = e[i].value != 0;
				pclick |= e[i].value == 1;
			}
		}
	px = px < 0 ? 0 : px >= W ? W - 1 : px;
	py = py < 0 ? 0 : py >= H ? H - 1 : py;
	if (tty_raw) {
		char junk[64];
		while (read(0, junk, sizeof(junk)) > 0)
			;
	}
	return moved || pclick ? n | 0x10000 : n;
}

/* ---- the pages ---- */

enum { BLUR, TESTS, INFO, PAGES };
static const char *const page_name[PAGES] = { "1 Blur", "2 Test", "3 Info" };
static int page;

static kwnn *nn;
static char why[512];	/* why there is no accelerator */

#define GRAPHS 12
#define IDLE_MS 150	/* without input for so long, the window is taken to be left alone for a moment */

/* The kind of device the context is asked for: an index into kwnn_kinds (the tool's -d sets it, D steps it). */
int kwnn_gui_kind;
static int last_kind;	/* the kind D asked for last, given or not */

/* The blur page's state. */
static struct {
	int w, h, k;		/* the picture, and the kernel's taps of the graph that is built */
	double sigma;
	uint8_t *src, *dst, *ref;
	float *g, *fin, *fout, *tmp;
	struct blur bl;
	struct blur_tuning tuning;	/* the fastest way to build the graph here, found once (kwnn-tool.h) */
	/*
	 * The graphs built so far by their kernel's taps, the ones nearest the current kernel kept: a sigma
	 * seen before needs no build, and neither do its neighbours, which are built ahead (blur_ahead()).
	 */
	struct {
		int k;
		struct blur bl;
		double build_ms, best;
		unsigned holds;	/* the picture its graphs' inputs hold (B.pic when they were last given it; 0: none) */
	} graphs[GRAPHS];
	unsigned ngraphs;
	/*
	 * The picture's number: another whenever its pixels change. A graph
	 * keeps what its inputs were given, so a blur of the same picture on
	 * graphs that hold it sends no picture: a megabyte less to the
	 * browser for a step of the slider.
	 */
	unsigned pic;
	int ahead;		/* a job that runs a graph built ahead for the first time; its result is not shown */
	uint8_t *ahead_out;
	/* Blurs sent and not done, the oldest first: two while the picture drifts, so that the accelerator never waits for the window. */
	int jobs[2], njobs;
	double sent[2];
	int built, want, drift, frames;
	int devmem;	/* src and dst are the device's memory (kwnn_alloc()) */
	double ms, best, build_ms, fps, fps_t0;
	double asked;	/* when the current sigma was asked for, until its first blur is shown */
	int tell;	/* a blur alone is done: its line for the log, once it is shown */
	int fps_n;
	int cpu, cpu_row, worst;	/* the C blur: 0 not asked, 1 and 2 its passes, 3 done */
	double cpu_ms;
	char note[200];
} B;

static struct {
	char line[32][160];
	int result[32];
	int n, passed, failed, skipped, ran;
	double ms;
} T;

static void tests_hook(void *arg, int result, const char *name, const char *detail)
{
	if (T.n < 32) {
		snprintf(T.line[T.n], sizeof(T.line[0]), "%s%s%s", name, *detail ? ": " : "", detail);
		T.result[T.n++] = result;
	}
	if (result > 0)
		T.passed++;
	else if (!result)
		T.failed++;
	else
		T.skipped++;
}

static void run_tests(void)
{
	char err[256];
	/* On a context of their own: they make and break what they like. */
	kwnn *t = kwnn_open(kwnn_kinds[kwnn_gui_kind].options, err, sizeof(err));
	double t0 = now_ms();

	memset(&T, 0, sizeof(T));
	T.ran = 1;
	if (!t) {
		snprintf(T.line[T.n], sizeof(T.line[0]), "%s", err);
		T.result[T.n++] = 0;
		T.failed = 1;
	} else {
		kwnn_run_tests(t, tests_hook, NULL);
		kwnn_close(t);
	}
	T.ms = now_ms() - t0;
	say("tests passed=%d skipped=%d failed=%d", T.passed, T.skipped, T.failed);
	dirty = 1;
}

/* Wait for the blurs in flight and drop their results and events: what follows frees or replaces what they use. */
static void blur_flush(void)
{
	while (nn && B.njobs)
		kwnn_wait(nn, B.jobs[--B.njobs], -1);
	if (nn && B.ahead)
		kwnn_wait(nn, B.ahead, -1);
	B.ahead = 0;
	while (nn && kwnn_done(nn) > 0)
		;
}

/* Room for one more kept graph: the one whose kernel is farthest from the current one goes. */
static void blur_room(void)
{
	unsigned far = 0;

	if (B.ngraphs < GRAPHS)
		return;
	for (unsigned i = 1; i < B.ngraphs; i++)
		if (abs(B.graphs[i].k - B.k) > abs(B.graphs[far].k - B.k))
			far = i;
	blur_free(&B.graphs[far].bl);
	B.graphs[far] = B.graphs[--B.ngraphs];
}

/* Where the graphs of a kernel are kept, -1: nowhere. */
static int blur_find(int k)
{
	for (unsigned i = 0; i < B.ngraphs; i++)
		if (B.graphs[i].k == k)
			return (int)i;
	return -1;
}

/* The same for another kernel than the current one's; graphs in another count of bands than was found fastest since go. */
static int blur_kept(int k)
{
	int at = blur_find(k);

	if (at >= 0 && B.graphs[at].bl.bands != blur_bands_for(&B.tuning, B.w, B.h, k)) {
		blur_free(&B.graphs[at].bl);
		B.graphs[at] = B.graphs[--B.ngraphs];
		at = -1;
	}
	return at;
}

/*
 * A blur of the picture as a job not waited for, on the kept graphs at
 * @at, into @dst. The picture goes with it unless those graphs hold it.
 * The job, or what kwnn_compute_all_async() refused it with.
 */
static int blur_job(int at, uint8_t *dst)
{
	const struct blur *bl = &B.graphs[at].bl;
	struct kwnn_run runs[BLUR_BANDS];
	struct kwnn_io ios[2 * BLUR_BANDS];
	unsigned n = blur_runs(bl, B.src, dst, B.w, B.h, B.fin, B.fout, runs, ios);
	int job;

	if (B.graphs[at].holds == B.pic) {
		for (unsigned i = 0; i < n; i++)
			runs[i].nin = 0;
	} else if (!bl->bytes_in) {
		for (size_t i = 0; i < (size_t)B.w * B.h * 4; i++)
			B.fin[i] = B.src[i];
	}
	job = kwnn_compute_all_async(runs, n);
	B.graphs[at].holds = job > 0 ? B.pic : 0;
	return job;
}

/*
 * A step of the search for the bands that are fastest for a kind of kernel
 * on this picture (kwnn-tool.h, blur_bands_step()), on the kept graphs at
 * @at, whose kernel is @g: a faster count takes their place.
 */
static void bands_step(int at, const float *g)
{
	struct blur *bl = &B.graphs[at].bl;
	int k = B.graphs[at].k, was = bl->bands, more = blur_bands_step(nn, bl, &B.tuning, B.w, B.h, g, k);

	if (bl->bands != was)
		B.graphs[at].build_ms = B.tuning.bands_built[k > BLUR_CHUNK], B.graphs[at].best = 0;
	B.graphs[at].holds = 0;	/* (the timed runs gave the graphs other data) */
	if (!more)
		say("bands %d taps=%d ms=%.1f", bl->bands, k, B.tuning.bands_took[k > BLUR_CHUNK]);
	if (k != B.k)
		return;
	/* The current blur is these graphs. */
	if (bl->bands != was)
		B.build_ms = B.graphs[at].build_ms, B.best = 0;
	B.bl = *bl;
	/* Once more, for the time it takes now. */
	if (!more && bl->bands > 1)
		B.want = 1;
}

/*
 * What the window does while it has nothing else to do, a step a turn:
 *
 * - it finds how many bands are fastest for the current kind of kernel on
 *   this picture: the blur is built in one at first, so that the first
 *   picture is there soon, and each step tries the next count;
 * - then it builds ahead: the graphs of the sigmas next to the current
 *   one, and their first run, which is the slowest (into memory that is
 *   not shown), and the bands for their kind of kernel where that is
 *   another. A step of the slider then finds its graphs ready. Only where
 *   a blur is quick, so that building is what a step would wait for.
 *
 * Returns whether it did something (there may be more).
 */
static int blur_ahead(void)
{
	static const double steps[] = { 0.5, -0.5, 1, -1, 1.5, -1.5 };
	size_t n = (size_t)B.w * B.h * 4;
	int at;

	if (!nn || !B.built || B.njobs || B.ahead || B.want || B.drift || B.cpu == 1 || B.cpu == 2 || !(B.ms > 0))
		return 0;
	if (!blur_bands_settled(&B.tuning, B.w, B.h, B.k) && (at = blur_find(B.k)) >= 0) {
		bands_step(at, B.g);
		return 1;
	}
	if (!(B.ms < 50))
		return 0;
	for (unsigned i = 0; i < sizeof(steps) / sizeof(steps[0]); i++) {
		double sigma = B.sigma + steps[i], t0 = now_ms();
		struct blur bl;
		float *g;
		int k;

		if (sigma < 0.5 || sigma > 12)
			continue;
		g = gaussian(sigma, &k);
		if (k / 2 >= B.w - 1 || k / 2 >= B.h - 1 || ((at = blur_kept(k)) >= 0 && blur_bands_settled(&B.tuning, B.w, B.h, k))) {
			free(g);
			continue;
		}
		if (at >= 0) {
			bands_step(at, g);
			free(g);
			return 1;
		}
		blur_room();
		if (blur_graph(nn, &bl, B.w, B.h, g, k, &B.tuning, NULL, 0)) {
			free(g);
			return 0;
		}
		free(g);
		at = B.ngraphs++;
		B.graphs[at].k = k, B.graphs[at].bl = bl;
		B.graphs[at].build_ms = now_ms() - t0, B.graphs[at].best = 0, B.graphs[at].holds = 0;
		if (bl.bytes_out && (B.ahead_out || (B.ahead_out = kwnn_alloc(nn, n)))) {
			int job = blur_job(at, B.ahead_out);

			B.ahead = job > 0 ? job : 0;
		}
		say("ahead sigma=%.1f taps=%d bands=%d", sigma, k, bl.bands);
		return 1;
	}
	return 0;
}

/* The graph for the current sigma, if it is another kernel than the built one: one built before, or a new one. */
static void blur_build(void)
{
	int k, at;
	float *g = gaussian(B.sigma, &k);
	double t0 = now_ms();

	free(B.g);
	B.g = g;
	if (!nn || (B.built && k == B.k))
		return;
	blur_flush();
	for (unsigned i = 0; i < B.ngraphs; i++)
		if (B.built && B.graphs[i].k == B.k)
			B.graphs[i].best = B.best;
	B.built = 0;
	B.k = k;
	B.note[0] = 0;
	if ((at = blur_kept(k)) >= 0) {
		B.bl = B.graphs[at].bl, B.build_ms = B.graphs[at].build_ms, B.best = B.graphs[at].best;
		B.built = 1;
		return;
	}
	blur_room();
	if (blur_graph(nn, &B.bl, B.w, B.h, g, k, &B.tuning, NULL, 0)) {
		snprintf(B.note, sizeof(B.note), "%s", kwnn_error(nn));
		return;
	}
	B.built = 1;
	B.build_ms = now_ms() - t0;
	B.best = 0;
	B.graphs[B.ngraphs].k = k, B.graphs[B.ngraphs].bl = B.bl, B.graphs[B.ngraphs].holds = 0;
	B.graphs[B.ngraphs].build_ms = B.build_ms, B.graphs[B.ngraphs++].best = 0;
}

/* Send the blur as a job that is not waited for; its event ends it (blur_done()). */
static void blur_send(void)
{
	int at = blur_find(B.k), job;

	B.sent[B.njobs] = now_ms();
	job = at < 0 ? -ENOENT : blur_job(at, B.dst);
	if (job <= 0) {
		snprintf(B.note, sizeof(B.note), "%s", kwnn_error(nn));
		B.drift = B.want = 0;
		dirty = D_ALL;
		return;
	}
	B.jobs[B.njobs++] = job;
	B.want = 0;
}

/* The oldest blur in flight is done: its result is the picture on the right. */
static void blur_done(void)
{
	size_t n = (size_t)B.w * B.h * 4;
	double now = now_ms();

	if (kwnn_wait(nn, B.jobs[0], -1)) {
		snprintf(B.note, sizeof(B.note), "%s", kwnn_error(nn));
		B.drift = 0;
		dirty = D_ALL;
	} else {
		if (!B.bl.bytes_out)
			for (size_t i = 0; i < n; i++)
				B.dst[i] = (uint8_t)lrintf(B.fout[i] < 0 ? 0 : B.fout[i] > 255 ? 255 : B.fout[i]);
		B.frames++;
		if (!B.drift) {
			/* One blur, from the call to its event. */
			B.ms = now - B.sent[0];
			B.best = B.best && B.best < B.ms ? B.best : B.ms;
			B.tell = 1;
			dirty |= D_STATUS;
		} else if (++B.fps_n >= 20 || now - B.fps_t0 > 1000) {
			/* Blurs in a row, two in flight: what each took is the time between them. */
			B.ms = (now - B.fps_t0) / B.fps_n;
			B.fps = 1000 / B.ms;
			B.best = B.best && B.best < B.ms ? B.best : B.ms;
			B.fps_n = 0, B.fps_t0 = now;
			say("blur sigma=%.1f taps=%d ms=%.1f fps=%.1f", B.sigma, B.k, B.ms, B.fps);
			dirty |= D_STATUS;
		}
		dirty |= D_RESULT;
	}
	B.jobs[0] = B.jobs[1], B.sent[0] = B.sent[1];
	B.njobs--;
}

/* A step of the blur in C: a few rows, so that the window stays live. */
static void cpu_step(void)
{
	double t0 = now_ms();
	int rows = B.h / 24 + 1, y1 = B.cpu_row + rows > B.h ? B.h : B.cpu_row + rows;

	blur_cpu_rows(B.src, B.tmp, B.ref, B.w, B.h, B.g, 2 * (int)ceil(3 * B.sigma) + 1, B.cpu - 1, B.cpu_row, y1);
	B.cpu_ms += now_ms() - t0;
	B.cpu_row = y1;
	dirty |= D_STATUS;
	if (y1 < B.h)
		return;
	B.cpu_row = 0;
	if (++B.cpu == 3) {
		B.worst = -1;
		if (!nn || !B.built) {
			/* No accelerator: the C blur is the picture shown. */
			memcpy(B.dst, B.ref, (size_t)B.w * B.h * 4);
		} else {
			B.worst = 0;
			for (size_t i = 0; i < (size_t)B.w * B.h * 4; i++) {
				int d = abs(B.dst[i] - B.ref[i]);
				B.worst = d > B.worst ? d : B.worst;
			}
		}
		say("cpu ms=%.1f worst=%d", B.cpu_ms, B.worst);
		dirty |= D_RESULT;
	}
}

static void cpu_start(void)
{
	B.cpu = 1, B.cpu_row = 0, B.cpu_ms = 0;
	B.drift = 0;
	dirty = 1;
}

static void set_sigma(double s)
{
	int was = B.built;

	s = s < 0.5 ? 0.5 : s > 12 ? 12 : s;
	if (s == B.sigma)
		return;
	B.sigma = s;
	B.cpu = 0;
	B.asked = now_ms();
	blur_build();
	B.want = 1;
	/* The slider and the words; all of it where the blur changes hands (a graph the browser refused, or the first one). */
	dirty |= was == B.built ? D_SLIDER | D_STATUS : D_ALL;
	if (!nn || !B.built)
		cpu_start();
}

/*
 * What the blur page says under its slider: the blur's size and time, the
 * comparison with C, and the keys. @longest: about the most it says (the
 * numbers at their usual widest), which decides the room it gets
 * (blur_lines), so that nothing moves while the window is open.
 */
static int blur_says(struct piece *out, int longest)
{
	struct piece *p = out;
	int accel = longest || (nn && B.built), cpu = longest ? 3 : B.cpu;

	p = piece(p, DIM, 1, -1, "%dx%d, %d taps   ", B.w ? B.w : 640, B.h ? B.h : 400, 2 * (int)ceil(3 * (longest ? 12 : B.sigma)) + 1);
	if (accel) {
		const char *on = longest ? "cpu, gpu" : kwnn_graph_devices(B.bl.graphs[0]);
		char cut[24] = "";

		if (longest || B.bl.bands > 1)
			snprintf(cut, sizeof(cut), " in %d bands", longest ? BLUR_BANDS : B.bl.bands);
		p = piece(p, GOOD, 0, -1, "accelerator %.1f\177ms", longest ? 999.9 : B.ms);
		p = piece(p, DIM, 0, -1, " (best %.1f, %s graph%s built in %.0f ms, on %s)", longest ? 999.9 : B.best,
			  longest ? "folded+split" : blur_plan_name(&B.bl.plan), cut, longest ? 9999. : B.build_ms, *on ? on : "?");
		if (longest || B.drift)
			p = piece(p, ACCENT, 0, -1, "   %.1f\177fps", longest ? 999.9 : B.fps);
	} else {
		p = piece(p, WARN, 0, -1, "no accelerator: the blur runs in C");
	}
	if (cpu == 3) {
		p = piece(p, WARN, 1, -1, "guest CPU %.0f ms in C", longest ? 9999. : B.cpu_ms);
		if (longest || (B.worst >= 0 && B.best > 0))
			p = piece(p, TEXT, 0, -1, ": the accelerator is %.0f times as fast; the pictures differ by at most %d of 255", longest ? 999. : B.cpu_ms / B.best, longest ? 1 : B.worst);
	} else if (cpu) {
		int done = ((B.cpu - 1) * B.h + B.cpu_row) * 100 / (2 * B.h);

		p = piece(p, WARN, 1, done, "guest CPU: the same blur in C, %d%% ", done);
	} else {
		p = piece(p, DIM, 1, -1, "C: the same blur in C on the guest's CPU, to compare");
	}
	if (!longest && *B.note)
		p = piece(p, BAD, 2, -1, "%s", B.note);
	else
		p = piece(p, DIM, 1, -1, "Left/Right: sigma   Space: drift   C: compare   D: device   1 2 3: pages   Esc: quit");
	return (int)(p - out);
}

/* The lines kept under the slider for what the blur page says: three on a wide display, more where its lines wrap. */
static int blur_lines;

/* The slider's box on the blur page (where a press sets sigma). */
static void slider_box(int *x, int *y, int *w, int *h)
{
	*x = 12 * S + 9 * CW, *y = H - (blur_lines + 2) * LH - 2 * S, *w = W - 24 * S - 16 * CW, *h = LH;
}

/* The box each of the blur page's two pictures has. */
static void picture_box(int *w, int *h)
{
	*w = (W - 36 * S) / 2, *h = H - (blur_lines + 8) * LH - 20 * S;
}

/* The slider and sigma's number after it, on a cleared ground. */
static void blur_slider(int now)
{
	int sx, sy, sw, sh, x;

	slider_box(&sx, &sy, &sw, &sh);
	rect(sx - 3 * S, sy, sw + 3 * S + 5 * CW, sh, BG);
	rect(sx, sy + sh / 2 - S, sw, 2 * S, EDGE);
	x = sx + (int)((B.sigma - 0.5) / 11.5 * sw);
	rect(sx, sy + sh / 2 - S, x - sx, 2 * S, ACCENT);
	rect(x - 3 * S, sy, 6 * S, sh, ACCENT);
	textf(sx + sw + CW, sy + S, TEXT, "%4.1f", B.sigma);
	if (now)
		show(sx - 3 * S, sy, sx + sw + 5 * CW, sy + sh);
}

/* What the blur page says under its slider, on a cleared ground. */
static void blur_status(int now)
{
	struct piece says[8];
	int y = H - (blur_lines + 1) * LH + 4 * S;

	rect(0, y - S, W, H - y + S, BG);
	flow(says, blur_says(says, 0), y, 1);
	if (now)
		show(0, y - S, W, H);
}

static void draw_blur(int top)
{
	int sx, sy, sw, sh, w, h;

	picture_box(&w, &h);
	text(12 * S, top, "the picture", DIM);
	text_n(24 * S + w, top, nn && B.built ? "its blur, by the accelerator" : "its blur, in C on the guest's CPU", DIM, w / CW);
	picture(12 * S, top + LH, w, h, B.src, B.w, B.h);
	picture(24 * S + w, top + LH, w, h, B.dst, B.w, B.h);
	slider_box(&sx, &sy, &sw, &sh);
	text(12 * S, sy + S, "sigma", TEXT);
	blur_slider(0);
	blur_status(0);
}

static void draw_tests(int top)
{
	int y = top, cols = (W - 24 * S) / CW;

	if (!T.ran) {
		text(12 * S, y, "R runs the tests", DIM);
		return;
	}
	for (int i = 0; i < T.n && y < H - 3 * LH; i++, y += LH) {
		int r = T.result[i];
		text(12 * S, y, r > 0 ? "ok" : r ? "skip" : "FAIL", r > 0 ? GOOD : r ? DIM : BAD);
		text_n(12 * S + 5 * CW, y, T.line[i], r ? TEXT : BAD, cols - 5);
	}
	textf(12 * S, H - 2 * LH, T.failed ? BAD : GOOD, "%d passed, %d skipped, %d failed in %.0f ms.   R: again", T.passed, T.skipped, T.failed, T.ms);
}

static void draw_info(int top)
{
	char buf[1024];
	const char *const *ops;
	struct piece says[1];
	unsigned n, rows, colw = 0;
	int y = top, x;

	if (!nn) {
		text(12 * S, y, "There is no accelerator in this guest:", WARN);
		text_n(12 * S, y + LH, why, TEXT, (W - 24 * S) / CW);
		piece(says, DIM, 1, -1, "The device (/dev/accel/accel0) is there only while the browser can make a WebNN context.");
		flow(says, 1, y + 3 * LH, 1);
		return;
	}
	n = kwnn_operations(nn, &ops);
	x = text(12 * S, y, "device      ", DIM), text(x, y, kwnn_path(nn), TEXT), y += LH;
	x = text(12 * S, y, "host        ", DIM), text_n(x, y, kwnn_description(nn), TEXT, (W - 24 * S) / CW - 12), y += LH;
	if (kwnn_limit(nn, "input.dataTypes", buf, sizeof(buf))) {
		x = text(12 * S, y, "data types  ", DIM);
		for (char *t = strtok(buf, "[]\",\n "); t; t = strtok(NULL, "[]\",\n "))
			x = textf(x, y, TEXT, "%s %u  ", t, kwnn_type_bits(nn, t));
		y += LH;
	}
	if (kwnn_limit(nn, "preferredInputLayout", buf, sizeof(buf)))
		x = text(12 * S, y, "layout      ", DIM), textf(x, y, TEXT, "%s preferred", buf), y += LH;
	textf(12 * S, y + LH / 2, DIM, "%u operations, each called by its name:", n);
	y += 2 * LH;
	for (unsigned i = 0; i < n; i++)
		colw = strlen(ops[i]) > colw ? strlen(ops[i]) : colw;
	rows = (H - y - LH) / LH;
	for (unsigned i = 0; i < n && rows; i++) {
		x = 12 * S + (int)(i / rows) * (int)(colw + 2) * CW;
		if (x + (int)colw * CW < W)
			text(x, y + (int)(i % rows) * LH, ops[i], TEXT);
	}
}

/* Draw what is stale and show it: the whole window, or while only blurs arrive the pictures and what is said of them. */
static void draw(void)
{
	int x = 12 * S, top = 3 * LH + 8 * S;

	if (!(dirty & D_ALL)) {
		if (page == BLUR) {
			/* The pictures first: they are what was waited for. */
			if (dirty & (D_PICTURES | D_RESULT))
				for (int i = dirty & D_PICTURES ? 0 : 1; i < nshown; i++)
					show(shown[i].x, shown[i].y, shown[i].x + shown[i].w, shown[i].y + shown[i].h);
			if (dirty & D_SLIDER)
				blur_slider(1);
			if (dirty & D_STATUS)
				blur_status(1);
		}
		show_pointer();
		dirty = 0;
		return;
	}
	nshown = 0;
	rect(0, 0, W, H, BG);
	rect(0, 0, W, LH + 8 * S, PANEL);
	x = text(x, 5 * S, "kwnn", ACCENT);
	if (nn && kwnn_gui_kind)
		x = textf(x + CW, 5 * S, WARN, "asked for %s:", kwnn_kinds[kwnn_gui_kind].name);
	if (nn)
		text_n(x + CW, 5 * S, kwnn_description(nn), TEXT, (W - x) / CW - 2);
	else
		text(x + CW, 5 * S, "no accelerator (the host has no WebNN, or it is off)", WARN);
	for (int i = 0, tx = 12 * S; i < PAGES; i++, tx += 9 * CW) {
		rect(tx - 4 * S, LH + 12 * S, 8 * CW, LH + 4 * S, i == page ? EDGE : PANEL);
		text(tx, LH + 15 * S, page_name[i], i == page ? TEXT : DIM);
	}
	if (page == BLUR)
		draw_blur(top);
	else if (page == TESTS)
		draw_tests(top);
	else
		draw_info(top);
	show(0, 0, W, H);
	show_pointer();
	dirty = 0;
}

static void set_page(int p)
{
	if (p == page)
		return;
	page = p;
	B.drift = 0;
	say("page %s", page_name[p] + 2);
	if (p == TESTS && !T.ran && nn) {
		draw();
		run_tests();
	}
	dirty = 1;
}

static int device_named(const char *name)
{
	for (unsigned i = 0; i < KWNN_KINDS; i++)
		if (!strcmp(name, kwnn_kinds[i].name))
			return i;
	return -1;
}

/*
 * Ask the browser for another kind of device: a new context, with the
 * picture in its memory, and the fastest way to blur found anew, since it
 * is that device's. The old context goes with its graphs and its memory.
 * Where the browser makes none for the kind, the window stays as it is.
 */
static void set_device(int kind)
{
	size_t n = (size_t)B.w * B.h * 4;
	uint8_t *pic = malloc(n), *out = malloc(n), *src, *dst;
	char err[sizeof(why)];
	kwnn *next;

	if (!nn || !pic || !out) {
		free(pic), free(out);
		return;
	}
	blur_flush();
	next = kwnn_open(kwnn_kinds[kind].options, err, sizeof(err));
	if (!next) {
		snprintf(B.note, sizeof(B.note), "no context for %s: %s", kwnn_kinds[kind].name, err);
		say("device %s refused", kwnn_kinds[kind].name);
		free(pic), free(out);
		dirty = D_ALL;
		return;
	}
	memcpy(pic, B.src, n), memcpy(out, B.dst, n);
	if (B.devmem)
		kwnn_free(nn, B.src), kwnn_free(nn, B.dst);
	else
		free(B.src), free(B.dst);
	kwnn_free(nn, B.ahead_out);
	B.ahead_out = NULL;
	while (B.ngraphs)
		blur_free(&B.graphs[--B.ngraphs].bl);
	blur_tuning_reset(nn, &B.tuning);
	kwnn_close(nn);
	nn = next;
	kwnn_gui_kind = kind;
	src = kwnn_alloc(nn, n), dst = kwnn_alloc(nn, n);
	B.devmem = src && dst;
	if (!B.devmem) {
		kwnn_free(nn, src), kwnn_free(nn, dst);
		src = pic, dst = out;
	} else {
		memcpy(src, pic, n), memcpy(dst, out, n);
		free(pic), free(out);
	}
	B.src = src, B.dst = dst;
	B.built = 0, B.cpu = 0, B.drift = 0;
	B.note[0] = 0;
	blur_build();
	B.want = 1;
	T.ran = 0;
	say("device %s: %s", kwnn_kinds[kind].name, kwnn_description(nn));
	dirty = D_ALL;
}

/* Let the picture drift: its columns one step to the left, the first to the end. */
static void drift(void)
{
	int step = 4 * 4;

	B.pic++;
	for (int y = 0; y < B.h; y++) {
		uint8_t *row = B.src + (size_t)y * B.w * 4, keep[16];
		memcpy(keep, row, step);
		memmove(row, row + step, (size_t)B.w * 4 - step);
		memcpy(row + (size_t)B.w * 4 - step, keep, step);
	}
}

int main(int argc, char **argv)
{
	const char *file = NULL;
	int w = 0, h = 0;
	uint8_t *pic = NULL;

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--log"))
			logging = 1;
		else if (!strcmp(argv[i], "--size") && i + 1 < argc && sscanf(argv[i + 1], "%dx%d", &w, &h) == 2)
			i++;
		else if (!strcmp(argv[i], "--device") && i + 1 < argc && device_named(argv[i + 1]) >= 0)
			kwnn_gui_kind = device_named(argv[++i]);
		else if (argv[i][0] != '-' && !file)
			file = argv[i];
		else {
			fprintf(stderr, "usage: kwnn gui [--log] [--size WxH] [--device default|cpu|gpu|npu] [PICTURE.ppm]\n");
			return 2;
		}
	}
	if (file && !(pic = read_ppm(file, &w, &h)))
		return 1;
	if (open_display())
		return 1;
	if (pic)
		B.w = w, B.h = h;
	{
		struct piece says[8];

		blur_lines = flow(says, blur_says(says, 1), 0, 0);
	}
	if (!pic) {
		if (w < 32 || h < 32 || (long long)w * h > 4 << 20) {
			/* What the blur page has room for, at most 640x400: it is then shown at its size. */
			picture_box(&w, &h);
			w = (w > 640 ? 640 : w < 32 ? 32 : w) & ~3, h = (h > 400 ? 400 : h < 32 ? 32 : h) & ~3;
		}
		pic = test_picture(w, h);
	}
	signal(SIGINT, on_signal), signal(SIGTERM, on_signal), signal(SIGHUP, on_signal);
	open_input();
	nn = kwnn_open(kwnn_kinds[kwnn_gui_kind].options, why, sizeof(why));
	last_kind = kwnn_gui_kind;
	B.w = w, B.h = h;
	size_t n = (size_t)w * h * 4;
	/* The picture and its blur in the device's memory, where the browser reads and writes them in place. */
	B.src = nn ? kwnn_alloc(nn, n) : NULL;
	B.dst = nn ? kwnn_alloc(nn, n) : NULL;
	B.devmem = B.src && B.dst;
	if (!B.devmem) {
		if (nn)
			kwnn_free(nn, B.src), kwnn_free(nn, B.dst);
		B.src = malloc(n), B.dst = malloc(n);
	}
	B.ref = malloc(n), B.tmp = malloc(n * sizeof(float)), B.fin = malloc(n * sizeof(float)), B.fout = malloc(n * sizeof(float));
	if (!B.src || !B.dst || !B.ref || !B.tmp || !B.fin || !B.fout) {
		cleanup();
		fprintf(stderr, "kwnn: out of memory\n");
		return 1;
	}
	/* The window keeps its pictures as the display's pixels, blue first: the blur is the same in any order of the channels. */
	for (size_t i = 0; i < n; i += 4)
		B.src[i] = pic[i + 2], B.src[i + 1] = pic[i + 1], B.src[i + 2] = pic[i], B.src[i + 3] = pic[i + 3];
	memcpy(B.dst, B.src, n);
	B.pic = 1;
	free(pic);
	say("ready %dx%d picture %dx%d scale %d %s", W, H, w, h, S, nn ? kwnn_description(nn) : why);
	{
		int sx, sy, sw, sh;

		slider_box(&sx, &sy, &sw, &sh);
		say("slider %d %d %d %d", sx, sy, sw, sh);
	}
	set_sigma(4);

	int more = 0;	/* ms until the window may have something to do by itself (blur_ahead()); -1: nothing */
	double typed = now_ms();	/* the last input */

	while (!quit) {
		struct pollfd fds[3] = { { .fd = kfd, .events = POLLIN }, { .fd = mfd, .events = POLLIN }, { .fd = nn ? kwnn_fd(nn) : -1, .events = POLLIN } };
		unsigned short keys[16];
		int busy = (B.cpu == 1 || B.cpu == 2) || (page == BLUR && nn && B.built && B.njobs < (B.drift ? 2 : 1) && (B.want || B.drift)), nk, job;

		if (dirty)
			draw();
		if (B.tell) {
			char step[32] = "";

			/* (step: from the input that asked for this sigma to its blur on the display) */
			if (B.asked)
				snprintf(step, sizeof(step), " step=%.1f", now_ms() - B.asked);
			B.asked = 0, B.tell = 0;
			say("blur sigma=%.1f taps=%d ms=%.1f%s graph=%s", B.sigma, B.k, B.ms, step, blur_plan_name(&B.bl.plan));
		}
		poll(fds, 3, busy ? 0 : more >= 0 && more < 250 ? more : 250);
		more = -1;
		nk = read_input(keys, 16);
		if (nk & 0x10000)
			dirty |= D_POINTER;
		if (nk & 0x1ffff)
			typed = now_ms();
		for (int i = 0; i < (nk & 0xffff); i++) {
			switch (keys[i]) {
			case KEY_ESC: case KEY_Q: quit = 1; break;
			case KEY_1: set_page(BLUR); break;
			case KEY_2: set_page(TESTS); break;
			case KEY_3: set_page(INFO); break;
			case KEY_TAB: set_page((page + 1) % PAGES); break;
			case KEY_LEFT: if (page == BLUR) set_sigma(B.sigma - 0.5); break;
			case KEY_RIGHT: if (page == BLUR) set_sigma(B.sigma + 0.5); break;
			case KEY_SPACE: if (page == BLUR && nn && B.built) B.drift = !B.drift, B.cpu = 0, B.fps_t0 = now_ms(), B.fps_n = 0, dirty = 1; break;
			case KEY_C: if (page == BLUR && B.cpu != 1 && B.cpu != 2) cpu_start(); break;
			case KEY_D: if (nn) set_device(last_kind = (last_kind + 1) % KWNN_KINDS); break;	/* (past one the host refused, too) */
			case KEY_R: if (page == TESTS && nn) run_tests(); break;
			}
		}
		if (pclick) {
			pclick = 0;
			if (py >= LH + 12 * S && py < 2 * LH + 16 * S)
				for (int i = 0; i < PAGES; i++)
					if (px >= 8 * S + i * 9 * CW && px < 8 * S + i * 9 * CW + 8 * CW)
						set_page(i);
		}
		if (pdown && page == BLUR) {
			int sx, sy, sw, sh;
			slider_box(&sx, &sy, &sw, &sh);
			if (py >= sy - LH && py < sy + sh + LH && px >= sx - CW && px < sx + sw + CW)
				set_sigma(round((0.5 + (double)(px - sx) / sw * 11.5) * 2) / 2);
		}
		/* (an event may be of a blur that blur_flush() ended) */
		while (nn && (fds[2].revents & POLLIN) && (job = kwnn_done(nn)) > 0) {
			if (B.njobs && job == B.jobs[0])
				blur_done();
			else if (job == B.ahead)
				kwnn_wait(nn, job, -1), B.ahead = 0;
		}
		while (page == BLUR && nn && B.built && B.njobs < (B.drift ? 2 : 1) && (B.want || B.drift)) {
			if (B.drift)
				drift(), dirty |= D_PICTURES;
			blur_send();
		}
		if (B.cpu == 1 || B.cpu == 2)
			cpu_step();
		/* Nothing to do and nothing typed for a moment: what the window does by itself, a step a turn. */
		if (page == BLUR && !dirty && !pdown) {
			double since = now_ms() - typed;

			more = since < IDLE_MS ? (int)(IDLE_MS - since) + 1 : blur_ahead() ? 0 : -1;
		}
	}
	say("quit after %d blurs", B.frames);
	blur_flush();
	cleanup();
	if (nn)
		kwnn_close(nn);
	return 0;
}
