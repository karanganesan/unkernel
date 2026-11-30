/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com> */
/*
 * libkwnn: the user-space driver of kwnn, the neural network accelerator
 * of a unkernel guest (/dev/accel/accel*, DRM driver "kwnn"), which is
 * the browser's WebNN. A context is an open file of the device; graphs
 * are built by calling WebNN's operations by name, with their arguments
 * as WebNN documents them, so this header names no operation, data type
 * or option: what the browser has is asked (kwnn_operations(),
 * kwnn_limits()), and what it refuses comes back in its own words
 * (kwnn_error()).
 *
 * A context is used by one thread at a time. Functions that return a
 * pointer return NULL on failure, the others a negative errno; the
 * context's kwnn_error() says what failed.
 *
 *	kwnn *nn = kwnn_open(NULL, err, sizeof(err));
 *	kwnn_builder *b = kwnn_builder_new(nn);
 *	unsigned shape[] = { 1, 4 };
 *	kwnn_operand x = kwnn_input(b, "x", "float32", shape, 2);
 *	kwnn_operand y = kwnn_call(b, "clamp", "[%o, {'minValue': %g}]", x, 0.0);
 *	const char *names[] = { "y" };
 *	kwnn_graph *g = kwnn_build(b, names, &y, 1);
 *	struct kwnn_io in = { "x", data, 16 }, out = { "y", result, 16 };
 *	kwnn_compute(g, &in, 1, &out, 1);
 */
#ifndef KWNN_H
#define KWNN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KWNN_MAX_RANK 8

typedef struct kwnn kwnn;
typedef struct kwnn_builder kwnn_builder;
typedef struct kwnn_graph kwnn_graph;
typedef struct kwnn_tensor kwnn_tensor;
/* An operand of a builder; 0 is none (the call that made it failed). */
typedef unsigned kwnn_operand;

/* An operand's or a tensor's data type (WebNN's name) and shape. */
struct kwnn_desc {
	char type[16];
	unsigned rank;
	unsigned shape[KWNN_MAX_RANK];
};

/* A named input or output of a graph and the caller's memory for it. */
struct kwnn_io {
	const char *name;
	void *data;
	size_t size;
};

/* A named input or output of a graph and the tensor bound to it. */
struct kwnn_binding {
	const char *name;
	kwnn_tensor *tensor;
};

/*
 * Is there an accelerator? 1 or 0; no context is made. If @path is not
 * NULL it gets the device's path.
 */
int kwnn_available(char *path, size_t pathlen);

/*
 * Open the accelerator and make its context. @options is WebNN's
 * MLContextOptions as JSON (NULL: the host's default; the environment's
 * KWNN_OPTIONS when set). On failure NULL, and @err (if not NULL) says
 * why: no device (a browser without WebNN), or what the browser refused.
 * With KWNN_LINK=tcp:HOST:PORT or unix:PATH in the environment the host is
 * one that serves the stream on a socket, and no device is looked for.
 */
kwnn *kwnn_open(const char *options, char *err, size_t errlen);
void kwnn_close(kwnn *nn);

/* What failed last on this context ("" if nothing has). */
const char *kwnn_error(const kwnn *nn);
/* The device file, and what the host says it is. */
const char *kwnn_path(const kwnn *nn);
const char *kwnn_description(const kwnn *nn);
/* MLContext.opSupportLimits() as JSON. */
const char *kwnn_limits(const kwnn *nn);
/*
 * A member of the limits by its path, names joined by dots
 * ("conv2d.input.dataTypes", "preferredInputLayout"): its JSON text (a
 * string without its quotes) into @out; the length, 0 if there is none.
 */
size_t kwnn_limit(const kwnn *nn, const char *path, char *out, size_t max);
/* MLContext.accelerated: 1, 0, or -1 where the browser does not say. */
int kwnn_accelerated(const kwnn *nn);
/* The operations kwnn_call() takes here, sorted; returns how many. */
unsigned kwnn_operations(const kwnn *nn, const char *const **names);
int kwnn_has_operation(const kwnn *nn, const char *name);
/* A data type's size in bits, 0 if tensors of this context cannot have it. */
unsigned kwnn_type_bits(const kwnn *nn, const char *type);
/* The bytes a tensor of @desc takes, 0 for a type without a size here. */
size_t kwnn_desc_size(const kwnn *nn, const struct kwnn_desc *desc);
/* A file descriptor for poll() with kwnn_compute_async(): the device's, or with KWNN_LINK an eventfd. */
int kwnn_fd(const kwnn *nn);

/*
 * Memory of the device for tensor data: @size bytes, zeroed, in adjacent
 * pages wherever the device can have them. It is used like any memory
 * (kwnn_compute(), kwnn_tensor_write() and _read() take any range of it),
 * and data in it crosses to the browser and back in place: no copy in the
 * guest, nothing pinned for each job. Other memory works everywhere too,
 * a little slower. NULL on failure.
 */
void *kwnn_alloc(kwnn *nn, size_t size);
/* Give it back. What a job not yet done uses of it stays until the job is. */
void kwnn_free(kwnn *nn, void *memory);

/* MLGraphBuilder. */
kwnn_builder *kwnn_builder_new(kwnn *nn);
/* Drop a builder that will not be built. */
void kwnn_builder_free(kwnn_builder *b);
kwnn_operand kwnn_input(kwnn_builder *b, const char *name, const char *type, const unsigned *shape, unsigned rank);
/* The data is read during the call. */
kwnn_operand kwnn_constant(kwnn_builder *b, const char *type, const unsigned *shape, unsigned rank, const void *data, size_t size);
/* A scalar constant: builder.constant(type, value). */
kwnn_operand kwnn_scalar(kwnn_builder *b, const char *type, double value);

/*
 * builder[operation](...args): @args is the JSON list of the arguments,
 * in which a ' stands for a " and these stand for the values that follow:
 *
 *	%o   an operand (kwnn_operand)
 *	%d   an int            %u   an unsigned
 *	%g   a double (infinities and NaN included)
 *	%n   a long long, sent as a BigInt
 *	%s   a string          %b   an int as true or false
 *	%j   JSON text, as it is
 *	%*o %*d %*u %*g       a list: its length (unsigned), then a pointer
 *
 * kwnn_call(b, "conv2d", "[%o, %o, {'groups': %u, 'padding': %*u}]", x,
 * w, 4u, 4u, pad). Returns the result, or 0. Calls are sent together with
 * the next kwnn_describe() or kwnn_build(), so what the browser refuses
 * shows there (kwnn_error() names the operation).
 */
kwnn_operand kwnn_call(kwnn_builder *b, const char *operation, const char *args, ...);
/* An operation that returns @n operands (split, gru, lstm). 0, or a negative errno. */
int kwnn_calln(kwnn_builder *b, kwnn_operand *results, unsigned n, const char *operation, const char *args, ...);
/* An operand's data type and shape, as the browser computed them. */
int kwnn_describe(kwnn_builder *b, kwnn_operand operand, struct kwnn_desc *desc);

/*
 * builder.build({name: output, ...}). The builder is gone afterwards,
 * whether this succeeds or not.
 */
kwnn_graph *kwnn_build(kwnn_builder *b, const char *const *names, const kwnn_operand *outputs, unsigned n);
void kwnn_graph_free(kwnn_graph *g);
/* The graph's inputs and outputs; returns how many. */
unsigned kwnn_graph_inputs(const kwnn_graph *g, const char *const **names, const struct kwnn_desc **descs);
unsigned kwnn_graph_outputs(const kwnn_graph *g, const char *const **names, const struct kwnn_desc **descs);
/* MLGraph.devices, comma separated ("" where the browser does not say). */
const char *kwnn_graph_devices(const kwnn_graph *g);
/* The time build() took in the browser, in ms. */
double kwnn_graph_build_ms(const kwnn_graph *g);

/*
 * One inference: write the inputs, dispatch, read the outputs, in one
 * job. The data goes to the browser from where it lies and comes back
 * to where it is wanted (fastest for kwnn_alloc()'s memory). Inputs left
 * out keep what they held.
 */
int kwnn_compute(kwnn_graph *g, const struct kwnn_io *inputs, unsigned nin, const struct kwnn_io *outputs, unsigned nout);

/*
 * The same, not waited for: returns the job (> 0). The memory must stay
 * as it is until kwnn_wait() returned for the job. The file descriptor
 * becomes readable when a job is done; kwnn_done() says which.
 */
int kwnn_compute_async(kwnn_graph *g, const struct kwnn_io *inputs, unsigned nin, const struct kwnn_io *outputs, unsigned nout);

/*
 * Several inferences in one job, of graphs of one context (each graph at
 * most once): all are dispatched before any is waited for, and the job is
 * done when every one has its outputs. A browser may compute graphs at
 * the same time where it computes one graph's operations in turn
 * (Chromium's does, a graph a thread), so work cut into parts, a graph
 * for each, can take less time than in one graph.
 */
struct kwnn_run {
	kwnn_graph *graph;
	const struct kwnn_io *inputs;
	unsigned nin;
	const struct kwnn_io *outputs;
	unsigned nout;
};
int kwnn_compute_all(const struct kwnn_run *runs, unsigned n);
/* The same, not waited for, as kwnn_compute_async(). */
int kwnn_compute_all_async(const struct kwnn_run *runs, unsigned n);

/* The next finished job (and its event consumed), 0 if none is, or a negative errno. Does not wait. */
int kwnn_done(kwnn *nn);
/* Wait for a job at most @timeout_ms (< 0: for ever), and end it. -ETIMEDOUT if it is not done. */
int kwnn_wait(kwnn *nn, int job, int timeout_ms);

/* MLTensor: createTensor(), writeTensor(), readTensor(), dispatch(). */
#define KWNN_TENSOR_READABLE	1
#define KWNN_TENSOR_WRITABLE	2
kwnn_tensor *kwnn_tensor_new(kwnn *nn, const struct kwnn_desc *desc, unsigned flags);
void kwnn_tensor_free(kwnn_tensor *t);
size_t kwnn_tensor_size(const kwnn_tensor *t);
int kwnn_tensor_write(kwnn_tensor *t, const void *data, size_t size);
int kwnn_tensor_read(kwnn_tensor *t, void *data, size_t size);
int kwnn_dispatch(kwnn_graph *g, const struct kwnn_binding *inputs, unsigned nin, const struct kwnn_binding *outputs, unsigned nout);

/*
 * A job as it is (nn/PROTOCOL.md), for what this header has no function
 * for: @cmd is the JSON list of messages; @bufs (struct drm_kwnn_buf)
 * and @nbufs its buffers. The reply's JSON (valid until the context's
 * next call) or NULL, with kwnn_error() set, when the job or one of its
 * messages failed. kwnn_id() gives a free object id.
 */
const char *kwnn_job(kwnn *nn, const char *cmd, const void *bufs, unsigned nbufs);
unsigned kwnn_id(kwnn *nn);

#ifdef __cplusplus
}
#endif

#endif /* KWNN_H */
