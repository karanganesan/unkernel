<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
<!-- Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com> -->
# kwnn command stream (version 1)

What the guest's library (`nn/lib/kwnn.c`, `nn/py/kwnn.py`) sends to the
host (`js/core/nn.ts`, `NnHost`) through the accelerator device
(`/dev/accel/accel*`, DRM driver `kwnn`; UAPI `nn/lib/kwnn_accel.h`, the
kernel's `include/uapi/drm/kwnn_accel.h`). The kernel carries it unread.

## Jobs

An open file is one WebNN context of the host's (`MLContext`). Work goes
as jobs (`DRM_IOCTL_KWNN_SUBMIT`): a command stream, buffers of the
caller's memory, and room for a reply.

- The command stream is UTF-8 JSON: an array of messages, run in order. A
  job's messages all run, or up to the first that fails.
- Buffers are named in messages by their index in the job. One with
  `DRM_KWNN_BUF_READ` is read when its message runs (WebNN copies there);
  one with `DRM_KWNN_BUF_WRITE` is filled before the job completes. A
  buffer's size is the data's size exactly. A buffer is any memory of
  the caller, or a range of a buffer object (`DRM_IOCTL_KWNN_BO_CREATE`:
  the library's `kwnn_alloc()`), which is in adjacent pages where the
  device could have them: the host reads those in place and has the
  browser write a tensor straight into them. A buffer must stay as it is
  until its job is done; one the host fills may be written until then,
  also after the file was closed.
- The reply is JSON: `{"ok": [results]}`, one result for each message
  that has one, in order; or `{"error": {"index", "op", "name",
  "message"}}`: the index of the message that failed (-1: the job itself,
  or a tensor read), its `op` (for `call`, the operation's name), and the
  error's name and message as the browser gave them (`TypeError`,
  `NotSupportedError`, ...) or `StreamError` for what this protocol
  refuses. A reply longer than the job's room is `{"error": {"name":
  "ReplyTooLarge", "need": bytes}}`; the messages have run.
- Jobs of one file run in the order submitted. A job waits for a message
  whose result later messages need (`context`, `build`, `tensor`, the
  first `compute` of a graph); tensor reads do not hold up the messages
  after them, nor the file's next job (WebNN orders them itself), and the
  job completes when its reads have.
- The job's status (`drm_kwnn_submit.status`) is 0 whenever there is a
  reply; `-ENODEV` when the host's accelerator went away, `-EIO` for a
  file whose context was lost (close it and open another).

## Objects

Builders, operands, graphs, tensors and data are named by ids the library
chooses: positive integers, unique among the file's live objects. A
context has no id: it is the file.

## Messages

| op | fields | result |
| --- | --- | --- |
| `context` | `options`? (MLContextOptions, passed to `createContext()` unread) | `{version, limits, types, operations, accelerated?}` |
| `limits` | | `opSupportLimits()` |
| `builder` | `id` | |
| `input` | `b`, `id`, `name`, `desc` (MLOperandDescriptor) | |
| `constant` | `b`, `id`, and `desc` with `buf` (a READ buffer) or `data` (a data object, consumed); or `dataType`, `value` (a scalar); or `tensor` (a constant tensor) | |
| `call` | `b`, `name`, `args`, and `id` (one operand), `ids` (a list of operands) or `base` | with `base`: `{list, operands}` |
| `describe` | `ids` (operands) | `[{dataType, shape}, ...]` |
| `build` | `b`, `id` (the graph), `outputs` (`{name: operand}`) | `{inputs, outputs, devices, buildMs}` |
| `tensor` | `id`, `desc` (MLTensorDescriptor); with `constant: true` also `buf` | |
| `write` | `tensor`, `buf` (READ) | |
| `dispatch` | `graph`, `inputs`, `outputs` (`{name: tensor}`) | |
| `read` | `tensor`, `buf` (WRITE) | |
| `compute` | `graph`, `inputs` (`{name: READ buffer}`), `outputs` (`{name: WRITE buffer}`) | |
| `data` | `id`, `size` | |
| `append` | `data`, `buf` (READ) | |
| `destroy` | `ids` | |

- `context` is a file's first message, once. `version` is this
  protocol's; `limits` is `MLContext.opSupportLimits()` as the browser
  gives it; `types` maps each data type tensors of this context can have
  to its size in bits (measured: a tensor of it, read back);
  `operations` are the names `call` takes, sorted: every method of the
  browser's `MLGraphBuilder` other than `input`, `constant` and `build`.
  `accelerated` is `MLContext.accelerated` where the browser has it.
- `call` is `builder[name](...args)`. In `args`, `{"$": id}` stands for
  the operand `id` (anywhere: in lists, in option dictionaries), and
  `{"n": "inf" | "-inf" | "nan" | digits}` for a number JSON cannot carry
  (digits: a BigInt). Everything else goes as it is, so an option the
  browser adds needs nothing here. An operation that returns a list
  (`split`, `gru`, `lstm`) takes `ids`, as many as it returns. A caller
  that cannot know how many gives `base` instead: the operands get the
  ids from `base` on, and the result says whether the operation returned
  a list (`list`) and what each operand is (`operands`: `{dataType,
  shape}`), which also saves a `describe`.
- `build` ends the builder: it and its operands are gone, the graph
  keeps the constants. `inputs` and `outputs` map names to `{dataType,
  shape}`; `devices` is `MLGraph.devices` (or null); `buildMs` the time
  `build()` took on the host.
- `compute` is the common inference in one message: the host keeps a
  tensor for each of the graph's inputs and outputs (made at the graph's
  first `compute`), writes the given inputs, dispatches, and reads the
  given outputs. Inputs left out keep what they held. A job of several
  `compute` messages, a graph each, dispatches them all before any read
  is waited for, so a browser that computes graphs beside each other
  does (`kwnn_compute_all()`).
- `data` and `append` send a constant too large for one job's buffers in
  parts: `data` makes an object of `size` bytes, `append` fills it in
  order, and a `constant` with `data` takes it.
- `destroy` frees graphs (with their `compute` tensors), tensors, data
  and unbuilt builders; unknown ids are ignored. Closing the file
  destroys its context and everything of it.
- The host limits what one file holds (constants, tensors, data: 4 GiB by
  default): a message over it fails with `StreamError`.

## The socket link

A program run where the library was built has no accelerator device. With
`KWNN_LINK=tcp:HOST:PORT` or `unix:PATH` its library sends the same jobs to
a host that serves them on a socket (`test/nn/relay.mjs`; `test/nn/link.ts`
is the host's end), and the socket is in the device's place: a connection
is an open file, so a context, and its end closes it. Numbers are
little-endian, 32 bits unless said.

- The program greets with `"KWNL"` (0x4c4e574b) and the link's version
  (1). The host answers with the same magic, its version, a status, the
  limits of a job (the command's size, the number of buffers, the reply's
  room: `struct drm_kwnn_info`'s) and a length with that many bytes of
  text: status 0 and what the host says it is, or a negative errno
  (`-ENODEV`) and why it has no accelerator, after which it closes.
- A job is the frame `1, job, cmd_size, nbufs, reply_size`, then for each
  buffer `size` (64 bits), `flags` (`DRM_KWNN_BUF_*`) and 0, then the
  command stream, then the bytes of each buffer the host reads, in order.
  The program chooses `job`, unique among its jobs in flight.
- A job's end is the frame `2, job, status, reply_len, data`, then the
  reply, then, if `data` is 1 (status 0), the bytes of each buffer the
  host fills, in order. Status and reply are a job's (Jobs).
- When the socket ends, the host ends the connection's jobs with its
  context; the program's jobs in flight end with `-ENODEV`.

The library's calls do what they do on the device: jobs waited for or not,
`kwnn_fd()` for `poll()` (an eventfd here), memory of `kwnn_alloc()` (the
program's own here). The data crosses the socket, so nothing is in place.
The Python binding speaks to the device only.

## Versions

A library checks `context`'s `version` and refuses another. Operations,
data types, options and limits are not part of the version: they are what
the browser has, by name.
