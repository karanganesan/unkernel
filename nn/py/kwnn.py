# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
"""WebNN for Python programs in a unkernel guest.

The guest's neural network accelerator (/dev/accel/accel*, DRM driver
"kwnn") is the browser's WebNN. This module is that API by its own names
(https://www.w3.org/TR/webnn/), over the device's ioctls: no C, nothing to
build, any Python 3.8 or later.

    import kwnn

    ctx = kwnn.ML().createContext()            # or {"powerPreference": ...}
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", {"dataType": "float32", "shape": [1, 4]})
    y = b.clamp(b.mul(x, b.constant("float32", 2)), {"minValue": 0})
    graph = b.build({"y": y})
    out = graph.compute({"x": array("f", [1, -2, 3, -4])})["y"]

What is a promise in JavaScript blocks here. An operation is any method of
MLGraphBuilder the browser has (MLContext.operations lists them), with the
arguments WebNN documents; nothing is listed in this file, so what a
browser adds works, and what it refuses raises kwnn.Error with its own
words. Data is anything with the buffer protocol (bytes, array, memoryview,
numpy arrays). MLContext.opSupportLimits() is the browser's, as it is.

Beyond WebNN, for speed: MLGraph.compute() (the inputs written, a
dispatch and the outputs read in one job), and MLContext.alloc() (memory of
the device, which the browser reads and fills in place). What a program
does again and again (an inference, a tensor's write, read or dispatch) is
a job made once: the guest's CPU is software, and Python on it takes
longer to make a job than the job takes.

kwnn.available() says whether there is an accelerator: there is none in a
browser without WebNN (most, today), and kwnn.ML().createContext() then
raises kwnn.NoDevice.
"""
import array
import ctypes
import errno
import fcntl
import json
import math
import mmap
import os
import time

__all__ = ["ML", "MLContext", "MLGraphBuilder", "MLGraph", "MLOperand", "MLTensor", "Error", "NoDevice", "available"]

STREAM_VERSION = 1


class Error(Exception):
    """What the browser, the host or the device refused. `name` is the
    error's name in the browser (TypeError, NotSupportedError, ...) or
    StreamError, `op` the operation or message that failed."""

    def __init__(self, message, name="Error", op=""):
        super().__init__(f"{op}: {name}: {message}" if op else f"{name}: {message}")
        self.name, self.op, self.message = name, op, message


class NoDevice(Error):
    """There is no accelerator: the host has no WebNN, or it is off."""

    def __init__(self, message):
        super().__init__(message, "NoDevice")


# --- the device's ioctls (nn/lib/kwnn_accel.h) -------------------------------

def _iowr(nr, struct):
    return (3 << 30) | (ctypes.sizeof(struct) << 16) | (ord("d") << 8) | nr


class _Version(ctypes.Structure):
    _fields_ = [("major", ctypes.c_int), ("minor", ctypes.c_int), ("patch", ctypes.c_int), ("name_len", ctypes.c_size_t),
                ("name", ctypes.c_void_p), ("date_len", ctypes.c_size_t), ("date", ctypes.c_void_p), ("desc_len", ctypes.c_size_t),
                ("desc", ctypes.c_void_p)]


class _Query(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("size", ctypes.c_uint32), ("pointer", ctypes.c_uint64)]


class _Info(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("max_cmd_size", ctypes.c_uint32), ("max_bufs", ctypes.c_uint32), ("max_reply_size", ctypes.c_uint32)]


class _Buf(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_uint64), ("size", ctypes.c_uint64), ("flags", ctypes.c_uint32), ("handle", ctypes.c_uint32)]


class _Submit(ctypes.Structure):
    _fields_ = [("cmd", ctypes.c_uint64), ("bufs", ctypes.c_uint64), ("reply", ctypes.c_uint64), ("cmd_size", ctypes.c_uint32),
                ("nbufs", ctypes.c_uint32), ("reply_size", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("job", ctypes.c_uint32),
                ("reply_len", ctypes.c_uint32), ("status", ctypes.c_int32), ("pad", ctypes.c_uint32)]


class _Wait(ctypes.Structure):
    _fields_ = [("reply", ctypes.c_uint64), ("timeout_ns", ctypes.c_int64), ("job", ctypes.c_uint32), ("reply_size", ctypes.c_uint32),
                ("reply_len", ctypes.c_uint32), ("status", ctypes.c_int32)]


class _BoCreate(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint64), ("flags", ctypes.c_uint32), ("handle", ctypes.c_uint32)]


class _BoOffset(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("offset", ctypes.c_uint64)]


class _GemClose(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint32), ("pad", ctypes.c_uint32)]


_VERSION = _iowr(0x00, _Version)
_GEM_CLOSE = (1 << 30) | (ctypes.sizeof(_GemClose) << 16) | (ord("d") << 8) | 0x09
_QUERY, _SUBMIT, _WAIT, _BO_CREATE, _BO_OFFSET = (_iowr(0x40 + i, s) for i, s in enumerate((_Query, _Submit, _Wait, _BoCreate, _BoOffset)))
_READ, _WRITE = 1, 2
_SUBMIT_WAIT = 1
_FOREVER = (1 << 63) - 1
_ROOM = 4096  # for the reply of a job that gives no long one
_OK = b'{"ok":[]}'  # the reply of a job whose messages give no result: an inference's, every time
_OK_LEN, _OK_HEAD = len(_OK), int.from_bytes(_OK[:8], "little")
# JSON by one encoder and one decoder kept: json.dumps() with separators makes an encoder for every call, and
# json.loads() of bytes looks for their encoding first, each a few hundred microseconds on the guest's CPU.
_encode = json.JSONEncoder(separators=(",", ":"), ensure_ascii=False).encode
_decode = json.JSONDecoder().decode
_CALLS = 64  # the prepared jobs a graph keeps (one for each way it is called) before it starts over


def _driver(fd):
    name = ctypes.create_string_buffer(16)
    v = _Version(name_len=15, name=ctypes.addressof(name))
    try:
        fcntl.ioctl(fd, _VERSION, v)
    except OSError:
        return ""
    return name.value.decode()


def _find():
    """The accelerator, open: (fd, path). Raises NoDevice."""
    given = os.environ.get("KWNN_DEVICE")
    why = None
    for path in [given] if given else [f"/dev/accel/accel{i}" for i in range(64)]:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CLOEXEC | os.O_NONBLOCK)
        except FileNotFoundError:
            continue
        except OSError as e:
            why = e
            continue
        if _driver(fd) == "kwnn":
            return fd, path
        os.close(fd)
    if why:
        raise NoDevice(f"the accelerator cannot be opened: {why.strerror}")
    raise NoDevice("no accelerator: no /dev/accel device with the kwnn driver (the host has no WebNN, or it is off)")


def available():
    """Is there an accelerator? No context is made."""
    try:
        os.close(_find()[0])
        return True
    except NoDevice:
        return False


def _address(data, writable):
    """(address, size, what to keep alive) of anything with the buffer protocol."""
    kind = type(data)
    if kind is bytearray or kind is array.array:
        # The usual ones, without a memoryview made for the question (what is kept holds the object as it is: it cannot be resized meanwhile).
        n = len(data) if kind is bytearray else len(data) * data.itemsize
        if n == 0:
            raise Error("no data", "TypeError")
        keep = ctypes.c_char.from_buffer(data)
        return ctypes.addressof(keep), n, keep
    m = memoryview(data)
    if not m.contiguous:
        raise Error("the data is not contiguous", "TypeError")
    n = m.nbytes
    if n == 0:
        raise Error("no data", "TypeError")
    if m.readonly:
        if writable:
            raise Error("the buffer is read-only", "TypeError")
        # bytes and the like: their memory as it is, held by `keep`.
        keep = bytes(m) if not isinstance(data, bytes) else data
        return ctypes.cast(ctypes.c_char_p(keep), ctypes.c_void_p).value, n, keep
    keep = (ctypes.c_char * n).from_buffer(m)
    return ctypes.addressof(keep), n, (keep, m)


def _plain(v):
    """A WebNN argument as the command stream carries it."""
    if isinstance(v, MLOperand):
        return {"$": v._id}
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return v if -(1 << 53) <= v <= (1 << 53) else {"n": str(v)}
    if isinstance(v, float):
        if math.isnan(v):
            return {"n": "nan"}
        if math.isinf(v):
            return {"n": "inf" if v > 0 else "-inf"}
        return v
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "tolist"):  # numpy scalars and arrays
        return _plain(v.tolist())
    raise Error(f"not a WebNN argument: {v!r}", "TypeError")


class _Call:
    """A job made once and run again and again: its command and structures
    are kept, and a run fills in where its buffers are. For what a program
    repeats (an inference, a tensor's write or read), since Python on the
    guest's CPU takes longer to make such a job than the job takes."""

    __slots__ = ("ctx", "cmd", "bufs", "flags", "submit", "last", "reply", "head")

    def __init__(self, ctx, messages, flags):
        cmd = _encode(messages).encode()
        n = len(flags)
        self.ctx, self.flags = ctx, flags
        self.cmd = ctypes.create_string_buffer(cmd, len(cmd))
        self.bufs = (_Buf * max(n, 1))()
        for i, f in enumerate(flags):
            self.bufs[i].flags = f
        #: The buffers of the last run whose place cannot have changed since (run()).
        self.last = [None] * n
        self.reply = self.head = None
        self.submit = _Submit(cmd=ctypes.addressof(self.cmd), bufs=ctypes.addressof(self.bufs) if n else 0, cmd_size=len(cmd),
                              nbufs=n, reply_size=_ROOM, flags=_SUBMIT_WAIT)

    def run(self, *groups):
        """Run the job with these buffers (iterables of them, in the job's order) and wait for it."""
        ctx, bufs, last, s = self.ctx, self.bufs, self.last, self.submit
        if ctx._fd < 0:
            raise Error("the context is destroyed", "InvalidStateError")
        keep, i = None, 0
        for group in groups:
            for data in group:
                # The same object as last time, of a kind that stays where it is: nothing to find out.
                if data is not last[i]:
                    b, kind = bufs[i], type(data)
                    region = ctx._region(data) if kind is memoryview else None
                    if region:
                        # The device's memory: mapped for as long as the context lives.
                        b.handle, b.ptr, b.size = region
                        last[i] = data
                    else:
                        b.ptr, b.size, k = _address(data, self.flags[i] == _WRITE)
                        b.handle = 0
                        # (bytes cannot change and are kept here; anything else may be resized after the run)
                        last[i] = data if kind is bytes else None
                        if kind is not bytes:
                            if keep is None:
                                keep = []
                            keep.append(k)
                i += 1
        if i != len(last):
            raise Error(f"the job takes {len(last)} buffers, not {i}", "TypeError")
        if ctx._busy:
            # A job inside a job (a finalizer's): by the long way, with structures of its own.
            return ctx._job(_decode(self.cmd.raw.decode()), [(d, self.flags[j]) for j, d in enumerate(d for g in groups for d in g)])
        if self.reply is not ctx._reply:
            self.reply = ctx._reply
            s.reply = ctypes.addressof(ctx._reply)
            self.head = ctypes.c_uint64.from_buffer(ctx._reply)
        ctx._busy = True
        try:
            try:
                fcntl.ioctl(ctx._fd, _SUBMIT, s)
            except OSError as e:
                raise ctx._refused(e) from None
            # The reply of a job that gives nothing, seen by its length and its first eight bytes; anything else the long way.
            if s.status or s.reply_len != _OK_LEN or self.head.value != _OK_HEAD:
                return ctx._done(s.status, s.reply_len, s.job, _ROOM, ctx._reply)
            return None
        finally:
            ctx._busy = False


class ML:
    """navigator.ml."""

    def createContext(self, options=None):
        return MLContext(options)


class MLContext:
    """A WebNN context: an open file of the device."""

    def __init__(self, options=None):
        self._fd, self.path = _find()
        self._next = 0
        self._regions = []
        self._reply = ctypes.create_string_buffer(65536)
        self._cmd = ctypes.create_string_buffer(4096)
        self._room = _ROOM
        # A job is out (and how many jobs were asked for meanwhile, by finalizers: those get structures of their own).
        self._busy, self._nested = False, 0
        # The job structure of _job(), kept: only what differs from the job before is set.
        self._submit = _Submit(cmd=ctypes.addressof(self._cmd), reply=ctypes.addressof(self._reply), reply_size=_ROOM, flags=_SUBMIT_WAIT)
        try:
            info = _Info()
            fcntl.ioctl(self._fd, _QUERY, _Query(type=0, size=ctypes.sizeof(info), pointer=ctypes.addressof(info)))
            self._max_reply = info.max_reply_size
            text = ctypes.create_string_buffer(256)
            fcntl.ioctl(self._fd, _QUERY, _Query(type=1, size=255, pointer=ctypes.addressof(text)))
            #: What the host says it is.
            self.description = text.value.decode(errors="replace")
            if options is None and os.environ.get("KWNN_OPTIONS"):
                options = json.loads(os.environ["KWNN_OPTIONS"])
            r = self._job([{"op": "context", **({"options": options} if options else {})}], room=self._max_reply)[0]
        except BaseException:
            os.close(self._fd)
            self._fd = -1
            raise
        if r.get("version") != STREAM_VERSION:
            self.destroy()
            raise Error(f"the host speaks version {r.get('version')} of the command stream, this module {STREAM_VERSION}")
        self._limits = r["limits"]
        self._types = r["types"]
        #: The operations MLGraphBuilder has here, sorted.
        self.operations = r["operations"]
        self._has = frozenset(self.operations)
        #: MLContext.accelerated, or None where the browser does not say.
        self.accelerated = r.get("accelerated")

    # -- jobs

    def _id(self):
        self._next += 1
        return self._next

    def _job(self, messages, bufs=(), room=_ROOM):
        """Run a job and wait for it: the results of its messages."""
        if self._fd < 0:
            raise Error("the context is destroyed", "InvalidStateError")
        cmd = _encode(messages).encode()
        length = len(cmd)
        # The structures kept for jobs, unless this is a job inside a job (a finalizer's, say a builder's that is
        # collected meanwhile): that one gets its own, reply included.
        nested = self._busy
        if nested:
            self._nested += 1
            reply = ctypes.create_string_buffer(room + 1)
            command = ctypes.create_string_buffer(cmd, length)
            s = _Submit(cmd=ctypes.addressof(command), reply=ctypes.addressof(reply), reply_size=room, flags=_SUBMIT_WAIT)
        else:
            s = self._submit
            if room != self._room:
                if len(self._reply) < room + 1:
                    self._reply = ctypes.create_string_buffer(room + 1)
                    s.reply = ctypes.addressof(self._reply)
                s.reply_size = self._room = room
            # The command in room that is kept (a buffer made for each job costs more than the copy).
            if length > len(self._cmd):
                self._cmd = ctypes.create_string_buffer(2 * length)
                s.cmd = ctypes.addressof(self._cmd)
            reply = self._reply
        self._busy = True
        try:
            if not nested:
                ctypes.memmove(self._cmd, cmd, length)
            keep, n = [], len(bufs)
            if n:
                table = (_Buf * n)()
                for i, (data, flags) in enumerate(bufs):
                    region = self._region(data) if isinstance(data, memoryview) else None
                    if region:
                        table[i] = _Buf(ptr=region[1], size=region[2], flags=flags, handle=region[0])
                        continue
                    addr, size, k = _address(data, flags == _WRITE)
                    keep.append(k)
                    table[i] = _Buf(ptr=addr, size=size, flags=flags)
                s.bufs, s.nbufs = ctypes.addressof(table), n
            elif s.nbufs:
                s.bufs = s.nbufs = 0
            s.cmd_size = length
            try:
                fcntl.ioctl(self._fd, _SUBMIT, s)
            except OSError as e:
                raise self._refused(e) from None
            return self._done(s.status, s.reply_len, s.job, room, reply)
        finally:
            self._busy = nested

    def _refused(self, e):
        """The Error for a submit the device refused."""
        if e.errno == errno.ENODEV:
            return Error("the accelerator went away (the host's WebNN context can no longer be made)", "InvalidStateError")
        return Error(f"submit: {e.strerror}", "OSError")

    def _done(self, status, length, job, room, reply):
        """A submitted job's end: the results of its messages, from its reply in `reply`."""
        while status == -errno.EINPROGRESS:
            # A signal ended the wait; the job went on.
            w = _Wait(reply=ctypes.addressof(reply), timeout_ns=_FOREVER, job=job, reply_size=room)
            try:
                fcntl.ioctl(self._fd, _WAIT, w)
            except InterruptedError:
                continue
            status, length = w.status, w.reply_len
        if status == -errno.ENODEV:
            raise Error("the accelerator went away (the host's WebNN context can no longer be made)", "InvalidStateError")
        if status == -errno.EIO:
            raise Error("the context was lost", "InvalidStateError")
        if status:
            raise Error(f"the job failed: {os.strerror(-status)}", "OSError")
        # (the reply's bytes alone: the buffer's .raw is a copy of all its room, a megabyte after the context's reply)
        text = reply[:min(length, room)]
        if text == _OK:
            return []
        answer = _decode(text.decode())
        if "error" in answer:
            e = answer["error"]
            raise Error(e.get("message", ""), e.get("name", "Error"), e.get("op", ""))
        return answer["ok"]

    def _region(self, view):
        """(handle, offset, size) if the memoryview lies in memory of alloc()."""
        if not self._regions:
            return None
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(view))
        except (TypeError, ValueError):
            return None
        for handle, base, size, _map in self._regions:
            if base <= addr and addr + view.nbytes <= base + size:
                return handle, addr - base, view.nbytes
        return None

    # -- WebNN

    def opSupportLimits(self):
        return self._limits

    def createTensor(self, descriptor):
        t = MLTensor(self, descriptor)
        self._job([{"op": "tensor", "id": t._id, "desc": _plain(descriptor)}])
        return t

    def writeTensor(self, tensor, data):
        call = tensor._write
        if call is None:
            call = tensor._write = _Call(self, [{"op": "write", "tensor": tensor._id, "buf": 0}], [_READ])
        call.run((data,))

    def readTensor(self, tensor, outputData=None):
        """The tensor's bytes; into outputData if given (then None)."""
        out = bytearray(tensor._size) if outputData is None else outputData
        call = tensor._read
        if call is None:
            call = tensor._read = _Call(self, [{"op": "read", "tensor": tensor._id, "buf": 0}], [_WRITE])
        call.run((out,))
        return bytes(out) if outputData is None else None

    def dispatch(self, graph, inputs, outputs):
        key = (tuple(inputs.items()), tuple(outputs.items()))
        call = graph._calls.get(key)
        if call is None:
            if len(graph._calls) >= _CALLS:
                graph._calls.clear()
            call = graph._calls[key] = _Call(self, [{"op": "dispatch", "graph": graph._id, "inputs": {k: t._id for k, t in inputs.items()},
                                                     "outputs": {k: t._id for k, t in outputs.items()}}], [])
        call.run()

    def destroy(self):
        if self._fd >= 0:
            for _handle, _base, _size, m in self._regions:
                try:
                    m.close()
                except (BufferError, ValueError):
                    pass
            self._regions = []
            os.close(self._fd)
            self._fd = -1

    # -- beyond WebNN

    def sizeOf(self, descriptor):
        """The bytes a tensor of the descriptor takes."""
        bits = self._types.get(descriptor["dataType"])
        if not bits:
            raise Error(f"tensors of this context cannot be {descriptor['dataType']}", "TypeError")
        n = 1
        for d in descriptor["shape"]:
            n *= d
        return (n * bits + 7) // 8

    def alloc(self, size):
        """`size` bytes of the device's memory, zeroed, as a memoryview: the
        browser reads and fills it in place, so data in it (and in slices
        of it) crosses without a copy in the guest. numpy.frombuffer() makes
        an array of it."""
        c = _BoCreate(size=size)
        fcntl.ioctl(self._fd, _BO_CREATE, c)
        o = _BoOffset(handle=c.handle)
        fcntl.ioctl(self._fd, _BO_OFFSET, o)
        m = mmap.mmap(self._fd, c.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=o.offset)
        view = memoryview(m)
        self._regions.append((c.handle, ctypes.addressof(ctypes.c_char.from_buffer(view)), c.size, m))
        return view[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.destroy()

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass


class MLOperand:
    def __init__(self, builder, ident, desc=None):
        self._builder, self._id, self._desc = builder, ident, desc

    def _describe(self):
        if self._desc is None:
            self._desc = self._builder._context._job([{"op": "describe", "ids": [self._id]}])[0][0]
        return self._desc

    @property
    def dataType(self):
        return self._describe()["dataType"]

    @property
    def shape(self):
        return list(self._describe()["shape"])

    def __repr__(self):
        return f"<MLOperand {self.dataType} {self.shape}>"


class MLTensor:
    def __init__(self, context, descriptor):
        self._context, self._id = context, context._id()
        self.dataType, self.shape = descriptor["dataType"], list(descriptor["shape"])
        self.readable, self.writable = bool(descriptor.get("readable")), bool(descriptor.get("writable"))
        self._size = context.sizeOf(descriptor)
        # Its write and its read as prepared jobs (_Call), made when first used.
        self._write = self._read = None

    def destroy(self):
        self._write = self._read = None
        self._context._job([{"op": "destroy", "ids": [self._id]}])


class MLGraph:
    def __init__(self, context, ident, info):
        self._context, self._id = context, ident
        #: {name: {"dataType", "shape"}} of the graph's inputs and outputs.
        self.inputs, self.outputs = info["inputs"], info["outputs"]
        #: MLGraph.devices, or None where the browser does not say.
        self.devices = info.get("devices")
        #: The time build() took in the browser, in ms.
        self.buildMs = info.get("buildMs")
        # Its jobs as they were asked for before (_Call), by the names or tensors they were asked with.
        self._calls = {}
        self._sizes = None

    def compute(self, inputs, outputs=None):
        """One inference in one job: the inputs written, a dispatch, the
        outputs read. `outputs` maps names to writable buffers to fill; left
        out, every output comes back as a bytearray. Returns the outputs.
        The job is made once for the names it is called with, and memory
        of MLContext.alloc() that is passed again is not looked at again,
        so an inference in a loop costs little more than its ioctl."""
        if outputs is None:
            if self._sizes is None:
                self._sizes = {name: self._context.sizeOf(d) for name, d in self.outputs.items()}
            outputs = {name: bytearray(n) for name, n in self._sizes.items()}
        key = (tuple(inputs), tuple(outputs))
        call = self._calls.get(key)
        if call is None:
            if len(self._calls) >= _CALLS:
                self._calls.clear()
            n = len(inputs)
            call = self._calls[key] = _Call(self._context, [{"op": "compute", "graph": self._id, "inputs": {name: i for i, name in enumerate(inputs)},
                                                           "outputs": {name: n + i for i, name in enumerate(outputs)}}],
                                            [_READ] * n + [_WRITE] * len(outputs))
        call.run(inputs.values(), outputs.values())
        return outputs

    def destroy(self):
        self._calls = {}
        self._context._job([{"op": "destroy", "ids": [self._id]}])


class MLGraphBuilder:
    """MLGraphBuilder: input(), constant(), build(), and every operation the
    browser has, by its name."""

    def __init__(self, context):
        self._context, self._id, self._built = context, context._id(), False
        context._job([{"op": "builder", "id": self._id}])

    def input(self, name, descriptor):
        ident = self._context._id()
        self._context._job([{"op": "input", "b": self._id, "id": ident, "name": name, "desc": _plain(descriptor)}])
        return MLOperand(self, ident, {"dataType": descriptor["dataType"], "shape": list(descriptor["shape"])})

    def constant(self, descriptor, value=None):
        """constant(descriptor, buffer), constant(dataType, number), or constant(tensor)."""
        ident = self._context._id()
        m = {"op": "constant", "b": self._id, "id": ident}
        if isinstance(descriptor, str):
            self._context._job([{**m, "dataType": descriptor, "value": _plain(value)}])
            return MLOperand(self, ident, {"dataType": descriptor, "shape": []})
        if isinstance(descriptor, MLTensor):
            self._context._job([{**m, "tensor": descriptor._id}])
            return MLOperand(self, ident, {"dataType": descriptor.dataType, "shape": descriptor.shape})
        self._context._job([{**m, "desc": _plain(descriptor), "buf": 0}], [(value, _READ)])
        return MLOperand(self, ident, {"dataType": descriptor["dataType"], "shape": list(descriptor["shape"])})

    def build(self, outputs):
        ident = self._context._id()
        info = self._context._job([{"op": "build", "b": self._id, "id": ident, "outputs": {k: o._id for k, o in outputs.items()}}], room=65536)[0]
        self._built = True
        return MLGraph(self._context, ident, info)

    def __getattr__(self, name):
        if name.startswith("_") or name not in self._context._has:
            raise AttributeError(f"this browser's MLGraphBuilder has no {name}")

        def operation(*args):
            # Its results get the ids from `base` on: how many they are is the browser's to say.
            base = self._context._next + 1
            r = self._context._job([{"op": "call", "b": self._id, "name": name, "args": _plain(args), "base": base}])[0]
            self._context._next += len(r["operands"])
            operands = [MLOperand(self, base + i, d) for i, d in enumerate(r["operands"])]
            return operands if r["list"] else operands[0]

        operation.__name__ = name
        return operation

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(self._context.operations))

    def __del__(self):
        try:
            if not self._built and self._context._fd >= 0:
                self._context._job([{"op": "destroy", "ids": [self._id]}])
        except Exception:
            pass


def _main(argv):
    """python3 -m kwnn: what `kwbox nn info` says, from Python."""
    if not available():
        print("kwnn: no accelerator (the host has no WebNN, or it is off)")
        return 3
    t0 = time.monotonic()
    with ML().createContext() as ctx:
        print(f"device        {ctx.path}")
        print(f"host          {ctx.description}")
        print(f"operations    {len(ctx.operations)}")
        print("data types    " + " ".join(f"{t} ({bits} bits)" for t, bits in ctx._types.items()))
        print(f"context       {(time.monotonic() - t0) * 1000:.1f} ms")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main(sys.argv))
