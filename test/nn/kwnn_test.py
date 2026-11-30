# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
"""The Python binding (nn/py/kwnn.py) on the guest's accelerator, run by
test/nn.test.ts in the base shell on test/nn/py-tree.sh's Python:

    python3 kwnn_test.py

Lines "ok NAME" and "FAIL NAME: why", then "kwnn python: N passed, M
failure(s)"; exit 1 if any failed, 3 without an accelerator. Operations
the context lacks are skipped."""
import array
import gc
import struct
import sys

import kwnn

passed = failed = skipped = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"ok   {name}{': ' + str(detail) if detail else ''}")
    else:
        failed += 1
        print(f"FAIL {name}: {detail}")


def has(ctx, *names):
    global skipped
    missing = [n for n in names if n not in ctx.operations]
    if missing:
        skipped += 1
        print(f"skip (no {missing[0]})")
    return not missing


def floats(data):
    return list(struct.unpack(f"<{len(data) // 4}f", bytes(data)))


def f32(*values):
    return array.array("f", values)


def desc(shape, dataType="float32", **flags):
    return {"dataType": dataType, "shape": list(shape), **flags}


if not kwnn.available():
    print("kwnn python: no accelerator")
    sys.exit(3)

ctx = kwnn.ML().createContext()
check("a context", ctx.description and len(ctx.operations) > 10 and "input" in ctx.opSupportLimits(), f"{ctx.description}, {len(ctx.operations)} operations on {ctx.path}")
check("data type sizes", ctx.sizeOf(desc([2, 3])) == 24 and ctx.sizeOf(desc([5], "uint8")) == 5, ctx._types)

if has(ctx, "add", "mul", "relu"):
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([2, 3]))
    w = b.constant(desc([3]), f32(1, -2, 3))
    y = b.relu(b.add(b.mul(x, w), b.constant("float32", -1), {"label": "bias"}))
    check("operands know their shape", (y.dataType, y.shape) == ("float32", [2, 3]), repr(y))
    g = b.build({"y": y})
    out = g.compute({"x": f32(1, 2, 3, 4, 5, 6)})
    check("a graph by the operations' names", floats(out["y"]) == [0, 0, 8, 3, 0, 17], floats(out["y"]))
    check("what a graph says of itself", g.inputs == {"x": desc([2, 3])} and g.outputs == {"y": desc([2, 3])} and g.buildMs >= 0, (g.inputs, g.outputs, g.devices))
    # Into a buffer of the caller, and from bytes.
    into = bytearray(24)
    g.compute({"x": struct.pack("<6f", 6, 5, 4, 3, 2, 1)}, {"y": into})
    check("compute into the caller's buffer", floats(into) == [5, 0, 11, 2, 0, 2], floats(into))

if has(ctx, "split", "concat"):
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([6]))
    parts = b.split(x, 3)
    check("an operation that gives a list", isinstance(parts, list) and [p.shape for p in parts] == [[2], [2], [2]], parts)
    g = b.build({"y": b.concat(list(reversed(parts)), 0)})
    check("lists of operands as arguments", floats(g.compute({"x": f32(1, 2, 3, 4, 5, 6)})["y"]) == [5, 6, 3, 4, 1, 2])

if has(ctx, "clamp"):
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([3]))
    g = b.build({"y": b.clamp(x, {"minValue": float("-inf"), "maxValue": 2})})
    check("an infinity in an option", floats(g.compute({"x": f32(-1e30, 0, 9)})["y"])[1:] == [0, 2])

if has(ctx, "mul"):
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([3]))
    g = b.build({"y": b.mul(x, b.constant("float32", 2))})
    t0 = ctx.createTensor(desc([3], readable=True, writable=True))
    t1 = ctx.createTensor(desc([3], readable=True, writable=True))
    ctx.writeTensor(t0, f32(1, 2, 3))
    for i in range(4):
        ctx.dispatch(g, {"x": t1 if i & 1 else t0}, {"y": t0 if i & 1 else t1})
    check("tensors: written once, dispatched four times, read once", floats(ctx.readTensor(t0)) == [16, 32, 48])
    out = bytearray(12)
    check("readTensor into a buffer", ctx.readTensor(t1, out) is None and floats(out) == [8, 16, 24], floats(out))
    t0.destroy()
    t1.destroy()

    # The device's memory: the browser reads and fills it in place.
    n = 300000
    mem = ctx.alloc(8 * n)
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([n]))
    g = b.build({"y": b.mul(x, b.constant("float32", 3))})
    src, dst = mem[:4 * n].cast("f"), mem[4 * n:].cast("f")
    for i in range(0, n, 997):
        src[i] = i
    g.compute({"x": mem[:4 * n]}, {"y": mem[4 * n:]})
    check("the device's memory, two slices of it", all(dst[i] == 3 * i for i in range(0, n, 997)) and dst[1] == 0)
    del src, dst

    # An inference again and again is one prepared job: the same answers whatever is passed, the same errors.
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([3]))
    g = b.build({"y": b.mul(x, b.constant("float32", 2)), "z": b.add(x, x)})
    small = ctx.alloc(24)
    din, dout = small[:12], small[12:]
    ok, seen = True, []
    for i in range(6):
        want = [2 * i, 4 * i, 6 * i]
        # A new array and a new bytearray each time, then bytes, then the device's memory (the same views, new data).
        got = floats(g.compute({"x": f32(i, 2 * i, 3 * i)})["y"])
        ok = ok and got == want
        buf = bytearray(12)
        g.compute({"x": f32(i, 2 * i, 3 * i).tobytes()}, {"y": buf})
        ok = ok and floats(buf) == want
        din.cast("f")[0:3] = f32(i, 2 * i, 3 * i)
        g.compute({"x": din}, {"z": dout})
        ok = ok and floats(dout) == want
        seen.append(got)
    check("an inference in a loop, by arrays, bytes and the device's memory", ok and len(g._calls) == 3, seen[-1])
    grown = bytearray(12)
    g.compute({"x": f32(1, 2, 3)}, {"y": grown})
    grown += bytes(4)  # resized: another place, another size
    try:
        g.compute({"x": f32(1, 2, 3)}, {"y": grown})
        check("a buffer that changed between two inferences is looked at again", False, "taken")
    except kwnn.Error as e:
        check("a buffer that changed between two inferences is looked at again", "16" in e.message or "12" in e.message, e)
    out = g.compute({"x": f32(5, 6, 7)})
    check("and the next one goes on", floats(out["y"]) == [10, 12, 14] and floats(out["z"]) == [10, 12, 14], floats(out["y"]))
    try:
        g.compute({"x": f32(1, 2, 3)}, {"nothing": bytearray(12)})
        check("an output the graph does not have", False, "taken")
    except kwnn.Error as e:
        check("an output the graph does not have", "nothing" in e.message, e)
    # More ways to ask than a graph keeps prepared jobs for.
    g2 = None
    b = kwnn.MLGraphBuilder(ctx)
    x = b.input("x", desc([1]))
    g2 = b.build({f"o{i}": b.add(x, b.constant("float32", i)) for i in range(8)})
    names = [f"o{i}" for i in range(8)]
    ok = True
    for mask in range(1, 100):
        outs = {name: bytearray(4) for i, name in enumerate(names) if mask >> i & 1}
        g2.compute({"x": f32(mask)}, outs)
        ok = ok and all(floats(v) == [mask + int(k[1:])] for k, v in outs.items())
    check("an inference asked for in a hundred ways", ok and 0 < len(g2._calls) <= 64, len(g2._calls))
    # A job inside a job: a builder that is garbage (in a cycle, so the collector's) is destroyed by a job of its
    # own when the collector runs, and here that is while another job is being made: when it asks this buffer
    # for its memory (Python 3.12's __buffer__).
    class Collecting:
        def __init__(self, data):
            self.data = data

        def __buffer__(self, flags):
            gc.collect()
            return memoryview(self.data)

    if sys.version_info >= (3, 12):
        ok = True
        for i in range(4):
            gc.disable()
            holder = [kwnn.MLGraphBuilder(ctx)]
            holder.append(holder)
            del holder
            b = kwnn.MLGraphBuilder(ctx)
            y = b.add(b.input("x", desc([3])), b.constant(desc([3]), Collecting(f32(i, 10, 20))))
            gc.enable()
            ok = ok and floats(b.build({"y": y}).compute({"x": f32(1, 2, 3)})["y"]) == [i + 1, 12, 23]
        check("a builder collected in the middle of another job", ok and ctx._nested == 4, f"{ctx._nested} jobs inside jobs")
    else:
        skipped += 1
        print("skip (no __buffer__ before Python 3.12)")
    del din, dout

b = kwnn.MLGraphBuilder(ctx)
x = b.input("x", desc([2, 3]))
try:
    b.noSuchOperation(x)
    check("an operation the browser does not have", False, "taken")
except AttributeError as e:
    check("an operation the browser does not have", "noSuchOperation" in str(e), e)
if has(ctx, "matmul"):
    try:
        b.matmul(x, x)
        check("what the browser refuses, where it was asked", False, "taken")
    except kwnn.Error as e:
        check("what the browser refuses, where it was asked", e.op == "matmul" and e.name.endswith("Error") and "columns" in e.message, e)
    y = b.matmul(x, b.transpose(x))
    check("the builder goes on", y.shape == [2, 2], y)
try:
    b.input("z", desc([1], "float99"))
    check("a data type that is none", False, "taken")
except kwnn.Error as e:
    check("a data type that is none", e.name == "TypeError", e)

ctx.destroy()
try:
    ctx.opSupportLimits()
    ctx.createTensor(desc([1]))
    check("a destroyed context", False, "still works")
except kwnn.Error as e:
    check("a destroyed context", e.name == "InvalidStateError", e)

print(f"kwnn python: {passed} passed, {skipped} skipped, {failed} failure(s)")
sys.exit(1 if failed else 0)
