// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// kwnn's host side (js/core/nn.ts) against FakeMl (nn-fake.ts): the imports
// driven directly on a memory of their own, as the kernel's driver calls
// them (struct kwnn_hjob written here, completions reaped here), with
// NnDevice and NnHost joined as createKernel joins them. No kernel is
// booted; test/nn.test.ts is the end-to-end test with the kernel.
//
//   node --test test/nn-host.test.ts (pnpm test:nn-host; pnpm test:nn runs both)

import { afterEach, test } from "node:test";
import assert from "node:assert/strict";
import {
	NN_BUF_READ, NN_BUF_WRITE, NN_EV_CHANGE, NN_EV_DONE, NN_HBUF_SIZE, NN_HDONE_SIZE, NN_HINFO_SIZE, NN_HJOB_SIZE, NN_HOST_VERSION, NN_HSEG_SIZE, NN_MAX_BUFS,
	NN_MAX_CMD, NN_MAX_REPLY, NN_ST_ATTACHED, NN_STREAM_VERSION, NnDevice, NnHost, type NnOptions,
} from "../js/core/nn.ts";
import { FakeContext, FakeGraphBuilder, FakeMl, fakeNn, type FakeMlOptions } from "../js/core/nn-fake.ts";

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
async function until(what: string, cond: () => boolean, ms = 2000): Promise<void> {
	const end = performance.now() + ms;
	while (!cond()) {
		if (performance.now() > end) throw new Error(`timed out waiting for ${what}`);
		await sleep(1);
	}
}

const ENODEV = 19, EINVAL = 22, EIO = 5, EBUSY = 16;

type Imports = {
	wasm_driver_nn_init(): number;
	wasm_driver_nn_status(): number;
	wasm_driver_nn_info(buf: bigint, max: number): number;
	wasm_driver_nn_open(ctx: number): number;
	wasm_driver_nn_close(ctx: number): void;
	wasm_driver_nn_submit(job: bigint): number;
	wasm_driver_nn_reap(done: bigint, max: number): number;
};

interface Done {
	ctx: number;
	job: number;
	status: number;
	reply: { ok?: unknown[]; error?: { index: number; op: string; name: string; message: string; need?: number } } | null;
}

/** A buffer of a job: bytes the host reads, or room for it to write; `segs` splits it into segments of those lengths. */
interface BufSpec {
	read?: ArrayBufferView;
	write?: number;
	segs?: number[];
}

const hosts: NnHost[] = [];
afterEach(() => {
	for (const h of hosts.splice(0)) h.shutdown();
});

/** The kernel's side of kwnn on a memory of its own. */
function machine(o: { fake?: FakeMlOptions; nn?: NnOptions | null; shared?: boolean; enabled?: boolean } = {}) {
	const memory = new WebAssembly.Memory(o.shared ? { initial: 512, maximum: 512, shared: true } : { initial: 512 });
	const u8 = new Uint8Array(memory.buffer);
	const dv = new DataView(memory.buffer);
	let irqs = 0;
	const logs: string[] = [];
	const fake = fakeNn(o.fake);
	const dev = new NnDevice({ enabled: o.enabled ?? true, memory: () => memory, raise: () => irqs++ });
	const host = new NnHost(o.nn === null ? { ml: undefined } : { ...fake, ...o.nn }, (m) => logs.push(m));
	host.device = dev;
	dev.end = host;
	hosts.push(host);
	const k = dev.imports() as unknown as Imports;
	let heap = 0x1000;
	const alloc = (n: number) => {
		const at = heap;
		heap += (n + 15) & ~15;
		assert.ok(heap < memory.buffer.byteLength, "test heap");
		return at;
	};
	let nextJob = 1;
	const DONE = alloc(64 * NN_HDONE_SIZE);
	const replies = new Map<string, number>();
	const reaped = new Map<string, Done>();
	const dec = new TextDecoder();
	const m = {
		dev, host, k, u8, logs, memory, ml: fake.ml,
		get irqs() { return irqs; },
		alloc,
		/** Read the status as the kernel's interrupt handler does. */
		status: () => k.wasm_driver_nn_status(),
		info() {
			const at = alloc(512);
			const n = k.wasm_driver_nn_info(BigInt(at), 512);
			assert.ok(n > NN_HINFO_SIZE);
			return {
				version: dv.getUint32(at, true), maxCmd: dv.getUint32(at + 4, true), maxBufs: dv.getUint32(at + 8, true), maxReply: dv.getUint32(at + 12, true),
				text: dec.decode(u8.slice(at + NN_HINFO_SIZE, at + n - 1)),
			};
		},
		/** Write a struct kwnn_hjob and submit it: the job and where its buffers lie, or throws with the errno. */
		submit(ctx: number, msgs: unknown, bufs: BufSpec[] = [], opt: { replyMax?: number; id?: number; raw?: string } = {}) {
			const cmd = new TextEncoder().encode(opt.raw ?? JSON.stringify(msgs));
			const cmdAt = alloc(cmd.length);
			u8.set(cmd, cmdAt);
			const bufsAt = alloc(Math.max(1, bufs.length) * NN_HBUF_SIZE);
			const where: Array<Array<[number, number]>> = [];
			bufs.forEach((b, i) => {
				const bytes = b.read ? new Uint8Array(b.read.buffer, b.read.byteOffset, b.read.byteLength) : undefined;
				const size = bytes ? bytes.length : b.write!;
				const lens = b.segs ?? [size];
				const segs: Array<[number, number]> = [];
				let off = 0;
				for (const len of lens) {
					// A gap between segments, so that a host that ran over one would be seen.
					const at = alloc(len + 64) + 32;
					if (bytes) u8.set(bytes.subarray(off, off + len), at);
					else u8.fill(0xa5, at, at + len);
					segs.push([at, len]);
					off += len;
				}
				const segsAt = alloc(Math.max(1, segs.length) * NN_HSEG_SIZE);
				segs.forEach(([at, len], s) => {
					dv.setBigUint64(segsAt + s * NN_HSEG_SIZE, BigInt(at), true);
					dv.setBigUint64(segsAt + s * NN_HSEG_SIZE + 8, BigInt(len), true);
				});
				const h = bufsAt + i * NN_HBUF_SIZE;
				dv.setBigUint64(h, BigInt(segsAt), true);
				dv.setUint32(h + 8, segs.length, true);
				dv.setUint32(h + 12, (b.read ? NN_BUF_READ : 0) | (b.write !== undefined ? NN_BUF_WRITE : 0), true);
				dv.setBigUint64(h + 16, BigInt(size), true);
				where.push(segs);
			});
			const replyMax = opt.replyMax ?? 65536;
			const replyAt = alloc(replyMax);
			const id = opt.id ?? nextJob++;
			const j = alloc(NN_HJOB_SIZE);
			dv.setUint32(j, ctx, true);
			dv.setUint32(j + 4, id, true);
			dv.setBigUint64(j + 8, BigInt(cmdAt), true);
			dv.setUint32(j + 16, cmd.length, true);
			dv.setUint32(j + 20, bufs.length, true);
			dv.setBigUint64(j + 24, BigInt(bufsAt), true);
			dv.setBigUint64(j + 32, BigInt(replyAt), true);
			dv.setUint32(j + 40, replyMax, true);
			dv.setUint32(j + 44, 0, true);
			const r = k.wasm_driver_nn_submit(BigInt(j));
			if (r) throw Object.assign(new Error(`submit: errno ${-r}`), { errno: -r });
			replies.set(`${ctx}:${id}`, replyAt);
			return {
				ctx, id,
				/** A buffer's bytes as they are in the memory now. */
				bytes(i: number): Uint8Array {
					const segs = where[i]!;
					const out = new Uint8Array(segs.reduce((n, s) => n + s[1], 0));
					let off = 0;
					for (const [at, len] of segs) {
						out.set(u8.subarray(at, at + len), off);
						off += len;
					}
					return out;
				},
			};
		},
		/** The kernel's interrupt handler: reap what is done. */
		reap(): number {
			let total = 0;
			for (;;) {
				const n = k.wasm_driver_nn_reap(BigInt(DONE), 64);
				if (!n) return total;
				total += n;
				for (let i = 0; i < n; i++) {
					const at = DONE + i * NN_HDONE_SIZE;
					const ctx = dv.getUint32(at, true), job = dv.getUint32(at + 4, true), len = dv.getUint32(at + 12, true);
					const replyAt = replies.get(`${ctx}:${job}`)!;
					reaped.set(`${ctx}:${job}`, { ctx, job, status: dv.getInt32(at + 8, true), reply: len ? JSON.parse(dec.decode(u8.slice(replyAt, replyAt + len))) : null });
				}
			}
		},
		async done(j: { ctx: number; id: number }): Promise<Done> {
			await until(`job ${j.ctx}:${j.id}`, () => (m.reap(), reaped.has(`${j.ctx}:${j.id}`)));
			return reaped.get(`${j.ctx}:${j.id}`)!;
		},
		/** Submit a job and wait for it: its results, or throws what the reply's error says. */
		async run(ctx: number, msgs: unknown[], bufs: BufSpec[] = [], opt: { replyMax?: number } = {}) {
			const j = m.submit(ctx, msgs, bufs, opt);
			const d = await m.done(j);
			assert.equal(d.status, 0, `job status ${d.status}`);
			if (d.reply?.error) throw Object.assign(new Error(`${d.reply.error.name}: ${d.reply.error.message}`), { reply: d.reply.error });
			return { ok: d.reply?.ok ?? [], bytes: j.bytes };
		},
		/** Probe, open a file and send its "context" message: the reply. */
		async context(ctx = 1, options?: object) {
			if (host.status.state === "probing") await host.probe();
			assert.equal(k.wasm_driver_nn_open(ctx), 0);
			const r = await m.run(ctx, [options ? { op: "context", options } : { op: "context" }]);
			return r.ok[0] as { version: number; limits: Record<string, unknown>; types: Record<string, number>; operations: string[] };
		},
	};
	return m;
}

const f32 = (...v: number[]) => new Float32Array(v);
const asF32 = (b: Uint8Array) => [...new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))];
const $ = (id: number) => ({ $: id });

test("nn: no option, no device", () => {
	const m = machine({ enabled: false });
	assert.equal(m.k.wasm_driver_nn_init(), -ENODEV);
	assert.equal(m.dev.probed, true);
	assert.equal(m.k.wasm_driver_nn_open(1), -ENODEV);
});

test("nn: the probe attaches the device when a context can be made", async () => {
	const m = machine({ nn: { describe: undefined } });
	assert.equal(m.k.wasm_driver_nn_init(), 1);
	assert.equal(m.status(), 0, "nothing before the probe");
	assert.equal(m.host.status.state, "probing");
	assert.equal(m.k.wasm_driver_nn_open(1), -ENODEV, "no file before the probe");
	await m.host.probe();
	assert.equal(m.irqs, 1);
	assert.equal(m.status(), NN_ST_ATTACHED | NN_EV_CHANGE);
	assert.equal(m.status(), NN_ST_ATTACHED, "the event is read once");
	const st = m.host.status;
	assert.equal(st.state, "attached");
	assert.match(st.description!, /^WebNN.*, \d+ operations$/);
	assert.equal(await m.host.ready, st.description);
	const info = m.info();
	assert.deepEqual({ ...info, text: undefined }, { version: NN_HOST_VERSION, maxCmd: NN_MAX_CMD, maxBufs: NN_MAX_BUFS, maxReply: NN_MAX_REPLY, text: undefined });
	assert.equal(info.text, st.description);
	// The probe's context is gone again.
	assert.equal(m.ml.contexts.length, 1);
	await assert.rejects(m.ml.contexts[0]!.createTensor({ dataType: "float32", shape: [1] }), /lost/);
	assert.match(m.logs.join("\n"), /\[host\] nn: a WebNN context can be made/);
});

test("nn: a refused context is no device, and says why", async () => {
	const refuse = Object.assign(new Error("WebNN is disabled due to some unresolvable issues."), { name: "NotSupportedError" });
	const m = machine({ fake: { refuse } });
	m.k.wasm_driver_nn_init();
	await m.host.probe();
	assert.equal(m.status(), NN_EV_CHANGE, "the first word is an event, so the kernel can log why");
	assert.equal(m.host.status.state, "absent");
	assert.equal(m.info().text, "NotSupportedError: WebNN is disabled due to some unresolvable issues.");
	assert.equal(m.k.wasm_driver_nn_open(1), -ENODEV);
	await assert.rejects(m.host.ready, /unresolvable/);
	// A second probe that fails the same way is not another event.
	await m.host.probe();
	assert.equal(m.status(), 0);
});

test("nn: no navigator.ml is no device", async () => {
	const m = machine({ nn: null });
	m.k.wasm_driver_nn_init();
	await m.host.probe();
	assert.equal(m.status(), NN_EV_CHANGE);
	assert.match(m.info().text, /no navigator\.ml/);
	assert.equal(m.k.wasm_driver_nn_open(1), -ENODEV);
});

test("nn: a kernel that can have no device gets none, and no context is made", async () => {
	// (a kernel without the driver, or a machine saved without the accelerator: instance.ts says which)
	const m = machine();
	m.dev.without = "this machine was saved without the accelerator; a boot gives it one";
	let made = 0;
	const create = m.ml.createContext.bind(m.ml);
	m.ml.createContext = (o) => (made++, create(o));
	await m.host.probe();
	assert.deepEqual([m.host.status.state, m.host.status.why, made], ["absent", "this machine was saved without the accelerator; a boot gives it one", 0]);
	await assert.rejects(m.host.ready, /saved without the accelerator/);
	assert.equal(new NnDevice({ enabled: true, driver: false, memory: () => m.memory, raise: () => {} }).without, "this kernel has no kwnn driver");
});

test("nn: the context message says what this context is", async () => {
	const m = machine();
	const c = await m.context(1, { powerPreference: "low-power" });
	assert.equal(c.version, NN_STREAM_VERSION);
	assert.deepEqual(c.types, { float32: 32, int32: 32, uint32: 32, int8: 8, uint8: 8, int64: 64, uint64: 64 });
	// The operations are the builder's own methods, and the limits the context's, as they are.
	const limits = new FakeContext(new FakeMl(), undefined).opSupportLimits();
	assert.deepEqual(c.limits, JSON.parse(JSON.stringify(limits)));
	const notOps = new Set(["preferredInputLayout", "maxTensorByteLength", "input", "constant", "output"]);
	assert.deepEqual(c.operations, Object.keys(limits).filter((k) => !notOps.has(k)).sort());
	assert.ok(c.operations.includes("conv2d") && !c.operations.includes("build") && !c.operations.includes("input"));
	// The options went to createContext() unread.
	assert.deepEqual((m.ml.contexts.at(-1) as FakeContext).options, { powerPreference: "low-power" });
	assert.deepEqual(m.host.contexts.map((x) => [x.ctx, x.options]), [[1, { powerPreference: "low-power" }]]);
	await assert.rejects(m.run(1, [{ op: "context" }]), /StreamError: this file has its context/);
});

test("nn: a graph built by name and computed in one job", async () => {
	const m = machine();
	await m.context();
	// y = relu(x * w + b), with a constant from a buffer, one from a value and a labelled call.
	const r = await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [2, 2] } },
		{ op: "constant", b: 1, id: 3, desc: { dataType: "float32", shape: [2, 2] }, buf: 0 },
		{ op: "constant", b: 1, id: 4, dataType: "float32", value: -10 },
		{ op: "call", b: 1, id: 5, name: "mul", args: [$(2), $(3)] },
		{ op: "call", b: 1, id: 6, name: "add", args: [$(5), $(4), { label: "bias" }] },
		{ op: "call", b: 1, id: 7, name: "relu", args: [$(6)] },
		{ op: "describe", ids: [6, 7] },
		{ op: "build", b: 1, id: 8, outputs: { y: 7 } },
		{ op: "compute", graph: 8, inputs: { x: 1 }, outputs: { y: 2 } },
	], [{ read: f32(1, 2, 3, 4) }, { read: f32(5, 5, 5, 5) }, { write: 16 }]);
	assert.deepEqual(r.ok[0], [{ dataType: "float32", shape: [2, 2] }, { dataType: "float32", shape: [2, 2] }]);
	const built = r.ok[1] as { inputs: unknown; outputs: unknown; devices: string[]; buildMs: number };
	assert.deepEqual(built.inputs, { x: { dataType: "float32", shape: [2, 2] } });
	assert.deepEqual(built.outputs, { y: { dataType: "float32", shape: [2, 2] } });
	assert.deepEqual(built.devices, ["cpu"]);
	assert.deepEqual(asF32(r.bytes(2)), [0, 0, 5, 10]);
	// The builder and its operands are gone, the graph stays.
	await assert.rejects(m.run(1, [{ op: "describe", ids: [7] }]), /StreamError: no operand 7/);
	const again = await m.run(1, [{ op: "compute", graph: 8, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: f32(10, 10, 10, 10) }, { write: 16 }]);
	assert.deepEqual(again.ok, []);
	assert.deepEqual(asF32(again.bytes(1)), [0, 10, 20, 30]);
	const s = m.host.stats;
	assert.deepEqual([s.graphs, s.dispatches, s.constantBytes, s.tensorBytesIn, s.tensorBytesOut], [1, 2, 16, 32, 32]);
	assert.deepEqual(m.host.contexts[0]!.devices, ["cpu"]);
});

test("nn: tensors, written, dispatched and read as WebNN orders them", async () => {
	const m = machine({ fake: { delayMs: 2 } });
	await m.context();
	await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "a", desc: { dataType: "int32", shape: [3] } },
		{ op: "call", b: 1, id: 3, name: "add", args: [$(2), $(2)] },
		{ op: "build", b: 1, id: 4, outputs: { out: 3 } },
		{ op: "tensor", id: 5, desc: { dataType: "int32", shape: [3], writable: true, readable: true } },
		{ op: "tensor", id: 6, desc: { dataType: "int32", shape: [3], readable: true } },
	]);
	// One job: write, dispatch, read, then the same again; each read sees its own dispatch.
	const r = await m.run(1, [
		{ op: "write", tensor: 5, buf: 0 },
		{ op: "dispatch", graph: 4, inputs: { a: 5 }, outputs: { out: 6 } },
		{ op: "read", tensor: 6, buf: 2 },
		{ op: "write", tensor: 5, buf: 1 },
		{ op: "dispatch", graph: 4, inputs: { a: 5 }, outputs: { out: 6 } },
		{ op: "read", tensor: 6, buf: 3 },
		{ op: "read", tensor: 5, buf: 4 },
	], [{ read: new Int32Array([1, 2, 3]) }, { read: new Int32Array([-7, 0, 7]) }, { write: 12 }, { write: 12 }, { write: 12 }]);
	const i32 = (b: Uint8Array) => [...new Int32Array(b.buffer)];
	assert.deepEqual(i32(r.bytes(2)), [2, 4, 6]);
	assert.deepEqual(i32(r.bytes(3)), [-14, 0, 14]);
	assert.deepEqual(i32(r.bytes(4)), [-7, 0, 7]);
	// What the browser refuses comes back as its error, with the message's place.
	await assert.rejects(m.run(1, [{ op: "limits" }, { op: "write", tensor: 6, buf: 0 }], [{ read: new Int32Array(3) }]), (e: { reply: { index: number; op: string; name: string; message: string } }) => {
		assert.deepEqual([e.reply.index, e.reply.op, e.reply.name], [1, "write", "TypeError"]);
		assert.match(e.reply.message, /write access/);
		return true;
	});
	await assert.rejects(m.run(1, [{ op: "read", tensor: 6, buf: 0 }], [{ write: 8 }]), /StreamError: buffer 0 holds 8 bytes, the tensor 12/);
	await assert.rejects(m.run(1, [{ op: "read", tensor: 6, buf: 0 }], [{ read: new Int32Array(3) }]), /not one the job gave to write/);
	await assert.rejects(m.run(1, [{ op: "write", tensor: 5, buf: 0 }], [{ write: 12 }]), /not one the job gave to read/);
	await m.run(1, [{ op: "destroy", ids: [5, 6, 4, 99] }]);
	assert.equal(m.host.contexts[0]!.bytes, 0);
	await assert.rejects(m.run(1, [{ op: "write", tensor: 5, buf: 0 }], [{ read: new Int32Array(3) }]), /no tensor 5/);
});

test("nn: buffers of several segments are gathered and scattered", async () => {
	for (const shared of [false, true]) {
		const m = machine({ shared });
		await m.context();
		const n = 5000;
		const x = new Float32Array(n).map((_v, i) => i);
		const built = await m.run(1, [
			{ op: "builder", id: 1 },
			{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [n] } },
			{ op: "call", b: 1, id: 3, name: "neg", args: [$(2)] },
			{ op: "build", b: 1, id: 4, outputs: { y: 3 } },
		]);
		assert.equal(built.ok.length, 1);
		const before = { ...m.dev.stats };
		const r = await m.run(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: x, segs: [4096, 4096, 8192, 3616] }, { write: n * 4, segs: [96, 4000, 4096, 4096, 7712] }]);
		assert.deepEqual(asF32(r.bytes(1)), [...x].map((v) => -v));
		assert.equal(m.dev.stats.copies - before.copies, 2);
		const one = await m.run(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: x }, { write: n * 4 }]);
		assert.deepEqual(asF32(one.bytes(1)), [...x].map((v) => -v));
		assert.equal(m.dev.stats.views, before.views + 2, "one segment is a view on the guest's memory, to read and as the read's destination");
		assert.equal(m.dev.stats.copies - before.copies, 2);
	}
});

test("nn: jobs of a file run in order, files beside each other", async () => {
	const m = machine({ fake: { delayMs: 3 } });
	await m.context(1);
	await m.context(2);
	const graph = (ctx: number, opName: string) => m.run(ctx, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [2] } },
		{ op: "call", b: 1, id: 3, name: opName, args: [$(2)] },
		{ op: "build", b: 1, id: 4, outputs: { y: 3 } },
	]);
	await graph(1, "neg");
	await graph(2, "abs");
	// Eight jobs at once, none waited for; a later job's builder needs the earlier job's graph gone.
	const jobs = [];
	for (let i = 0; i < 4; i++) {
		jobs.push(m.submit(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: f32(i, -i) }, { write: 8 }]));
		jobs.push(m.submit(2, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: f32(i, -i) }, { write: 8 }]));
	}
	assert.equal(m.dev.inFlight, 8);
	const done = await Promise.all(jobs.map((j) => m.done(j)));
	assert.ok(done.every((d) => d.status === 0 && !d.reply?.error));
	jobs.forEach((j, n) => {
		const i = n >> 1;
		assert.deepEqual(asF32(j.bytes(1)), j.ctx === 1 ? [-i, i] : [i, i]);
	});
	assert.equal(m.dev.inFlight, 0);
	// The same id while a job is in flight is refused; after it, the id is free again.
	const a = m.submit(1, [{ op: "tensor", id: 9, desc: { dataType: "float32", shape: [1] } }], [], { id: 500 });
	assert.throws(() => m.submit(1, [{ op: "limits" }], [], { id: 500 }), { errno: EBUSY });
	await m.done(a);
	await m.done(m.submit(1, [{ op: "limits" }], [], { id: 500 }));
});

test("nn: what the guest gets wrong, and what the browser refuses", async () => {
	const m = machine();
	await m.context();
	const fails = async (msgs: unknown[], index: number, op: string, name: string, message: RegExp, bufs: BufSpec[] = []) => {
		await assert.rejects(m.run(1, [{ op: "builder", id: 1 }, { op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [2, 3] } }, ...msgs], bufs), (e: { reply: { index: number; op: string; name: string; message: string } }) => {
			assert.deepEqual([e.reply.index, e.reply.op, e.reply.name], [index + 2, op, name]);
			assert.match(e.reply.message, message);
			return true;
		});
		await m.run(1, [{ op: "destroy", ids: [1] }]);
	};
	await fails([{ op: "call", b: 1, id: 3, name: "noSuchOperation", args: [$(2)] }], 0, "noSuchOperation", "StreamError", /no operation noSuchOperation/);
	// The methods that are not operations cannot be called by name.
	for (const name of ["build", "input", "constant", "constructor", "__proto__", "toString", "hasOwnProperty"]) await fails([{ op: "call", b: 1, id: 3, name, args: [] }], 0, name, "StreamError", /no operation/);
	await fails([{ op: "frobnicate" }], 0, "frobnicate", "StreamError", /no message frobnicate/);
	await fails([{ op: "call", b: 1, id: 2, name: "relu", args: [$(2)] }], 0, "relu", "StreamError", /id 2 is taken/);
	await fails([{ op: "call", b: 1, id: 3, name: "relu", args: [$(9)] }], 0, "relu", "StreamError", /no operand 9/);
	await fails([{ op: "call", b: 1, id: 0, name: "relu", args: [$(2)] }], 0, "relu", "StreamError", /a bad id 0/);
	await fails([{ op: "call", b: 1, id: 3, name: "split", args: [$(2), 3, { axis: 1 }] }], 0, "split", "StreamError", /gives 3 operands/);
	// The browser's own refusals, with its words (the label first).
	await fails([{ op: "call", b: 1, id: 3, name: "matmul", args: [$(2), $(2), { label: "mm" }] }], 0, "matmul", "TypeError", /^\[mm\] The number of columns \(3\)/);
	await fails([{ op: "call", b: 1, id: 3, name: "cast", args: [$(2), "float16"] }], 0, "cast", "TypeError", /Unsupported data type float16/);
	await fails([{ op: "input", b: 1, id: 3, name: "z", desc: { dataType: "float99", shape: [1] } }], 0, "input", "TypeError", /not a valid enum value/);
	await fails([{ op: "constant", b: 1, id: 3, desc: { dataType: "float32", shape: [3] }, buf: 0 }], 0, "constant", "TypeError", /byte length \(8\) doesn't match/, [{ read: f32(1, 2) }]);
	await fails([{ op: "call", b: 1, id: 3, name: "relu", args: [$(2)] }, { op: "build", b: 1, id: 4, outputs: { y: 2 } }], 1, "build", "TypeError", /not an output operand/);
	assert.ok(m.host.stats.refused.matmul === 1 && m.host.stats.refused.noSuchOperation === 1);
	// Not a job at all.
	const j = m.submit(1, null, [], { raw: "{not json" });
	const d = await m.done(j);
	assert.equal(d.reply?.error?.name, "StreamError");
	assert.match(d.reply!.error!.message, /^not a job/);
	// Operands of one builder are not another's (WebNN's rule, kept by the browser).
	await assert.rejects(m.run(1, [
		{ op: "builder", id: 10 }, { op: "builder", id: 11 },
		{ op: "input", b: 10, id: 12, name: "x", desc: { dataType: "float32", shape: [1] } },
		{ op: "call", b: 11, id: 13, name: "relu", args: [$(12)] },
	]), /another builder/);
});

test("nn: operands by a base id, for a caller that cannot know how many an operation gives", async () => {
	const m = machine();
	await m.context();
	const r = await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [6] } },
		{ op: "call", b: 1, base: 10, name: "split", args: [$(2), [1, 2, 3]] },
		{ op: "call", b: 1, base: 20, name: "neg", args: [$(12)] },
		{ op: "build", b: 1, id: 30, outputs: { a: 10, c: 20 } },
		{ op: "compute", graph: 30, inputs: { x: 0 }, outputs: { a: 1, c: 2 } },
	], [{ read: f32(1, 2, 3, 4, 5, 6) }, { write: 4 }, { write: 12 }]);
	assert.deepEqual(r.ok[0], { list: true, operands: [{ dataType: "float32", shape: [1] }, { dataType: "float32", shape: [2] }, { dataType: "float32", shape: [3] }] });
	assert.deepEqual(r.ok[1], { list: false, operands: [{ dataType: "float32", shape: [3] }] });
	assert.deepEqual([asF32(r.bytes(1)), asF32(r.bytes(2))], [[1], [-4, -5, -6]]);
	// An id of the row that is taken fails the call.
	await assert.rejects(m.run(1, [{ op: "builder", id: 1 }, { op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [6] } }, { op: "input", b: 1, id: 11, name: "y", desc: { dataType: "float32", shape: [1] } }, { op: "call", b: 1, base: 10, name: "split", args: [$(2), 3] }]), /id 11 is taken/);
});

test("nn: numbers JSON cannot carry", async () => {
	const m = machine();
	await m.context();
	const r = await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [4] } },
		{ op: "call", b: 1, id: 3, name: "clamp", args: [$(2), { minValue: { n: "-inf" }, maxValue: 2 }] },
		{ op: "constant", b: 1, id: 4, dataType: "float32", value: { n: "inf" } },
		{ op: "call", b: 1, id: 5, name: "min", args: [$(3), $(4)] },
		{ op: "constant", b: 1, id: 6, dataType: "int64", value: { n: "9007199254740993" } },
		{ op: "describe", ids: [6] },
		{ op: "build", b: 1, id: 7, outputs: { y: 5 } },
		{ op: "compute", graph: 7, inputs: { x: 0 }, outputs: { y: 1 } },
	], [{ read: f32(-1e30, 0, 2.5, 99) }, { write: 16 }]);
	assert.deepEqual(r.ok[0], [{ dataType: "int64", shape: [] }]);
	assert.deepEqual(asF32(r.bytes(1)), [Math.fround(-1e30), 0, 2, 2]);
});

test("nn: a constant sent in parts", async () => {
	const m = machine();
	await m.context();
	const w = new Float32Array(3000).map((_v, i) => i * 0.5);
	const bytes = new Uint8Array(w.buffer);
	await m.run(1, [{ op: "builder", id: 1 }, { op: "data", id: 2, size: bytes.length }, { op: "append", data: 2, buf: 0 }], [{ read: bytes.subarray(0, 5000) }]);
	assert.equal(m.host.contexts[0]!.bytes, bytes.length);
	// Not whole yet.
	await assert.rejects(m.run(1, [{ op: "constant", b: 1, id: 3, desc: { dataType: "float32", shape: [3000] }, data: 2 }]), /data 2 has 5000 of its 12000 bytes/);
	await assert.rejects(m.run(1, [{ op: "append", data: 2, buf: 0 }], [{ read: new Uint8Array(7001) }]), /more than the data's size/);
	const r = await m.run(1, [
		{ op: "append", data: 2, buf: 0 },
		{ op: "constant", b: 1, id: 3, desc: { dataType: "float32", shape: [3000] }, data: 2 },
		{ op: "input", b: 1, id: 4, name: "x", desc: { dataType: "float32", shape: [] } },
		{ op: "call", b: 1, id: 5, name: "mul", args: [$(3), $(4)] },
		{ op: "build", b: 1, id: 6, outputs: { y: 5 } },
		{ op: "compute", graph: 6, inputs: { x: 1 }, outputs: { y: 2 } },
	], [{ read: bytes.subarray(5000) }, { read: f32(2) }, { write: bytes.length }]);
	assert.deepEqual(asF32(r.bytes(2)), [...w].map((v) => v * 2));
	// The data went into the constant: it is counted once, with the graph.
	await assert.rejects(m.run(1, [{ op: "append", data: 2, buf: 0 }], [{ read: new Uint8Array(1) }]), /no data 2/);
	assert.equal(m.host.contexts[0]!.bytes, bytes.length + 4 + bytes.length, "the constant, and the graph's own input and output tensors");
});

test("nn: one file's bytes are limited", async () => {
	const m = machine({ nn: { maxBytes: 1000 } });
	await m.context();
	await m.run(1, [{ op: "tensor", id: 1, desc: { dataType: "float32", shape: [200], readable: true } }]);
	await assert.rejects(m.run(1, [{ op: "tensor", id: 2, desc: { dataType: "float32", shape: [100] } }]), /over the host's limit of 1000 bytes/);
	await assert.rejects(m.run(1, [{ op: "builder", id: 3 }, { op: "constant", b: 3, id: 4, desc: { dataType: "uint8", shape: [201] }, buf: 0 }], [{ read: new Uint8Array(201) }]), /over the host's limit/);
	await m.run(1, [{ op: "destroy", ids: [1] }]);
	await m.run(1, [{ op: "tensor", id: 2, desc: { dataType: "float32", shape: [250] } }]);
	// Another file has its own.
	await m.context(2);
	await m.run(2, [{ op: "tensor", id: 1, desc: { dataType: "float32", shape: [250] } }]);
	// A tensor the browser refuses is not counted.
	await assert.rejects(m.run(2, [{ op: "tensor", id: 2, desc: { dataType: "float32", shape: [0] } }]), /TypeError/);
	assert.equal(m.host.contexts.find((c) => c.ctx === 2)!.bytes, 1000);
	await assert.rejects(m.run(2, [{ op: "tensor", id: 2, desc: { dataType: "float16", shape: [1] } }]), /a data type of unknown size: float16/);
});

test("nn: a reply that does not fit says how much room it needs", async () => {
	const m = machine();
	await m.context();
	const j = m.submit(1, [{ op: "limits" }], [], { replyMax: 256 });
	const d = await m.done(j);
	assert.equal(d.status, 0);
	assert.equal(d.reply?.error?.name, "ReplyTooLarge");
	const need = d.reply!.error!.need!;
	assert.ok(need > 256);
	const r = await m.run(1, [{ op: "limits" }], [], { replyMax: need });
	assert.equal((r.ok[0] as { preferredInputLayout: string }).preferredInputLayout, "nhwc");
});

test("nn: a closed file's jobs end, each once, and only when nothing writes their buffers", async () => {
	const m = machine({ fake: { delayMs: 5 } });
	await m.context();
	await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [2] } },
		{ op: "call", b: 1, id: 3, name: "neg", args: [$(2)] },
		{ op: "build", b: 1, id: 4, outputs: { y: 3 } },
	]);
	// (the graph's own tensors are made at its first compute: after it, a compute's read goes out during the submit)
	await m.run(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: f32(0, 0) }, { write: 8 }]);
	const fake = m.ml.contexts.at(-1) as FakeContext, reads = fake.stats.reads;
	// One job whose read the browser is writing into the guest's memory itself, one read through a spare buffer, one that waits.
	const direct = m.submit(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: f32(1, 2) }, { write: 8 }]);
	const spare = m.submit(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: f32(3, 4) }, { write: 8, segs: [4, 4] }]);
	const queued = m.submit(1, [{ op: "tensor", id: 9, desc: { dataType: "float32", shape: [1] } }, { op: "limits" }]);
	assert.equal(m.dev.inFlight, 3);
	m.k.wasm_driver_nn_close(1);
	// The kernel still holds the first one's pages: it is not handed back while its read is out.
	assert.equal(m.dev.inFlight, 1);
	assert.deepEqual([(await m.done(spare)).status, (await m.done(queued)).status], [-125, -125]);
	assert.equal((await m.done(direct)).status, -125);
	assert.equal(m.dev.inFlight, 0);
	assert.equal(m.dev.stats.aborted, 3);
	assert.equal(m.dev.stats.completed, m.dev.stats.submitted);
	assert.equal(fake.stats.reads - reads, 2, "both reads had been asked of the browser");
	await sleep(30);
	assert.equal(m.reap(), 0, "each job was reaped once");
	// (the context was destroyed with the file, so its reads were rejected and wrote nothing)
	assert.ok(direct.bytes(1).every((b) => b === 0xa5) && spare.bytes(1).every((b) => b === 0xa5), "the buffers are as they were");
	assert.deepEqual(m.host.contexts, []);
	assert.throws(() => m.submit(1, [{ op: "limits" }]), { errno: ENODEV });
	// The id is free for the next file.
	assert.equal(m.k.wasm_driver_nn_open(1), 0);
	await m.run(1, [{ op: "context" }]);
	await assert.rejects(m.run(1, [{ op: "compute", graph: 4, inputs: {}, outputs: {} }]), /no graph 4/);
});

test("nn: a tensor read goes straight into the guest's memory, or through a spare buffer", async () => {
	const m = machine({ fake: { delayMs: 2 } });
	await m.context();
	const n = 3000;
	await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "uint8", shape: [n] } },
		{ op: "call", b: 1, id: 3, name: "identity", args: [$(2)] },
		{ op: "build", b: 1, id: 4, outputs: { y: 3 } },
	]);
	const x = new Uint8Array(n).map((_v, i) => i * 7);
	await m.run(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: x }, { write: n }]);
	const before = { ...m.dev.stats };
	// Six jobs at once, their reads out together: each lands in its own buffer.
	const jobs = [];
	for (let i = 0; i < 6; i++) jobs.push(m.submit(1, [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }], [{ read: x.map((v) => v + i) }, { write: n, segs: i & 1 ? [1000, 2000] : undefined }]));
	assert.equal(jobs.filter((j) => m.dev.inFlight && j).length, 6);
	for (const [i, j] of jobs.entries()) {
		assert.equal((await m.done(j)).status, 0);
		assert.deepEqual(j.bytes(1), x.map((v) => v + i));
	}
	// Three reads were the browser's own writes into the guest's memory (with the six inputs: nine views), three were scattered.
	assert.deepEqual([m.dev.stats.views - before.views, m.dev.stats.copies - before.copies], [9, 3]);
	assert.equal(m.host.stats.tensorBytesOut, 7 * n);
	// A read that fails is the job's error, and the job ends once.
	const bad = m.submit(1, [{ op: "tensor", id: 7, desc: { dataType: "uint8", shape: [n] } }, { op: "read", tensor: 7, buf: 0 }], [{ write: n }]);
	const d = await m.done(bad);
	assert.deepEqual([d.status, d.reply?.error?.op, d.reply?.error?.name], [0, "read", "TypeError"]);
	assert.equal(m.dev.inFlight, 0);
});

test("nn: an inference that comes again runs the quick way, with the same answers and the same errors", async () => {
	const m = machine();
	await m.context();
	// Two graphs, as a program that cuts its work in two: y = x + x and z = x * x.
	for (const [base, name, out] of [[1, "add", "y"], [5, "mul", "z"]] as const) {
		await m.run(1, [
			{ op: "builder", id: base },
			{ op: "input", b: base, id: base + 1, name: "x", desc: { dataType: "float32", shape: [2] } },
			{ op: "call", b: base, id: base + 2, name, args: [$(base + 1), $(base + 1)] },
			{ op: "build", b: base, id: base + 3, outputs: { [out]: base + 2 } },
		]);
	}
	const both = [{ op: "compute", graph: 4, inputs: { x: 0 }, outputs: { y: 1 } }, { op: "compute", graph: 8, inputs: { x: 2 }, outputs: { z: 3 } }];
	const bufs = (i: number, n = 2) => [{ read: f32(i, -i) }, { write: 8 }, { read: new Float32Array(n).fill(i) }, { write: 8 }];
	// The first time the graphs' tensors are made (the general way); from then on the same bytes come again.
	for (let i = 1; i <= 4; i++) {
		const before = { ...m.host.stats };
		const r = await m.run(1, both, bufs(i));
		assert.deepEqual([asF32(r.bytes(1)), asF32(r.bytes(3))], [[2 * i, -2 * i], [i * i, i * i]], `run ${i}`);
		assert.deepEqual([m.host.stats.messages - before.messages, m.host.stats.dispatches - before.dispatches, m.host.stats.tensorBytesIn - before.tensorBytesIn, m.host.stats.tensorBytesOut - before.tensorBytesOut], [2, 2, 16, 16]);
	}
	// What is not the plain case is the general way's, in its words: a buffer of another size, one in pieces.
	await assert.rejects(m.run(1, both, bufs(1, 3)), /input x takes 8 bytes, the buffer has 12/);
	const pieces = await m.run(1, both, [{ read: f32(3, 4), segs: [4, 4] }, { write: 8, segs: [3, 5] }, { read: f32(5, 6) }, { write: 8 }]);
	assert.deepEqual([asF32(pieces.bytes(1)), asF32(pieces.bytes(3))], [[6, 8], [25, 36]]);
	// A call of the browser's that throws, and a read that fails: the job's error, once the reads asked for have settled.
	const ctx = (m.ml as FakeMl).contexts.at(-1)!;
	const dispatch = ctx.dispatch, readTensor = ctx.readTensor;
	let calls = 0;
	ctx.dispatch = function (this: unknown, ...a: Parameters<typeof dispatch>) {
		if (++calls === 2) throw new TypeError("the second dispatch is refused");
		return dispatch.apply(this as never, a);
	};
	const failed = m.host.stats.failed, refused = m.host.stats.refused.compute ?? 0;
	let d = await m.done(m.submit(1, both, bufs(7)));
	assert.deepEqual([d.status, d.reply?.error], [0, { index: 1, op: "compute", name: "TypeError", message: "the second dispatch is refused" }]);
	assert.deepEqual([m.host.stats.failed - failed, m.host.stats.refused.compute! - refused, m.dev.inFlight], [1, 1, 0]);
	ctx.dispatch = dispatch;
	calls = 0;
	ctx.readTensor = function (this: unknown, ...a: Parameters<typeof readTensor>) {
		return ++calls === 1 ? Promise.reject(new RangeError("this read fails")) : readTensor.apply(this as never, a);
	};
	d = await m.done(m.submit(1, both, bufs(8)));
	assert.deepEqual([d.status, d.reply?.error, m.dev.inFlight], [0, { index: -1, op: "read", name: "RangeError", message: "this read fails" }, 0]);
	ctx.readTensor = readTensor;
	// And on: the next one is whole again; a graph that is gone is said by the general way.
	const again = await m.run(1, both, bufs(9));
	assert.deepEqual([asF32(again.bytes(1)), asF32(again.bytes(3))], [[18, -18], [81, 81]]);
	await m.run(1, [{ op: "destroy", ids: [8] }]);
	d = await m.done(m.submit(1, both, bufs(2)));
	assert.deepEqual([d.reply?.error?.index, d.reply?.error?.op, /no graph 8/.test(d.reply?.error?.message ?? "")], [1, "compute", true]);
	assert.equal(m.dev.inFlight, 0);
});

test("nn: a lost context fails its file and the device is probed again", async () => {
	const m = machine();
	await m.context();
	m.status();
	const ctx = m.ml.contexts.at(-1) as FakeContext;
	ctx.lose("the GPU process went away");
	await until("the loss", () => m.host.stats.losses === 1);
	assert.equal(m.host.contexts[0]!.lost, "the GPU process went away");
	assert.throws(() => m.submit(1, [{ op: "limits" }]), { errno: EIO });
	// The probe still succeeds: the device stays, a new file works.
	await until("the probe", () => m.ml.contexts.length === 3);
	assert.equal(m.status() & NN_EV_CHANGE, 0);
	await m.context(2);
	// A browser that can make no context any more: the device goes, with what was in flight.
	m.ml.refuse = Object.assign(new Error("WebNN is unavailable"), { name: "NotSupportedError" });
	const j = m.submit(2, [{ op: "builder", id: 1 }, { op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [1] } }, { op: "call", b: 1, id: 3, name: "relu", args: [$(2)] }, { op: "build", b: 1, id: 4, outputs: { y: 3 } }]);
	(m.ml.contexts.at(-1) as FakeContext).lose("gone");
	await until("the detach", () => !m.dev.attached);
	assert.equal(m.status(), NN_EV_CHANGE | NN_EV_DONE);
	const d = await m.done(j);
	assert.equal(d.status, -ENODEV);
	assert.equal(m.host.status.state, "absent");
	assert.equal(m.k.wasm_driver_nn_open(3), -ENODEV);
	// And back.
	m.ml.refuse = undefined;
	await m.host.probe();
	assert.equal(m.status(), NN_ST_ATTACHED | NN_EV_CHANGE);
	assert.equal(m.host.status.state, "attached");
});

test("nn: the kernel's limits are kept", async () => {
	const m = machine();
	await m.context();
	assert.throws(() => m.submit(1, [{ op: "limits" }], [], { replyMax: NN_MAX_REPLY + 1 }), { errno: EINVAL });
	assert.throws(() => m.submit(9, [{ op: "limits" }]), { errno: ENODEV });
	// A buffer whose segments are shorter than its size.
	const j = m.alloc(NN_HJOB_SIZE), b = m.alloc(NN_HBUF_SIZE), s = m.alloc(NN_HSEG_SIZE);
	const dv = new DataView(m.memory.buffer);
	dv.setBigUint64(s, 0x2000n, true);
	dv.setBigUint64(s + 8, 16n, true);
	dv.setBigUint64(b, BigInt(s), true);
	dv.setUint32(b + 8, 1, true);
	dv.setUint32(b + 12, NN_BUF_READ, true);
	dv.setBigUint64(b + 16, 32n, true);
	dv.setUint32(j, 1, true);
	dv.setUint32(j + 4, 77, true);
	dv.setUint32(j + 20, 1, true);
	dv.setBigUint64(j + 24, BigInt(b), true);
	assert.equal(m.k.wasm_driver_nn_submit(BigInt(j)), -EINVAL);
	assert.equal(m.dev.inFlight, 0);
});

test("nn: a restored kernel takes the host's state", async () => {
	const m = machine();
	await m.host.probe();
	m.status();
	const saved = m.dev.saveState();
	assert.deepEqual(saved, { attached: true });
	const n = m.irqs;
	m.dev.restoreState(saved);
	assert.equal(m.irqs, n + 1);
	assert.equal(m.status(), NN_ST_ATTACHED | NN_EV_CHANGE);
});

// The demo's graph (.agents/nn.md, The demo): a separable Gaussian blur of
// RGBA bytes, against the same blur in plain JavaScript.
function gaussian(sigma: number): Float32Array {
	const r = Math.ceil(3 * sigma), k = new Float32Array(2 * r + 1);
	let sum = 0;
	for (let i = -r; i <= r; i++) sum += k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma));
	return k.map((v) => v / sum);
}

function blurReference(src: Uint8Array, w: number, h: number, kernel: Float32Array): Uint8Array {
	const r = (kernel.length - 1) / 2;
	const reflect = (i: number, n: number) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
	const tmp = new Float32Array(w * h * 4), out = new Uint8Array(w * h * 4);
	for (let y = 0; y < h; y++)
		for (let x = 0; x < w; x++)
			for (let c = 0; c < 4; c++) {
				let acc = 0;
				for (let i = -r; i <= r; i++) acc += src[(y * w + reflect(x + i, w)) * 4 + c]! * kernel[i + r]!;
				tmp[(y * w + x) * 4 + c] = Math.fround(acc);
			}
	for (let y = 0; y < h; y++)
		for (let x = 0; x < w; x++)
			for (let c = 0; c < 4; c++) {
				let acc = 0;
				for (let i = -r; i <= r; i++) acc += tmp[(reflect(y + i, h) * w + x) * 4 + c]! * kernel[i + r]!;
				const v = Math.min(255, Math.max(0, Math.fround(acc)));
				const n = Math.round(v);
				out[(y * w + x) * 4 + c] = Math.abs(v % 1) === 0.5 && n % 2 ? n - 1 : n;
			}
	return out;
}

test("nn: the demo's blur graph", async () => {
	const m = machine();
	await m.context();
	const w = 24, h = 16, k = gaussian(1.5), r = (k.length - 1) / 2;
	const src = new Uint8Array(w * h * 4).map((_v, i) => (i * 2654435761) >>> 24);
	// Depthwise filters in ohwi, one copy of the kernel per channel.
	const fx = new Float32Array(4 * k.length), fy = new Float32Array(4 * k.length);
	for (let c = 0; c < 4; c++) fx.set(k, c * k.length), fy.set(k, c * k.length);
	const res = await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "image", desc: { dataType: "uint8", shape: [1, h, w, 4] } },
		{ op: "call", b: 1, id: 3, name: "cast", args: [$(2), "float32"] },
		{ op: "call", b: 1, id: 4, name: "pad", args: [$(3), [0, r, r, 0], [0, r, r, 0], { mode: "reflection" }] },
		{ op: "constant", b: 1, id: 5, desc: { dataType: "float32", shape: [4, 1, k.length, 1] }, buf: 0 },
		{ op: "constant", b: 1, id: 6, desc: { dataType: "float32", shape: [4, k.length, 1, 1] }, buf: 1 },
		{ op: "call", b: 1, id: 7, name: "conv2d", args: [$(4), $(5), { inputLayout: "nhwc", filterLayout: "ohwi", groups: 4 }] },
		{ op: "call", b: 1, id: 8, name: "conv2d", args: [$(7), $(6), { inputLayout: "nhwc", filterLayout: "ohwi", groups: 4 }] },
		{ op: "call", b: 1, id: 9, name: "clamp", args: [$(8), { minValue: 0, maxValue: 255 }] },
		{ op: "call", b: 1, id: 10, name: "roundEven", args: [$(9)] },
		{ op: "call", b: 1, id: 11, name: "cast", args: [$(10), "uint8"] },
		{ op: "describe", ids: [4, 7, 8] },
		{ op: "build", b: 1, id: 12, outputs: { blurred: 11 } },
		{ op: "compute", graph: 12, inputs: { image: 2 }, outputs: { blurred: 3 } },
	], [{ read: fx }, { read: fy }, { read: src }, { write: src.length }]);
	assert.deepEqual((res.ok[0] as Array<{ shape: number[] }>).map((d) => d.shape), [[1, h + 2 * r, w + 2 * r, 4], [1, h + 2 * r, w, 4], [1, h, w, 4]]);
	const want = blurReference(src, w, h, k), got = res.bytes(3);
	let worst = 0;
	for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(want[i]! - got[i]!));
	assert.ok(worst <= 1, `off by ${worst}`);
});

test("nn: the stand-in's reverse and quantize operations, and its quick depthwise convolution", async () => {
	const m = machine();
	await m.context();
	const f32 = (...v: number[]) => new Float32Array(v);
	const res = await m.run(1, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [1, 2, 3, 1] } },
		{ op: "call", b: 1, id: 3, name: "reverse", args: [$(2), { axes: [2] }] },
		{ op: "constant", b: 1, id: 4, desc: { dataType: "float32", shape: [1, 1, 1, 1] }, buf: 0 },
		{ op: "constant", b: 1, id: 5, desc: { dataType: "uint8", shape: [1, 1, 1, 1] }, buf: 1 },
		// 2.5 and 3.5 round to the even neighbour, 300 saturates, -4 does too
		{ op: "call", b: 1, id: 6, name: "quantizeLinear", args: [$(3), $(4), $(5)] },
		{ op: "call", b: 1, id: 7, name: "dequantizeLinear", args: [$(6), $(4), $(5)] },
		{ op: "build", b: 1, id: 8, outputs: { q: 6, back: 7, turned: 3 } },
		{ op: "compute", graph: 8, inputs: { x: 2 }, outputs: { q: 3, back: 4, turned: 5 } },
	], [{ read: f32(1) }, { read: new Uint8Array([0]) }, { read: f32(2.5, 300, -4, 3.5, 7.4, 0) }, { write: 6 }, { write: 24 }, { write: 24 }]);
	assert.deepEqual(asF32(res.bytes(5)), [-4, 300, 2.5, 0, 7.400000095367432, 3.5]);
	assert.deepEqual([...res.bytes(3)], [0, 255, 2, 0, 7, 4]);
	assert.deepEqual(asF32(res.bytes(4)), [0, 255, 2, 0, 7, 4]);
	// scale and zeroPoint of another rank are refused, as Chromium refuses them
	await assert.rejects(m.run(1, [
		{ op: "builder", id: 20 },
		{ op: "input", b: 20, id: 21, name: "x", desc: { dataType: "float32", shape: [1, 2] } },
		{ op: "constant", b: 20, id: 22, desc: { dataType: "float32", shape: [1] }, buf: 0 },
		{ op: "constant", b: 20, id: 23, desc: { dataType: "uint8", shape: [1] }, buf: 1 },
		{ op: "call", b: 20, id: 24, name: "quantizeLinear", args: [$(21), $(22), $(23)] },
	], [{ read: f32(1) }, { read: new Uint8Array([0]) }]), /rank of scale/);
	// A depthwise convolution with a bias, as the loop nest and as the quick path (one filter a channel, no padding) compute it.
	const conv = async (ctx: number, padding: number[]) => (await m.run(ctx, [
		{ op: "builder", id: 1 },
		{ op: "input", b: 1, id: 2, name: "x", desc: { dataType: "float32", shape: [1, 3, 4, 2] } },
		{ op: "constant", b: 1, id: 3, desc: { dataType: "float32", shape: [2, 2, 2, 1] }, buf: 0 },
		{ op: "constant", b: 1, id: 4, desc: { dataType: "float32", shape: [2] }, buf: 1 },
		{ op: "call", b: 1, id: 5, name: "conv2d", args: [$(2), $(3), { inputLayout: "nhwc", filterLayout: "ohwi", groups: 2, bias: $(4), padding }] },
		{ op: "call", b: 1, id: 6, name: "slice", args: [$(5), [0, padding[0]!, padding[2]!, 0], [1, 2, 3, 2]] },
		{ op: "build", b: 1, id: 7, outputs: { y: 6 } },
		{ op: "compute", graph: 7, inputs: { x: 2 }, outputs: { y: 3 } },
	], [{ read: f32(1, 2, 3, 4, 0.5, -1, 2, 0.25) }, { read: f32(10, -10) }, { read: Float32Array.from({ length: 24 }, (_v, i) => (i * 7) % 11) }, { write: 48 }])).bytes(3);
	await m.context(2);
	assert.deepEqual(asF32(await conv(1, [0, 0, 0, 0])), asF32(await conv(2, [1, 1, 1, 1])));
});

test("nn: FakeGraphBuilder is what operationsOf() expects of a builder", () => {
	// Every operation in the limits is an own method of the prototype, and the other way round.
	const limits = new FakeContext(new FakeMl(), undefined).opSupportLimits();
	const methods = Object.getOwnPropertyNames(FakeGraphBuilder.prototype).filter((k) => !["constructor", "build", "input", "constant"].includes(k));
	const notOps = new Set(["preferredInputLayout", "maxTensorByteLength", "input", "constant", "output"]);
	assert.deepEqual(methods.sort(), Object.keys(limits).filter((k) => !notOps.has(k)).sort());
});
