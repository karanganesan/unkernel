#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// What WebNN (navigator.ml) offers in a headless Chrome on this host: the
// source of the numbers under "Measured" in .agents/nn.md. No guest and no
// SDK: Node serves one page, starts Chrome with the WebNN feature on, and
// the page asks navigator.ml and posts what it found.
//
//   node test/nn/probe.mjs [--browser BIN] [--flags "FLAG ..."] [--no-feature]
//        [--json FILE] [--limits FILE] [--skip big,limit,conv]
//
// It prints: where navigator.ml exists (page, dedicated worker), which
// device each context option gives (MLGraph.devices), opSupportLimits() in
// short (--limits FILE writes all of it), what a host can ask instead of
// keeping a table (each data type's size; the builder's operations, called
// by name with arguments from JSON), what the builder refuses, what a
// constant costs and how large one may be (bisected; `limit`), a graph
// with 1 GiB of constants (`big`), the round trip of a dispatch with small
// and large tensors, a convolution stack's rate (`conv`), the order of
// dispatches, tensors shared by two graphs, views on shared memory, and
// what destroy() leaves. --no-feature starts Chrome without
// --enable-features=WebMachineLearningNeuralNetwork (is WebNN on by default
// in this build?); --flags "--incognito" opens the page in an Incognito
// window, where one constant has a size limit. Exit 0 with WebNN, 2
// without, 1 when the page failed.
//
// The browser: BIN, $CHROME, else the newest Playwright Chromium (under
// $PLAYWRIGHT_BROWSERS_PATH or ~/.cache/ms-playwright). It is started with
// --enable-unsafe-swiftshader: WebNN's contexts are made through the GPU
// process even when they compute on the CPU, and a headless Chrome from 159
// on starts none with software GL unless told (.agents/nn.md, WebNN).
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { homedir, tmpdir, cpus } from "node:os";
import { join } from "node:path";

const args = process.argv.slice(2);
const opt = (name, dflt) => {
	const i = args.indexOf(name);
	return i >= 0 ? args[i + 1] : dflt;
};
const skip = new Set((opt("--skip", "") || "").split(",").filter(Boolean));

function findChrome() {
	const given = opt("--browser", process.env.CHROME);
	if (given) return given;
	for (const base of [process.env.PLAYWRIGHT_BROWSERS_PATH, join(homedir(), ".cache/ms-playwright")]) {
		if (!base || !existsSync(base)) continue;
		const dirs = readdirSync(base).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.slice(9)) - Number(a.slice(9)));
		for (const d of dirs) {
			const p = join(base, d, "chrome-linux64/chrome");
			if (existsSync(p)) return p;
		}
	}
	throw new Error("no Chrome found (--browser BIN or $CHROME)");
}

// The page's side: runs in Chrome, serialised into the page below.
async function probe(cfg) {
	const post = (path, body) => fetch(path, { method: "POST", body: JSON.stringify(body) });
	const r = { ua: navigator.userAgent, secure: isSecureContext, isolated: crossOriginIsolated, ml: typeof navigator.ml === "object" };
	const ms = (t) => +(performance.now() - t).toFixed(1);
	const why = (e) => `${e.name}: ${e.message}`;
	const err = async (f) => {
		try {
			const v = await f();
			return v === undefined ? "ok" : v;
		} catch (e) {
			return why(e);
		}
	};
	const names = (o) => Object.getOwnPropertyNames(o).filter((k) => k !== "constructor");
	const f32 = (shape, flags) => ({ dataType: "float32", shape, ...flags });
	try {
		r.worker = await new Promise((res) => {
			const w = new Worker("/worker.js");
			w.onmessage = (e) => res(e.data);
			w.onerror = (e) => res(`error: ${e.message}`);
		});
		if (!r.ml) return post("/done", r);
		r.interfaces = {
			MLContext: names(MLContext.prototype),
			MLGraphBuilder: names(MLGraphBuilder.prototype).length,
			MLGraph: names(MLGraph.prototype),
			MLTensor: names(MLTensor.prototype),
		};

		// Which device each option gives.
		r.devices = {};
		for (const [name, o] of [["default", undefined], ["low-power", { powerPreference: "low-power" }], ["high-performance", { powerPreference: "high-performance" }], ["deviceType gpu", { deviceType: "gpu" }], ["deviceType npu", { deviceType: "npu" }]]) {
			r.devices[name] = await err(async () => {
				const c = await navigator.ml.createContext(o);
				const b = new MLGraphBuilder(c);
				const x = b.input("x", f32([4]));
				const g = await b.build({ y: b.add(x, x) });
				const d = g.devices ? g.devices.join(",") : "(no MLGraph.devices)";
				c.destroy();
				return d;
			});
		}

		const ctx = await navigator.ml.createContext();
		const B = () => new MLGraphBuilder(ctx);
		const lim = ctx.opSupportLimits();
		r.limits = lim;

		// What a host needs no table for. A data type's size: a tensor of 16 elements read back.
		r.sizes = {};
		for (const t of lim.input?.dataTypes ?? []) {
			r.sizes[t] = await err(async () => {
				const tensor = await ctx.createTensor({ dataType: t, shape: [16], readable: true });
				const n = (await ctx.readTensor(tensor)).byteLength;
				tensor.destroy();
				return `${(n * 8) / 16} bits`;
			});
		}
		// The operations: the builder's own methods, called by name with arguments decoded from JSON
		// ({"$": id} an operand, {"n": "inf" | "-inf" | "nan" | digits} a number JSON cannot carry).
		const methods = names(MLGraphBuilder.prototype).filter((k) => typeof MLGraphBuilder.prototype[k] === "function" && !["build", "input", "constant"].includes(k));
		r.byName = { "builder methods that are operations": methods.length, "of them in opSupportLimits()": methods.filter((m) => m in lim).length };
		const job = async (messages, feeds, reads) => {
			const b = B();
			const ops = new Map();
			const dec = (v) => {
				if (Array.isArray(v)) return v.map(dec);
				if (v && typeof v === "object") {
					if ("$" in v) return ops.get(v.$) ?? (() => { throw new Error(`no operand ${v.$}`); })();
					if ("n" in v) return v.n === "inf" ? Infinity : v.n === "-inf" ? -Infinity : v.n === "nan" ? NaN : BigInt(v.n);
					return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, dec(x)]));
				}
				return v;
			};
			let graph;
			for (const m of messages) {
				if (m.op === "input") ops.set(m.id, b.input(m.name, m.desc));
				else if (m.op === "constant") ops.set(m.id, "value" in m ? b.constant(m.dataType, dec(m.value)) : b.constant(m.desc, new Uint8Array(new Float32Array(m.data).buffer)));
				else if (m.op === "build") graph = await b.build(Object.fromEntries(Object.entries(m.outputs).map(([k, id]) => [k, ops.get(id)])));
				else {
					if (!methods.includes(m.op)) throw new Error(`no builder method ${m.op}`);
					const res = b[m.op](...dec(m.args));
					if (Array.isArray(res)) res.forEach((o, i) => ops.set(m.ids[i], o));
					else ops.set(m.id, res);
				}
			}
			const ins = {}, outs = {};
			for (const [name, { desc, data }] of Object.entries(feeds)) {
				ins[name] = await ctx.createTensor({ ...desc, writable: true });
				ctx.writeTensor(ins[name], new Uint8Array(new Float32Array(data).buffer));
			}
			for (const [name, desc] of Object.entries(reads)) outs[name] = await ctx.createTensor({ ...desc, readable: true });
			ctx.dispatch(graph, ins, outs);
			const res = {};
			for (const name of Object.keys(reads)) res[name] = [...new Float32Array(await ctx.readTensor(outs[name]))];
			return res;
		};
		r.byName["conv2d with a bias operand in its options, clamp to Infinity, split, concat of a list, a number constant, mul"] = await err(async () => {
			// what would cross the link: text
			const messages = JSON.parse(JSON.stringify([
				{ op: "input", id: 1, name: "x", desc: f32([1, 2, 2, 1]) },
				{ op: "constant", id: 2, desc: f32([1, 1, 1, 1]), data: [2] },
				{ op: "constant", id: 3, desc: f32([1]), data: [1] },
				{ op: "conv2d", args: [{ $: 1 }, { $: 2 }, { inputLayout: "nhwc", filterLayout: "ohwi", bias: { $: 3 } }], id: 4 },
				{ op: "clamp", args: [{ $: 4 }, { minValue: 0, maxValue: { n: "inf" } }], id: 5 },
				{ op: "split", args: [{ $: 5 }, 2, { axis: 1 }], ids: [6, 7] },
				{ op: "concat", args: [[{ $: 7 }, { $: 6 }], 1], id: 8 },
				{ op: "constant", id: 9, dataType: "float32", value: 0.5 },
				{ op: "mul", args: [{ $: 8 }, { $: 9 }], id: 10 },
				{ op: "build", outputs: { y: 10 } },
			]));
			const got = (await job(messages, { x: { desc: f32([1, 2, 2, 1]), data: [1, 2, 3, 4] } }, { y: f32([1, 2, 2, 1]) })).y.join();
			return got === "3.5,4.5,1.5,2.5" ? "ok" : `wrong: ${got}`;
		});
		r.byName["a name that is not an operation (constructor)"] = await err(async () => {
			await job([{ op: "constructor", args: [], id: 1 }], {}, {});
		});

		// What the builder refuses, and how.
		r.refused = {
			"a null dimension": await err(() => B().input("x", f32([null, 3]))),
			"a zero dimension": await err(() => B().input("x", f32([0, 3]))),
			"rank 9": await err(() => B().input("x", f32([1, 1, 1, 1, 1, 1, 1, 1, 1]))),
			float64: await err(() => B().input("x", { dataType: "float64", shape: [1] })),
			"int64 into averagePool2d, labelled": await err(() => {
				const b = B();
				b.averagePool2d(b.input("x", { dataType: "int64", shape: [1, 3, 3, 1] }), { label: "node_42/pool" });
			}),
			"a second use of a builder": await err(async () => {
				const b = B();
				const x = b.input("x", f32([1]));
				await b.build({ y: b.relu(x) });
				b.input("z", f32([1]));
			}),
			"another builder's operand": await err(() => B().relu(B().input("x", f32([2])))),
			"an input as an output": await err(async () => {
				const b = B();
				await b.build({ y: b.input("x", f32([2])) });
			}),
			"a 4 GiB tensor": await err(() => ctx.createTensor(f32([1 << 30], { readable: true }))),
			"createConstantTensor": await err(async () => {
				await ctx.createConstantTensor(f32([4]), new Float32Array(4));
			}),
		};
		r.accepted = {
			"an option the dictionary does not have": await err(() => {
				const b = B();
				b.relu(b.input("x", f32([2])), { bogus: 1 });
			}),
			"constant(dataType, number)": await err(() => {
				const c = B().constant("float32", 1.5);
				return `ok, shape [${c.shape}]`;
			}),
			"clamp to Infinity": await err(() => {
				const b = B();
				b.clamp(b.input("x", f32([2])), { minValue: 0, maxValue: Infinity });
			}),
		};

		// Numbers: a convolution, int64 and float16 arithmetic.
		r.results = {};
		r.results.conv = await err(async () => {
			const b = B();
			const x = b.input("x", f32([1, 3, 3, 1]));
			const w = b.constant(f32([1, 2, 2, 1]), new Float32Array([1, 0, 0, 1]));
			const y = b.relu(b.conv2d(x, w, { inputLayout: "nhwc", filterLayout: "ohwi" }));
			const g = await b.build({ y });
			const tx = await ctx.createTensor(f32([1, 3, 3, 1], { writable: true }));
			const ty = await ctx.createTensor(f32(y.shape, { readable: true }));
			ctx.writeTensor(tx, new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]));
			ctx.dispatch(g, { x: tx }, { y: ty });
			const v = [...new Float32Array(await ctx.readTensor(ty))].join();
			return v === "6,8,12,14" ? "ok" : `wrong: ${v}`;
		});
		r.results.int64 = await err(async () => {
			const b = B();
			const x = b.input("x", { dataType: "int64", shape: [2] });
			const g = await b.build({ y: b.add(x, x) });
			const tx = await ctx.createTensor({ dataType: "int64", shape: [2], writable: true });
			const ty = await ctx.createTensor({ dataType: "int64", shape: [2], readable: true });
			ctx.writeTensor(tx, new BigInt64Array([1n << 40n, -3n]));
			ctx.dispatch(g, { x: tx }, { y: ty });
			const v = [...new BigInt64Array(await ctx.readTensor(ty))].join();
			return v === "2199023255552,-6" ? "ok" : `wrong: ${v}`;
		});
		r.results.float16 = await err(async () => {
			const b = B();
			const x = b.input("x", { dataType: "float16", shape: [2] });
			const g = await b.build({ y: b.add(x, x) });
			const tx = await ctx.createTensor({ dataType: "float16", shape: [2], writable: true });
			const ty = await ctx.createTensor({ dataType: "float16", shape: [2], readable: true });
			ctx.writeTensor(tx, new Uint16Array([0x3c00, 0x4000])); // 1.0, 2.0
			ctx.dispatch(g, { x: tx }, { y: ty });
			const v = [...new Uint16Array(await ctx.readTensor(ty))].map((n) => n.toString(16)).join();
			return v === "4000,4400" ? "ok" : `wrong: ${v}`;
		});

		// Dispatches, tensors and shared memory.
		{
			const b = B();
			const x = b.input("x", f32([4]));
			const g = await b.build({ y: b.add(x, x) });
			const tx = await ctx.createTensor(f32([4], { writable: true }));
			const ty = await ctx.createTensor(f32([4], { readable: true }));
			const v = new Float32Array([1, 2, 3, 4]);
			const into = new Float32Array(4);
			const N = 2000;
			let t0 = performance.now();
			for (let i = 0; i < N; i++) {
				ctx.writeTensor(tx, v);
				ctx.dispatch(g, { x: tx }, { y: ty });
				await ctx.readTensor(ty, into);
			}
			r.roundTripUs = +(((performance.now() - t0) * 1000) / N).toFixed(0);
			const ta = await ctx.createTensor(f32([4], { readable: true, writable: true }));
			const tb = await ctx.createTensor(f32([4], { readable: true, writable: true }));
			ctx.writeTensor(ta, new Float32Array([1, 1, 1, 1]));
			let src = ta, dst = tb;
			for (let i = 0; i < 16; i++) {
				ctx.dispatch(g, { x: src }, { y: dst });
				[src, dst] = [dst, src];
			}
			r.order = { "16 dispatches chained through two tensors, one read": new Float32Array(await ctx.readTensor(src))[0] === 65536 ? "ok (65536)" : "wrong" };
			r.order["one tensor as input and output"] = await err(() => ctx.dispatch(g, { x: ta }, { y: ta }));
			r.order["a tensor of another shape"] = await err(async () => ctx.dispatch(g, { x: await ctx.createTensor(f32([5], { writable: true })) }, { y: ty }));
			r.order["a read of a tensor without readable"] = await err(async () => {
				await ctx.readTensor(tx);
			});
			r.order["two graphs sharing a tensor that is never read"] = await err(async () => {
				const b2 = B();
				const g2 = await b2.build({ z: b2.neg(b2.input("y", f32([4]))) });
				const mid = await ctx.createTensor(f32([4]));
				ctx.writeTensor(tx, new Float32Array([1, 2, 3, 4]));
				ctx.dispatch(g, { x: tx }, { y: mid });
				ctx.dispatch(g2, { y: mid }, { z: ty });
				const o = [...new Float32Array(await ctx.readTensor(ty))].join();
				return o === "-2,-4,-6,-8" ? "ok" : `wrong: ${o}`;
			});
			r.order["a destroyed graph"] = await err(async () => {
				const b3 = B();
				const g3 = await b3.build({ y: b3.relu(b3.input("x", f32([4]))) });
				g3.destroy();
				ctx.dispatch(g3, { x: tx }, { y: ty });
			});
			const shared = new Float32Array(new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer, 0, 4);
			r.shared = {
				writeTensor: await err(() => ctx.writeTensor(tx, shared)),
				"readTensor into": await err(async () => {
					await ctx.readTensor(ty, shared);
				}),
				constant: await err(() => {
					B().constant(f32([4]), shared);
				}),
			};
		}
		// Tensors of 1 and 16 MiB in and out through relu.
		r.io = {};
		for (const mib of [1, 16]) {
			const n = (mib << 20) / 4;
			const b = B();
			const g = await b.build({ y: b.relu(b.input("x", f32([n]))) });
			const tx = await ctx.createTensor(f32([n], { writable: true }));
			const ty = await ctx.createTensor(f32([n], { readable: true }));
			const d = new Float32Array(n).fill(1), into = new Float32Array(n);
			const M = 20;
			const t0 = performance.now();
			for (let i = 0; i < M; i++) {
				ctx.writeTensor(tx, d);
				ctx.dispatch(g, { x: tx }, { y: ty });
				await ctx.readTensor(ty, into);
			}
			r.io[`${mib} MiB`] = +((performance.now() - t0) / M).toFixed(2);
			g.destroy();
			tx.destroy();
			ty.destroy();
		}

		// A deep graph: the builder's cost per call, and its build.
		{
			const b = B();
			const x = b.input("x", f32([1, 8]));
			let y = x;
			let t0 = performance.now();
			for (let i = 0; i < 4000; i++) y = b.add(y, x);
			const callsMs = ms(t0);
			t0 = performance.now();
			const g = await b.build({ y });
			r.deep = { ops: 4000, callsMs, buildMs: ms(t0) };
			g.destroy();
		}

		// Constants: copied at the call? what does a MiB cost? (a context of its own each, destroyed after)
		const constant = async (bytes, type) => {
			const c = await navigator.ml.createContext();
			try {
				const b = new MLGraphBuilder(c);
				const per = type === "uint8" ? 1 : 4;
				const n = bytes / per;
				const data = type === "uint8" ? new Uint8Array(n) : new Float32Array(n);
				data[0] = 1;
				data[1] = 2;
				data[n - 2] = 3;
				data[n - 1] = 4;
				let t0 = performance.now();
				const k = b.constant({ dataType: type, shape: [n] }, data);
				const constMs = ms(t0);
				data[0] = 100; // after the call: a copy was taken if the graph still sums 1 + 2
				const head = b.reduceSum(b.cast(b.slice(k, [0], [2]), "float32"));
				const tail = b.reduceSum(b.cast(b.slice(k, [n - 2], [2]), "float32"));
				t0 = performance.now();
				let g;
				try {
					g = await b.build({ head: b.reshape(head, [1]), tail: b.reshape(tail, [1]) });
				} catch (e) {
					return { bytes, constMs, refused: why(e) };
				}
				const buildMs = ms(t0);
				const th = await c.createTensor(f32([1], { readable: true }));
				const tt = await c.createTensor(f32([1], { readable: true }));
				c.dispatch(g, {}, { head: th, tail: tt });
				const sums = [new Float32Array(await c.readTensor(th))[0], new Float32Array(await c.readTensor(tt))[0]];
				return { bytes, constMs, buildMs, copiedAtCall: sums[0] === 3, right: sums[0] === 3 && sums[1] === 7 };
			} finally {
				c.destroy();
			}
		};
		r.constants = [];
		for (const mib of [16, 64, 128]) r.constants.push(await constant(mib << 20, "float32"));
		if (!cfg.skip.includes("limit")) {
			// The largest single constant: bisect between one that builds and one that does not.
			let lo = 128 << 20, hi = 512 << 20;
			const top = await constant(hi, "uint8");
			if (r.constants[2].refused) r.constantLimit = { note: "128 MiB is refused already", refused: r.constants[2].refused };
			else if (!top.refused) r.constantLimit = { note: "512 MiB builds: no limit found below it" };
			else {
				while (hi - lo > 4) {
					const mid = Math.floor((lo + hi) / 8) * 4;
					if ((await constant(mid, "uint8")).refused) hi = mid;
					else lo = mid;
				}
				r.constantLimit = { largestBuilt: lo, smallestRefused: hi, refused: top.refused };
			}
		}
		if (!cfg.skip.includes("big")) {
			// 1 GiB in one graph as 64 constants of 16 MiB.
			r.big = await err(async () => {
				const c = await navigator.ml.createContext();
				const b = new MLGraphBuilder(c);
				const n = (16 << 20) / 4;
				let y = b.constant(f32([1]), new Float32Array(1));
				let t0 = performance.now();
				for (let i = 0; i < 64; i++) {
					const d = new Float32Array(n);
					d[0] = 1;
					y = b.add(y, b.slice(b.constant(f32([n]), d), [0], [1]));
				}
				const constMs = ms(t0);
				t0 = performance.now();
				const g = await b.build({ y });
				const buildMs = ms(t0);
				const ty = await c.createTensor(f32([1], { readable: true }));
				c.dispatch(g, {}, { y: ty });
				const sum = new Float32Array(await c.readTensor(ty))[0];
				c.destroy();
				return { constMs, buildMs, right: sum === 64 };
			});
		}

		if (!cfg.skip.includes("conv")) {
			// 16 convolutions 3x3, 64 channels, 112x112 (nhwc): 7.4 G multiply-adds a run.
			const b = B();
			const C = 64, H = 112, L = 16;
			const x = b.input("x", f32([1, H, H, C]));
			let y = x;
			for (let i = 0; i < L; i++) {
				const w = new Float32Array(C * 9 * C).fill(1 / (9 * C));
				y = b.relu(b.conv2d(y, b.constant(f32([C, 3, 3, C]), w), { inputLayout: "nhwc", filterLayout: "ohwi", padding: [1, 1, 1, 1] }));
			}
			let t0 = performance.now();
			const g = await b.build({ y });
			const buildMs = ms(t0);
			const tx = await ctx.createTensor(f32([1, H, H, C], { writable: true }));
			const ty = await ctx.createTensor(f32([1, H, H, C], { readable: true }));
			const inp = new Float32Array(H * H * C).fill(1), into = new Float32Array(H * H * C);
			const t = [];
			for (let i = 0; i < 9; i++) {
				t0 = performance.now();
				ctx.writeTensor(tx, inp);
				ctx.dispatch(g, { x: tx }, { y: ty });
				await ctx.readTensor(ty, into);
				t.push(performance.now() - t0);
			}
			t.sort((a, c) => a - c);
			const gmacs = (L * H * H * C * C * 9) / 1e9;
			r.conv = { gmacs: +gmacs.toFixed(2), buildMs, medianMs: +t[4].toFixed(1), minMs: +t[0].toFixed(1), maxMs: +t[8].toFixed(1), gmacsPerSecond: +((gmacs / t[4]) * 1000).toFixed(0), right: Math.abs(into[(56 * H + 56) * C] - 1) < 1e-3 };
		}

		// destroy() and lost.
		{
			const c = await navigator.ml.createContext();
			let lost = "pending";
			c.lost.then((i) => (lost = i?.message ?? String(i)));
			c.destroy();
			await new Promise((res) => setTimeout(res, 50));
			r.destroy = { lost, "a call after it": await err(() => c.createTensor(f32([1]))) };
		}
	} catch (e) {
		r.failed = why(e);
	}
	return post("/done", r);
}

const WORKER = `postMessage(typeof navigator.ml === "object" ? "navigator.ml" : "no navigator.ml");`;
let finish;
const done = new Promise((r) => (finish = r));
const server = createServer(async (req, res) => {
	const url = new URL(req.url, "http://x");
	if (req.method === "POST" && url.pathname === "/done") {
		let s = "";
		for await (const c of req) s += c;
		res.end();
		finish(JSON.parse(s));
	} else if (url.pathname === "/worker.js") {
		res.setHeader("content-type", "text/javascript");
		res.end(WORKER);
	} else if (url.pathname === "/") {
		res.setHeader("content-type", "text/html");
		res.end(`<!doctype html><meta charset="utf-8"><title>kwnn probe</title><script type="module">(${probe.toString()})(${JSON.stringify({ skip: [...skip] })})</script>`);
	} else {
		res.statusCode = 404;
		res.end();
	}
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));

const feature = args.includes("--no-feature") ? [] : ["--enable-features=WebMachineLearningNeuralNetwork"];
const flags = [...feature, ...(opt("--flags", "") || "").split(" ").filter(Boolean)];
const browser = findChrome();
const profile = mkdtempSync(join(tmpdir(), "kwnn-probe-"));
const chrome = spawn(browser, ["--headless", "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader", ...flags, `--user-data-dir=${profile}`, "--remote-debugging-port=0", `http://127.0.0.1:${server.address().port}/`], { stdio: "ignore" });
const timeout = setTimeout(() => finish({ failed: "the page did not answer within 600 s" }), 600_000);
const r = await done;
clearTimeout(timeout);
chrome.kill("SIGKILL");
server.close();
await new Promise((res) => setTimeout(res, 200));
rmSync(profile, { recursive: true, force: true });

if (opt("--json")) writeFileSync(opt("--json"), JSON.stringify(r, null, "\t"));
if (opt("--limits") && r.limits) writeFileSync(opt("--limits"), JSON.stringify(r.limits, null, "\t"));

const out = (s) => console.log(s);
const section = (title, obj) => {
	out(title);
	for (const [k, v] of Object.entries(obj)) out(`  ${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`);
};
out(`browser: ${(r.ua ?? "").match(/(Headless)?Chrome\/[\d.]+/)?.[0] ?? "?"} (${browser})`);
out(`flags: ${flags.join(" ") || "(none)"}; host: ${cpus().length} x ${cpus()[0]?.model ?? "?"}`);
out(`navigator.ml: page ${r.ml ? "yes" : "no"}, dedicated worker ${r.worker === "navigator.ml" ? "yes" : r.worker}; secure context ${r.secure}, cross-origin isolated ${r.isolated}`);
if (r.failed) out(`FAILED: ${r.failed}`);
if (!r.ml) process.exit(r.failed ? 1 : 2);
if (r.interfaces) section("interfaces", { MLContext: r.interfaces.MLContext.join(" "), "MLGraphBuilder methods": r.interfaces.MLGraphBuilder, MLGraph: r.interfaces.MLGraph.join(" "), MLTensor: r.interfaces.MLTensor.join(" ") });
if (r.devices) section("MLGraph.devices by context option", r.devices);
if (r.limits) {
	const lim = r.limits;
	const general = ["input", "constant", "output"];
	const ops = Object.keys(lim).filter((k) => lim[k] && typeof lim[k] === "object" && !general.includes(k));
	const dt = (o) => `${(o?.dataTypes ?? []).join(" ")}${o?.rankRange ? `, rank ${o.rankRange.min}-${o.rankRange.max}` : ""}`;
	const types = {};
	for (const op of ops) for (const o of Object.values(lim[op])) for (const t of o?.dataTypes ?? []) (types[t] ??= new Set()).add(op);
	section("opSupportLimits()", {
		"bytes as JSON": JSON.stringify(lim).length,
		preferredInputLayout: lim.preferredInputLayout,
		maxTensorByteLength: lim.maxTensorByteLength,
		input: dt(lim.input),
		constant: dt(lim.constant),
		output: dt(lim.output),
		[`operations (${ops.length})`]: ops.join(" "),
		"operations taking each type on some operand": Object.entries(types).map(([t, s]) => `${t} ${s.size}`).join(", "),
		conv2d: Object.entries(lim.conv2d ?? {}).map(([k, v]) => `${k}: ${dt(v)}`).join("; "),
		add: Object.entries(lim.add ?? {}).map(([k, v]) => `${k}: ${dt(v)}`).join("; "),
		gather: Object.entries(lim.gather ?? {}).map(([k, v]) => `${k}: ${dt(v)}`).join("; "),
	});
}
if (r.sizes) out(`data type sizes, from a tensor of 16 elements read back: ${Object.entries(r.sizes).map(([t, s]) => `${t} ${s}`).join(", ")}`);
if (r.byName) section("operations by name", r.byName);
if (r.refused) section("refused", r.refused);
if (r.accepted) section("accepted", r.accepted);
if (r.results) section("results", r.results);
if (r.order) section("dispatches and tensors", r.order);
if (r.shared) section("views on shared memory", r.shared);
if (r.roundTripUs !== undefined) out(`round trip (writeTensor of 4 floats, dispatch, readTensor), mean of 2000: ${r.roundTripUs} us`);
if (r.io) section("the same with a tensor in and out through relu, ms a run (mean of 20)", r.io);
if (r.deep) section("a chain of add", r.deep);
if (r.constants) {
	out("constants (float32)");
	for (const c of r.constants) out(`  ${c.bytes >> 20} MiB: constant() ${c.constMs} ms, ${c.refused ? `build refused: ${c.refused}` : `build ${c.buildMs} ms, copied at the call: ${c.copiedAtCall}, right: ${c.right}`}`);
}
if (r.constantLimit) section("one constant's size limit", r.constantLimit);
if (r.big) section("64 constants of 16 MiB in one graph", typeof r.big === "object" ? r.big : { result: r.big });
if (r.conv) section("16 convolutions 3x3, 64 channels, 112x112", r.conv);
if (r.destroy) section("destroy()", r.destroy);
process.exit(r.failed ? 1 : 0);
