// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// FakeMl: a small reference implementation of the WebNN interfaces this SDK
// uses (nn.ts: MlLike, MlContextLike, MlBuilderLike), in plain JavaScript,
// for tests and the CLI's --nn, as usb-fake.ts is for kwusb. Node has no
// WebNN; with it the kernel's driver, the guest's library and the demo run
// end to end there.
//
// It is not WebNN: 47 operations of the 95, on float32, int32, uint32,
// int8, uint8 and int64 (computed in doubles: exact up to 2^53), with
// WebNN's shapes, broadcasting, layouts and refusals as far as its tests
// and the demo need them. What it lacks it says the way a browser does:
// opSupportLimits() lists only what it has, a builder call it does not
// take throws a TypeError that starts with the operation's label, and
// there is no method for an operation it does not have. Its rules for
// shapes follow the W3C draft of 2026-11-20.
//
// Test hooks: `refuse` (createContext() rejects with it), `delayMs` (every
// promise settles that much later), `readMsPerMegabyte` (a read takes time
// by its size, reads beside each other), contexts (those made), and a
// context's lose(message) (its `lost` resolves; later calls throw
// InvalidStateError).

import type { MlBuilderLike, MlContextLike, MlGraphLike, MlLike, MlOperandLike, MlTensorLike } from "./nn.ts";

type TypedArray = Float32Array | Int32Array | Uint32Array | Int8Array | Uint8Array | BigInt64Array | BigUint64Array;
const ARRAYS: Record<string, { new (n: number): TypedArray; new (b: ArrayBuffer): TypedArray; BYTES_PER_ELEMENT: number }> = {
	float32: Float32Array, int32: Int32Array, uint32: Uint32Array, int8: Int8Array, uint8: Uint8Array, int64: BigInt64Array, uint64: BigUint64Array,
};
const ALL = Object.keys(ARRAYS);
const FLOAT = ["float32"];
const NUMERIC = ["float32", "int32", "uint32", "int8", "uint8", "int64"];
/** The types quantizeLinear gives and dequantizeLinear takes, with their ranges. */
const QUANT = ["int8", "uint8", "int32"];
const QUANT_RANGE: Record<string, [number, number]> = { int8: [-128, 127], uint8: [0, 255], int32: [-(2 ** 31), 2 ** 31 - 1] };

interface Desc {
	dataType: string;
	shape: number[];
}

function count(shape: readonly number[]): number {
	let n = 1;
	for (const d of shape) n *= d;
	return n;
}

function typeError(label: unknown, message: string): TypeError {
	return new TypeError(label ? `[${String(label)}] ${message}` : message);
}

function invalidState(message: string): Error {
	const e = new Error(message);
	e.name = "InvalidStateError";
	return e;
}

function checkDesc(desc: unknown, what: string): Desc {
	const d = desc as Desc;
	if (!d || typeof d !== "object" || !ARRAYS[d.dataType]) throw new TypeError(`Failed to read the 'dataType' property from 'MLOperandDescriptor': The provided value '${String(d?.dataType)}' is not a valid enum value of type MLOperandDataType.`);
	if (!Array.isArray(d.shape)) throw new TypeError(`[${what}] Invalid descriptor: shape is required.`);
	if (d.shape.length > 8) throw new TypeError(`[${what}] Invalid descriptor: The maximum rank of an operand is 8.`);
	for (const n of d.shape) if (!Number.isInteger(n) || n <= 0) throw new TypeError(`[${what}] Invalid descriptor: All dimensions should be positive.`);
	return { dataType: d.dataType, shape: [...d.shape] };
}

/** A value's elements as doubles (int64 too: exact up to 2^53). */
function toDoubles(a: TypedArray): Float64Array {
	const out = new Float64Array(a.length);
	if (a instanceof BigInt64Array || a instanceof BigUint64Array) for (let i = 0; i < a.length; i++) out[i] = Number(a[i]);
	else out.set(a as Float32Array);
	return out;
}

function fromDoubles(dataType: string, v: Float64Array): TypedArray {
	const out = new ARRAYS[dataType]!(v.length);
	if (out instanceof BigInt64Array || out instanceof BigUint64Array) for (let i = 0; i < v.length; i++) out[i] = BigInt(Math.trunc(v[i]!));
	else if (dataType === "float32") (out as Float32Array).set(v);
	else for (let i = 0; i < v.length; i++) (out as Int32Array)[i] = Math.trunc(v[i]!);
	return out;
}

interface Value {
	shape: number[];
	data: Float64Array;
}

interface Node {
	op: string;
	inputs: FakeOperand[];
	attrs: Record<string, unknown>;
	outputs: FakeOperand[];
}

class FakeOperand implements MlOperandLike {
	readonly dataType: string;
	readonly shape: readonly number[];
	/** @internal */
	_builder: FakeGraphBuilder;
	/** @internal What makes it: an input's name, a constant's data, or a node's output. */
	_input?: string;
	_constant?: Float64Array;
	_node?: Node;
	constructor(builder: FakeGraphBuilder, desc: Desc) {
		this._builder = builder;
		this.dataType = desc.dataType;
		this.shape = Object.freeze([...desc.shape]);
	}
}

class FakeTensor implements MlTensorLike {
	readonly dataType: string;
	readonly shape: readonly number[];
	readonly readable: boolean;
	readonly writable: boolean;
	readonly constant: boolean;
	/** @internal */
	_data: TypedArray;
	_context: FakeContext;
	_destroyed = false;
	constructor(context: FakeContext, desc: Desc & { readable?: boolean; writable?: boolean }, constant = false) {
		this._context = context;
		this.dataType = desc.dataType;
		this.shape = Object.freeze([...desc.shape]);
		this.readable = !!desc.readable;
		this.writable = !!desc.writable;
		this.constant = constant;
		this._data = new ARRAYS[desc.dataType]!(count(desc.shape));
	}
	destroy(): void {
		this._destroyed = true;
	}
}

class FakeGraph implements MlGraphLike {
	readonly devices: readonly string[];
	/** @internal */
	_inputs: Record<string, FakeOperand>;
	_outputs: Record<string, FakeOperand>;
	_destroyed = false;
	constructor(inputs: Record<string, FakeOperand>, outputs: Record<string, FakeOperand>, device: string) {
		this._inputs = inputs;
		this._outputs = outputs;
		this.devices = Object.freeze([device]);
	}
	destroy(): void {
		this._destroyed = true;
	}
}

export interface FakeMlOptions {
	/** createContext() rejects with this (a browser that has navigator.ml and cannot make a context). */
	refuse?: Error;
	/** Every promise settles this much later (ms). Default 0: the next microtask. */
	delayMs?: number;
	/**
	 * A tensor's read settles this much later for each megabyte it holds
	 * (ms), every read by itself: a host that takes time for a graph by its
	 * size and computes graphs beside each other, as Chromium's does on a
	 * CPU with cores to spare. Work cut into several graphs is then done
	 * sooner (the tools' bands). Default 0.
	 */
	readMsPerMegabyte?: number;
	/**
	 * A narrower stand-in, as a browser's backend that has less, to see that
	 * guest programs ask before they use: operations it lacks (its builder
	 * has no such method and its limits no such entry), the only data types
	 * it takes at all (of FakeMl's), the only ones an operation takes for
	 * any of its operands (by the operation's name), and the layout its
	 * limits say it prefers (default nhwc).
	 */
	without?: string[];
	types?: string[];
	opTypes?: Record<string, string[]>;
	layout?: "nchw" | "nhwc";
	/**
	 * The kinds of device it has besides the CPU ("gpu", "npu"): a context
	 * that asks for one it has (deviceType, as Chromium reads it; else
	 * powerPreference "high-performance" for a GPU and "low-power" for an
	 * NPU, as the draft hints) gets it: its graphs' `devices` say so and
	 * the context's `accelerated` is true. One it has not gets the CPU, as
	 * Chromium gives it; one in `refuseKinds` gets no context. Without
	 * `devices` a context has no `accelerated` member, as Chromium 158.
	 */
	devices?: string[];
	refuseKinds?: string[];
}

export class FakeContext implements MlContextLike {
	readonly lost: Promise<{ message?: string }>;
	readonly options: object | undefined;
	/** The kind of device this context was given (FakeMlOptions.devices): "cpu" unless it asked for one the stand-in has. */
	readonly device: string;
	readonly accelerated?: boolean;
	stats = { tensors: 0, writes: 0, dispatches: 0, reads: 0, graphs: 0 };
	#lost: string | null = null;
	#resolveLost!: (i: { message?: string }) => void;
	#ml: FakeMl;

	constructor(ml: FakeMl, options: object | undefined, device = "cpu") {
		this.#ml = ml;
		this.options = options;
		this.device = device;
		if (ml.devices.length) this.accelerated = device !== "cpu";
		this.lost = new Promise((r) => (this.#resolveLost = r));
	}

	/** @internal The data types this context takes for an operation's operand (or for inputs, constants, outputs: `op` undefined). */
	_types(op: string | undefined, arg: string): string[] {
		const ml = this.#ml;
		let types = op === undefined ? ALL : OPS[op]!.limits[arg]?.dataTypes ?? ALL;
		if (ml.types) types = types.filter((t) => ml.types!.includes(t));
		const only = op === undefined ? undefined : ml.opTypes[op];
		if (only) types = types.filter((t) => only.includes(t));
		return types;
	}

	/** @internal */
	_has(op: string): boolean {
		return !this.#ml.without.has(op);
	}

	/** @internal */
	_later<T>(f: () => T, more = 0): Promise<T> {
		const ms = this.#ml.delayMs + more;
		return new Promise<T>((res, rej) => {
			const go = (): void => {
				try {
					res(f());
				} catch (e) {
					rej(e);
				}
			};
			if (ms > 0) setTimeout(go, ms);
			else queueMicrotask(go);
		});
	}

	/** @internal */
	_alive(): void {
		if (this.#lost !== null) throw invalidState("Context is lost.");
	}

	opSupportLimits(): Record<string, unknown> {
		const any = { dataTypes: this._types(undefined, ""), rankRange: { min: 0, max: 8 } };
		const limits: Record<string, unknown> = { preferredInputLayout: this.#ml.layout, maxTensorByteLength: 2 ** 31 - 1, input: any, constant: any, output: any };
		for (const [name, spec] of Object.entries(OPS)) {
			if (!this._has(name)) continue;
			const entry: Record<string, unknown> = {};
			for (const [arg, l] of Object.entries(spec.limits)) entry[arg] = { ...l, dataTypes: this._types(name, arg) };
			limits[name] = entry;
		}
		return limits;
	}

	createTensor(desc: object): Promise<MlTensorLike> {
		return this._later(() => {
			this._alive();
			const d = checkDesc(desc, "tensor");
			if (count(d.shape) * ARRAYS[d.dataType]!.BYTES_PER_ELEMENT > 2 ** 31 - 1) throw new TypeError("[tensor] The tensor size exceeds the size limit 2147483647");
			this.stats.tensors++;
			return new FakeTensor(this, desc as Desc);
		});
	}

	createConstantTensor(): Promise<MlTensorLike> {
		const e = new Error("Constant tensors are not supported.");
		e.name = "NotSupportedError";
		return Promise.reject(e);
	}

	writeTensor(tensor: MlTensorLike, data: ArrayBufferView): void {
		this._alive();
		const t = tensor as FakeTensor;
		if (!(t instanceof FakeTensor) || t._context !== this || t._destroyed) throw new TypeError("Invalid tensor.");
		if (!t.writable) throw new TypeError("The destination tensor doesn't have write access.");
		const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
		if (bytes.length !== t._data.byteLength) throw new TypeError(`The input data size ${bytes.length} doesn't match the tensor's ${t._data.byteLength}.`);
		// A copy now, as writeTensor() takes one at the call.
		new Uint8Array(t._data.buffer).set(bytes);
		this.stats.writes++;
	}

	readTensor(tensor: MlTensorLike, outputData?: ArrayBufferView): Promise<ArrayBuffer | undefined> {
		this._alive();
		const t = tensor as FakeTensor;
		if (!(t instanceof FakeTensor) || t._context !== this || t._destroyed) return Promise.reject(new TypeError("Invalid tensor."));
		if (!t.readable) return Promise.reject(new TypeError("The source tensor doesn't have read access."));
		if (outputData && outputData.byteLength !== t._data.byteLength) return Promise.reject(new TypeError(`The output data size ${outputData.byteLength} doesn't match the tensor's ${t._data.byteLength}.`));
		// The bytes as they are after everything asked before this call.
		const copy = (t._data.buffer as ArrayBuffer).slice(0);
		this.stats.reads++;
		return this._later(() => {
			this._alive();
			if (!outputData) return copy;
			// Into the caller's buffer, when the promise resolves, as a browser writes it.
			new Uint8Array(outputData.buffer, outputData.byteOffset, outputData.byteLength).set(new Uint8Array(copy));
			return undefined;
		}, this.#ml.readMsPerMegabyte * copy.byteLength / 2 ** 20);
	}

	dispatch(graph: MlGraphLike, inputs: Record<string, MlTensorLike>, outputs: Record<string, MlTensorLike>): void {
		this._alive();
		const g = graph as FakeGraph;
		if (!(g instanceof FakeGraph)) throw new TypeError("Invalid graph.");
		if (g._destroyed) throw invalidState("Graph has been destroyed.");
		const feeds: Record<string, FakeTensor> = {};
		for (const [name, o] of Object.entries(g._inputs)) {
			const t = inputs[name] as FakeTensor | undefined;
			if (!(t instanceof FakeTensor) || t._destroyed) throw new TypeError(`Invalid inputs: no tensor for "${name}".`);
			if (t.dataType !== o.dataType || t.shape.join() !== o.shape.join()) throw new TypeError(`Invalid inputs: The shape [${t.shape}], of the MLTensor with name "${name}" doesn't match the expected shape: [${o.shape}]`);
			feeds[name] = t;
		}
		for (const [name, o] of Object.entries(g._outputs)) {
			const t = outputs[name] as FakeTensor | undefined;
			if (!(t instanceof FakeTensor) || t._destroyed) throw new TypeError(`Invalid outputs: no tensor for "${name}".`);
			if (t.dataType !== o.dataType || t.shape.join() !== o.shape.join()) throw new TypeError(`Invalid outputs: The shape [${t.shape}], of the MLTensor with name "${name}" doesn't match the expected shape: [${o.shape}]`);
			if (Object.values(feeds).includes(t)) throw new TypeError("Invalid dispatch: The same MLTensor cannot be used as input and output.");
		}
		// Run now: reads and writes asked later see the result, as WebNN's timeline orders them.
		const values = new Map<FakeOperand, Value>();
		const value = (o: FakeOperand): Value => {
			let v = values.get(o);
			if (v) return v;
			if (o._input !== undefined) v = { shape: [...o.shape], data: toDoubles(feeds[o._input]!._data) };
			else if (o._constant) v = { shape: [...o.shape], data: o._constant };
			else {
				const n = o._node!;
				const outs = OPS[n.op]!.run(n.inputs.map(value), n.attrs, n.outputs.map((x) => ({ dataType: x.dataType, shape: [...x.shape] })));
				n.outputs.forEach((x, i) => values.set(x, { shape: [...x.shape], data: wrap(x.dataType, outs[i]!) }));
				v = values.get(o)!;
			}
			values.set(o, v);
			return v;
		};
		for (const [name, o] of Object.entries(g._outputs)) (outputs[name] as FakeTensor)._data = fromDoubles(o.dataType, value(o).data);
		this.stats.dispatches++;
	}

	destroy(): void {
		this.lose("destroy() called on MLContext.");
	}

	/** Lose the context, as a GPU process crash would. */
	lose(message: string): void {
		if (this.#lost !== null) return;
		this.#lost = message;
		this.#resolveLost({ message });
	}
}

/** Wrap integer results into their type's range, as a store into that type does. */
function wrap(dataType: string, v: Float64Array): Float64Array {
	if (dataType === "float32") {
		for (let i = 0; i < v.length; i++) v[i] = Math.fround(v[i]!);
		return v;
	}
	if (dataType === "int64" || dataType === "uint64") return v;
	return toDoubles(fromDoubles(dataType, v));
}

/** navigator.ml's shape. */
export class FakeMl implements MlLike {
	refuse: Error | undefined;
	delayMs: number;
	readonly readMsPerMegabyte: number;
	readonly without: ReadonlySet<string>;
	readonly types: readonly string[] | undefined;
	readonly opTypes: Readonly<Record<string, string[]>>;
	readonly layout: string;
	readonly devices: readonly string[];
	readonly refuseKinds: readonly string[];
	/** The contexts made, oldest first. */
	contexts: FakeContext[] = [];

	constructor(opts: FakeMlOptions = {}) {
		this.refuse = opts.refuse;
		this.delayMs = opts.delayMs ?? 0;
		this.readMsPerMegabyte = opts.readMsPerMegabyte ?? 0;
		this.without = new Set(opts.without ?? []);
		this.types = opts.types;
		this.opTypes = opts.opTypes ?? {};
		this.layout = opts.layout ?? "nhwc";
		this.devices = opts.devices ?? [];
		this.refuseKinds = opts.refuseKinds ?? [];
	}

	createContext(options?: object): Promise<MlContextLike> {
		if (this.refuse) return Promise.reject(this.refuse);
		// The kind asked for, by the member Chromium reads, else by the draft's hint.
		const o = (options ?? {}) as { deviceType?: unknown; powerPreference?: unknown };
		const asked = typeof o.deviceType === "string" ? o.deviceType : o.powerPreference === "high-performance" ? "gpu" : o.powerPreference === "low-power" ? "npu" : "cpu";
		if (this.refuseKinds.includes(asked)) return Promise.reject(Object.assign(new Error(`The stand-in makes no context for ${asked}.`), { name: "NotSupportedError" }));
		const ctx = new FakeContext(this, options, asked !== "cpu" && this.devices.includes(asked) ? asked : "cpu");
		this.contexts.push(ctx);
		return ctx._later(() => ctx);
	}
}

// ---------------------------------------------------------------------------
// The operations.

interface OpSpec {
	/** opSupportLimits()'s entry. */
	limits: Record<string, { dataTypes: string[]; rankRange: { min: number; max: number } }>;
	run(inputs: Value[], attrs: Record<string, unknown>, outs: Desc[]): Float64Array[];
}

const lim = (dataTypes: string[], min = 0, max = 8) => ({ dataTypes, rankRange: { min, max } });

function broadcastShape(a: readonly number[], b: readonly number[], label: unknown): number[] {
	const n = Math.max(a.length, b.length), out: number[] = [];
	for (let i = 0; i < n; i++) {
		const x = a[a.length - n + i] ?? 1, y = b[b.length - n + i] ?? 1;
		if (x !== y && x !== 1 && y !== 1) throw typeError(label, `The input shapes [${a}] and [${b}] are not broadcastable.`);
		out.push(Math.max(x, y));
	}
	return out;
}

function strides(shape: readonly number[]): number[] {
	const s = new Array<number>(shape.length);
	let n = 1;
	for (let i = shape.length - 1; i >= 0; i--) {
		s[i] = n;
		n *= shape[i]!;
	}
	return s;
}

/** For each element of `out`, the index of the element of a value of `shape` that broadcasts to it. */
function broadcastIndex(shape: readonly number[], out: readonly number[]): Int32Array {
	const n = count(out), idx = new Int32Array(n);
	const st = strides(shape), ost = strides(out), off = out.length - shape.length;
	for (let i = 0; i < n; i++) {
		let k = 0;
		for (let d = 0; d < shape.length; d++) {
			const c = Math.floor(i / ost[d + off]!) % out[d + off]!;
			k += (shape[d] === 1 ? 0 : c) * st[d]!;
		}
		idx[i] = k;
	}
	return idx;
}

function binary(f: (a: number, b: number) => number): OpSpec["run"] {
	return ([a, b], _attrs, [out]) => {
		const n = count(out!.shape), r = new Float64Array(n);
		if (a!.data.length === n && b!.data.length === n) for (let i = 0; i < n; i++) r[i] = f(a!.data[i]!, b!.data[i]!);
		else {
			const ia = broadcastIndex(a!.shape, out!.shape), ib = broadcastIndex(b!.shape, out!.shape);
			for (let i = 0; i < n; i++) r[i] = f(a!.data[ia[i]!]!, b!.data[ib[i]!]!);
		}
		return [r];
	};
}

function unary(f: (a: number) => number): OpSpec["run"] {
	return ([a]) => [a!.data.map(f)];
}

function roundEven(x: number): number {
	const r = Math.round(x);
	return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

const elementwise = (types: string[]) => ({ a: lim(types), b: lim(types), output: lim(types) });
const single = (types: string[], out = types) => ({ input: lim(types), output: lim(out) });

function reduce(init: number, f: (acc: number, v: number) => number, done?: (acc: number, n: number) => number): OpSpec["run"] {
	return ([a], attrs, [out]) => {
		const axes = attrs.axes as number[];
		const shape = a!.shape, st = strides(shape);
		const kept = shape.map((d, i) => (axes.includes(i) ? 1 : d));
		const kst = strides(kept);
		const r = new Float64Array(count(out!.shape)).fill(init);
		const counts = new Float64Array(r.length);
		for (let i = 0; i < a!.data.length; i++) {
			let k = 0;
			for (let d = 0; d < shape.length; d++) if (!axes.includes(d)) k += (Math.floor(i / st[d]!) % shape[d]!) * kst[d]!;
			r[k] = f(r[k]!, a!.data[i]!);
			counts[k]!++;
		}
		if (done) for (let k = 0; k < r.length; k++) r[k] = done(r[k]!, counts[k]!);
		return [r];
	};
}

type Pair = [number, number];
type Quad = [number, number, number, number];

/** A list of two positive integers (strides, dilations, a window), or the default. */
function pair(v: unknown, dflt: Pair, what: string, label: unknown): Pair {
	if (v === undefined) return dflt;
	if (!Array.isArray(v) || v.length !== 2 || v.some((n) => !Number.isInteger(n) || n <= 0)) throw typeError(label, `The length of ${what} should be 2, of positive integers.`);
	return [v[0] as number, v[1] as number];
}

/** A padding: [beginningHeight, endingHeight, beginningWidth, endingWidth]. */
function quad(v: unknown, label: unknown): Quad {
	if (v === undefined) return [0, 0, 0, 0];
	if (!Array.isArray(v) || v.length !== 4 || v.some((n) => !Number.isInteger(n) || n < 0)) throw typeError(label, "The length of padding should be 4, of non-negative integers.");
	return [v[0] as number, v[1] as number, v[2] as number, v[3] as number];
}

interface Conv {
	n: number; h: number; w: number; c: number;
	oh: number; ow: number; oc: number;
	kh: number; kw: number;
	nhwc: boolean;
}

/** Positions of N, H, W, C in a layout. */
function layoutAxes(layout: string): [number, number, number, number] {
	return layout === "nhwc" ? [0, 1, 2, 3] : [0, 2, 3, 1];
}

function pool(pick: (acc: number, v: number) => number, init: number, mean: boolean): OpSpec["run"] {
	return ([a], attrs, [out]) => {
		const [, hA, wA, cA] = layoutAxes(String(attrs.layout));
		const s = a!.shape, o = out!.shape;
		const [kh, kw] = attrs.windowDimensions as Pair, [sh, sw] = attrs.strides as Pair, [pt, , pl] = attrs.padding as Quad;
		const st = strides(s), ost = strides(o);
		const r = new Float64Array(count(o));
		for (let n = 0; n < s[0]!; n++)
			for (let c = 0; c < s[cA]!; c++)
				for (let y = 0; y < o[hA]!; y++)
					for (let x = 0; x < o[wA]!; x++) {
						let acc = init, cnt = 0;
						for (let i = 0; i < kh; i++)
							for (let j = 0; j < kw; j++) {
								const yy = y * sh - pt + i, xx = x * sw - pl + j;
								if (yy < 0 || yy >= s[hA]! || xx < 0 || xx >= s[wA]!) continue;
								acc = pick(acc, a!.data[n * st[0]! + c * st[cA]! + yy * st[hA]! + xx * st[wA]!]!);
								cnt++;
							}
						r[n * ost[0]! + c * ost[cA]! + y * ost[hA]! + x * ost[wA]!] = mean ? acc / cnt : acc;
					}
		return [r];
	};
}

const OPS: Record<string, OpSpec> = {
	add: { limits: elementwise(NUMERIC), run: binary((a, b) => a + b) },
	sub: { limits: elementwise(NUMERIC), run: binary((a, b) => a - b) },
	mul: { limits: elementwise(NUMERIC), run: binary((a, b) => a * b) },
	div: { limits: elementwise(FLOAT), run: binary((a, b) => a / b) },
	max: { limits: elementwise(NUMERIC), run: binary(Math.max) },
	min: { limits: elementwise(NUMERIC), run: binary(Math.min) },
	pow: { limits: elementwise(FLOAT), run: binary(Math.pow) },
	equal: { limits: { a: lim(NUMERIC), b: lim(NUMERIC), output: lim(["uint8"]) }, run: binary((a, b) => +(a === b)) },
	greater: { limits: { a: lim(NUMERIC), b: lim(NUMERIC), output: lim(["uint8"]) }, run: binary((a, b) => +(a > b)) },
	lesser: { limits: { a: lim(NUMERIC), b: lim(NUMERIC), output: lim(["uint8"]) }, run: binary((a, b) => +(a < b)) },
	abs: { limits: single(NUMERIC), run: unary(Math.abs) },
	neg: { limits: single(NUMERIC), run: unary((a) => -a) },
	ceil: { limits: single(FLOAT), run: unary(Math.ceil) },
	floor: { limits: single(FLOAT), run: unary(Math.floor) },
	roundEven: { limits: single(FLOAT), run: unary(roundEven) },
	exp: { limits: single(FLOAT), run: unary(Math.exp) },
	log: { limits: single(FLOAT), run: unary(Math.log) },
	sqrt: { limits: single(FLOAT), run: unary(Math.sqrt) },
	sin: { limits: single(FLOAT), run: unary(Math.sin) },
	cos: { limits: single(FLOAT), run: unary(Math.cos) },
	tanh: { limits: single(FLOAT), run: unary(Math.tanh) },
	sigmoid: { limits: single(FLOAT), run: unary((a) => 1 / (1 + Math.exp(-a))) },
	relu: { limits: single(NUMERIC), run: unary((a) => Math.max(a, 0)) },
	identity: { limits: single(ALL), run: ([a]) => [a!.data] },
	reshape: { limits: single(ALL), run: ([a]) => [a!.data] },
	cast: { limits: single(NUMERIC), run: ([a], _attrs, [out]) => [out!.dataType === "float32" ? a!.data : a!.data.map(Math.trunc)] },
	clamp: {
		limits: single(NUMERIC),
		run: ([a], attrs) => {
			const lo = attrs.minValue === undefined ? -Infinity : Number(attrs.minValue), hi = attrs.maxValue === undefined ? Infinity : Number(attrs.maxValue);
			return [a!.data.map((v) => Math.min(Math.max(v, lo), hi))];
		},
	},
	where: {
		limits: { condition: lim(["uint8"]), trueValue: lim(NUMERIC), falseValue: lim(NUMERIC), output: lim(NUMERIC) },
		run: ([c, t, f], _attrs, [out]) => {
			const n = count(out!.shape), r = new Float64Array(n);
			const ic = broadcastIndex(c!.shape, out!.shape), it = broadcastIndex(t!.shape, out!.shape), jf = broadcastIndex(f!.shape, out!.shape);
			for (let i = 0; i < n; i++) r[i] = c!.data[ic[i]!] ? t!.data[it[i]!]! : f!.data[jf[i]!]!;
			return [r];
		},
	},
	softmax: {
		limits: single(FLOAT),
		run: ([a], attrs) => {
			const axis = attrs.axis as number, shape = a!.shape, st = strides(shape), n = shape[axis]!, step = st[axis]!;
			const r = new Float64Array(a!.data.length);
			for (let i = 0; i < a!.data.length; i++) {
				if (Math.floor(i / step) % n !== 0) continue;
				let max = -Infinity, sum = 0;
				for (let k = 0; k < n; k++) max = Math.max(max, a!.data[i + k * step]!);
				for (let k = 0; k < n; k++) sum += r[i + k * step] = Math.exp(a!.data[i + k * step]! - max);
				for (let k = 0; k < n; k++) r[i + k * step]! /= sum;
			}
			return [r];
		},
	},
	transpose: {
		limits: single(ALL),
		run: ([a], attrs, [out]) => {
			const perm = attrs.permutation as number[], st = strides(a!.shape), ost = strides(out!.shape);
			const r = new Float64Array(a!.data.length);
			for (let i = 0; i < r.length; i++) {
				let k = 0;
				for (let d = 0; d < perm.length; d++) k += (Math.floor(i / ost[d]!) % out!.shape[d]!) * st[perm[d]!]!;
				r[i] = a!.data[k]!;
			}
			return [r];
		},
	},
	reverse: {
		limits: single(ALL),
		run: ([a], attrs) => {
			const axes = attrs.axes as number[], shape = a!.shape, st = strides(shape);
			const r = new Float64Array(a!.data.length);
			for (let i = 0; i < r.length; i++) {
				let k = 0;
				for (let d = 0; d < shape.length; d++) {
					const c = Math.floor(i / st[d]!) % shape[d]!;
					k += (axes.includes(d) ? shape[d]! - 1 - c : c) * st[d]!;
				}
				r[i] = a!.data[k]!;
			}
			return [r];
		},
	},
	// clamp(roundEven(input / scale) + zeroPoint) in zeroPoint's type, and back: (input - zeroPoint) * scale
	quantizeLinear: {
		limits: { input: lim(FLOAT), scale: lim(FLOAT), zeroPoint: lim(QUANT), output: lim(QUANT) },
		run: ([a, scale, zero], _attrs, [out]) => {
			const n = count(out!.shape), r = new Float64Array(n);
			const is = broadcastIndex(scale!.shape, out!.shape), iz = broadcastIndex(zero!.shape, out!.shape);
			const [lo, hi] = QUANT_RANGE[out!.dataType]!;
			for (let i = 0; i < n; i++) r[i] = Math.min(hi, Math.max(lo, roundEven(a!.data[i]! / scale!.data[is[i]!]!) + zero!.data[iz[i]!]!));
			return [r];
		},
	},
	dequantizeLinear: {
		limits: { input: lim(QUANT), scale: lim(FLOAT), zeroPoint: lim(QUANT), output: lim(FLOAT) },
		run: ([a, scale, zero], _attrs, [out]) => {
			const n = count(out!.shape), r = new Float64Array(n);
			const is = broadcastIndex(scale!.shape, out!.shape), iz = broadcastIndex(zero!.shape, out!.shape);
			for (let i = 0; i < n; i++) r[i] = Math.fround((a!.data[i]! - zero!.data[iz[i]!]!) * scale!.data[is[i]!]!);
			return [r];
		},
	},
	concat: {
		limits: { inputs: lim(ALL, 1), output: lim(ALL, 1) },
		run: (ins, attrs, [out]) => {
			const axis = attrs.axis as number, ost = strides(out!.shape);
			const r = new Float64Array(count(out!.shape));
			let at = 0;
			for (const v of ins) {
				const st = strides(v.shape);
				for (let i = 0; i < v.data.length; i++) {
					let k = 0;
					for (let d = 0; d < v.shape.length; d++) k += ((Math.floor(i / st[d]!) % v.shape[d]!) + (d === axis ? at : 0)) * ost[d]!;
					r[k] = v.data[i]!;
				}
				at += v.shape[axis]!;
			}
			return [r];
		},
	},
	split: {
		limits: { input: lim(ALL, 1), outputs: lim(ALL, 1) },
		run: ([a], attrs, outs) => {
			const axis = attrs.axis as number, st = strides(a!.shape);
			let at = 0;
			return outs.map((o) => {
				const ost = strides(o.shape), r = new Float64Array(count(o.shape));
				for (let i = 0; i < r.length; i++) {
					let k = 0;
					for (let d = 0; d < o.shape.length; d++) k += ((Math.floor(i / ost[d]!) % o.shape[d]!) + (d === axis ? at : 0)) * st[d]!;
					r[i] = a!.data[k]!;
				}
				at += o.shape[axis]!;
				return r;
			});
		},
	},
	slice: {
		limits: single(ALL),
		run: ([a], attrs, [out]) => {
			const starts = attrs.starts as number[], steps = attrs.strides as number[], st = strides(a!.shape), ost = strides(out!.shape);
			const r = new Float64Array(count(out!.shape));
			for (let i = 0; i < r.length; i++) {
				let k = 0;
				for (let d = 0; d < starts.length; d++) k += (starts[d]! + (Math.floor(i / ost[d]!) % out!.shape[d]!) * steps[d]!) * st[d]!;
				r[i] = a!.data[k]!;
			}
			return [r];
		},
	},
	pad: {
		limits: single(NUMERIC),
		run: ([a], attrs, [out]) => {
			const begin = attrs.begin as number[], mode = String(attrs.mode), fill = Number(attrs.value ?? 0);
			const st = strides(a!.shape), ost = strides(out!.shape), r = new Float64Array(count(out!.shape));
			for (let i = 0; i < r.length; i++) {
				let k = 0, outside = false;
				for (let d = 0; d < begin.length; d++) {
					const n = a!.shape[d]!;
					let c = (Math.floor(i / ost[d]!) % out!.shape[d]!) - begin[d]!;
					if (c < 0 || c >= n) {
						if (mode === "edge") c = c < 0 ? 0 : n - 1;
						else if (mode === "reflection") c = c < 0 ? -c : 2 * n - 2 - c;
						else outside = true;
					}
					k += c * st[d]!;
				}
				r[i] = outside ? fill : a!.data[k]!;
			}
			return [r];
		},
	},
	reduceSum: { limits: single(NUMERIC), run: reduce(0, (a, v) => a + v) },
	reduceMean: { limits: single(FLOAT), run: reduce(0, (a, v) => a + v, (a, n) => a / n) },
	reduceMax: { limits: single(NUMERIC), run: reduce(-Infinity, Math.max) },
	reduceMin: { limits: single(NUMERIC), run: reduce(Infinity, Math.min) },
	matmul: {
		limits: { a: lim(FLOAT, 2, 2), b: lim(FLOAT, 2, 2), output: lim(FLOAT, 2, 2) },
		run: ([a, b]) => {
			const [n, k] = a!.shape as [number, number], m = b!.shape[1]!;
			const r = new Float64Array(n * m);
			for (let i = 0; i < n; i++)
				for (let j = 0; j < m; j++) {
					let acc = 0;
					for (let x = 0; x < k; x++) acc += a!.data[i * k + x]! * b!.data[x * m + j]!;
					r[i * m + j] = acc;
				}
			return [r];
		},
	},
	gemm: {
		limits: { a: lim(FLOAT, 2, 2), b: lim(FLOAT, 2, 2), c: lim(FLOAT, 0, 2), output: lim(FLOAT, 2, 2) },
		run: ([a, b, c], attrs, [out]) => {
			const at = !!attrs.aTranspose, bt = !!attrs.bTranspose, alpha = Number(attrs.alpha ?? 1), beta = Number(attrs.beta ?? 1);
			const [n, m] = out!.shape as [number, number], k = at ? a!.shape[0]! : a!.shape[1]!;
			const A = (i: number, x: number): number => (at ? a!.data[x * a!.shape[1]! + i]! : a!.data[i * a!.shape[1]! + x]!);
			const Bv = (x: number, j: number): number => (bt ? b!.data[j * b!.shape[1]! + x]! : b!.data[x * b!.shape[1]! + j]!);
			const ic = c ? broadcastIndex(c.shape, out!.shape) : undefined;
			const r = new Float64Array(n * m);
			for (let i = 0; i < n; i++)
				for (let j = 0; j < m; j++) {
					let acc = 0;
					for (let x = 0; x < k; x++) acc += A(i, x) * Bv(x, j);
					r[i * m + j] = alpha * acc + (c ? beta * c.data[ic![i * m + j]!]! : 0);
				}
			return [r];
		},
	},
	conv2d: {
		limits: { input: lim(FLOAT, 4, 4), filter: lim(FLOAT, 4, 4), bias: lim(FLOAT, 1, 1), output: lim(FLOAT, 4, 4) },
		run: ([a, f, bias], attrs, [out]) => {
			const cv = attrs.conv as Conv;
			const [sh, sw] = attrs.strides as Pair, [dh, dw] = attrs.dilations as Pair, [pt, , pl] = attrs.padding as Quad;
			const groups = attrs.groups as number, icg = cv.c / groups, ocg = cv.oc / groups;
			// Both to nhwc and ohwi, then one loop nest.
			const [, hA, wA, cA] = layoutAxes(cv.nhwc ? "nhwc" : "nchw");
			const st = strides(a!.shape), fl = String(attrs.filterLayout);
			const fo = fl.indexOf("o"), fh = fl.indexOf("h"), fw = fl.indexOf("w"), fi = fl.indexOf("i"), fst = strides(f!.shape);
			const ost = strides(out!.shape), r = new Float64Array(count(out!.shape));
			// A depthwise convolution as the demo's blur makes them (one filter a channel, unit steps, no padding):
			// tap by tap over whole rows, which a JavaScript engine runs many times as fast as the loop nest below.
			if (cv.nhwc && fl === "ohwi" && groups === cv.c && cv.oc === cv.c && sh === 1 && sw === 1 && dh === 1 && dw === 1 && !(attrs.padding as Quad).some((p) => p)) {
				const C = cv.c, rowIn = cv.w * C, rowOut = cv.ow * C, taps = cv.kh * cv.kw, ad = a!.data, weights = new Float64Array(C);
				if (bias) for (let i = 0; i < r.length; i++) r[i] = bias.data[i % C]!;
				for (let n = 0; n < cv.n; n++)
					for (let i = 0; i < cv.kh; i++)
						for (let j = 0; j < cv.kw; j++) {
							for (let c = 0; c < C; c++) weights[c] = f!.data[c * taps + i * cv.kw + j]!;
							for (let y = 0; y < cv.oh; y++) {
								let src = n * st[0]! + (y + i) * rowIn + j * C, dst = n * ost[0]! + y * rowOut;
								for (let x = 0; x < cv.ow; x++) for (let c = 0; c < C; c++) r[dst++]! += ad[src++]! * weights[c]!;
							}
						}
				return [r];
			}
			for (let n = 0; n < cv.n; n++)
				for (let o = 0; o < cv.oc; o++) {
					const g = Math.floor(o / ocg), b0 = bias ? bias.data[o]! : 0;
					for (let y = 0; y < cv.oh; y++)
						for (let x = 0; x < cv.ow; x++) {
							let acc = b0;
							for (let i = 0; i < cv.kh; i++) {
								const yy = y * sh - pt + i * dh;
								if (yy < 0 || yy >= cv.h) continue;
								for (let j = 0; j < cv.kw; j++) {
									const xx = x * sw - pl + j * dw;
									if (xx < 0 || xx >= cv.w) continue;
									for (let c = 0; c < icg; c++)
										acc += a!.data[n * st[0]! + yy * st[hA]! + xx * st[wA]! + (g * icg + c) * st[cA]!]! * f!.data[o * fst[fo]! + i * fst[fh]! + j * fst[fw]! + c * fst[fi]!]!;
								}
							}
							r[n * ost[0]! + y * ost[hA]! + x * ost[wA]! + o * ost[cA]!] = acc;
						}
				}
			return [r];
		},
	},
	averagePool2d: { limits: { input: lim(FLOAT, 4, 4), output: lim(FLOAT, 4, 4) }, run: pool((a, v) => a + v, 0, true) },
	maxPool2d: { limits: { input: lim(FLOAT, 4, 4), output: lim(FLOAT, 4, 4) }, run: pool(Math.max, -Infinity, false) },
	argMax: {
		limits: { input: lim(NUMERIC, 1), output: lim(["int32", "int64"]) },
		run: ([a], attrs, [out]) => {
			const axis = attrs.axis as number, shape = a!.shape, st = strides(shape), n = shape[axis]!, step = st[axis]!;
			const kept = shape.map((d, i) => (i === axis ? 1 : d)), kst = strides(kept);
			const r = new Float64Array(count(out!.shape));
			for (let i = 0; i < a!.data.length; i++) {
				if (Math.floor(i / step) % n !== 0) continue;
				let best = 0;
				for (let k = 1; k < n; k++) if (a!.data[i + k * step]! > a!.data[i + best * step]!) best = k;
				let o = 0;
				for (let d = 0; d < shape.length; d++) if (d !== axis) o += (Math.floor(i / st[d]!) % shape[d]!) * kst[d]!;
				r[o] = best;
			}
			return [r];
		},
	},
};

/** MLGraphBuilder's shape, for the operations above. */
export class FakeGraphBuilder implements MlBuilderLike {
	#context: FakeContext;
	#built = false;
	#inputs: Record<string, FakeOperand> = {};

	constructor(context: MlContextLike) {
		if (!(context instanceof FakeContext)) throw new TypeError("Failed to construct 'MLGraphBuilder': parameter 1 is not of type 'MLContext'.");
		context._alive();
		this.#context = context;
	}

	#open(method: string): void {
		this.#context._alive();
		if (this.#built) throw invalidState(`Failed to execute '${method}' on 'MLGraphBuilder': This MLGraphBuilder has already built a graph.`);
	}

	#mine(o: unknown, label: unknown): FakeOperand {
		if (!(o instanceof FakeOperand)) throw typeError(label, "Invalid input: not an MLOperand.");
		if (o._builder !== this) throw typeError(label, "Invalid input: Created from another builder.");
		return o;
	}

	#type(o: FakeOperand, name: string, op: string, arg: string, label: unknown): void {
		const types = this.#context._types(op, arg);
		if (!types.includes(o.dataType)) throw typeError(label, `Unsupported data type ${o.dataType} for argument ${name}, must be one of [${types.join(", ")}].`);
	}

	/** A descriptor of an input or a constant: of a data type this context takes. */
	#desc(desc: unknown, what: string): Desc {
		const d = checkDesc(desc, what), types = this.#context._types(undefined, "");
		if (!types.includes(d.dataType)) throw new TypeError(`[${what}] Unsupported data type ${d.dataType}, must be one of [${types.join(", ")}].`);
		return d;
	}

	#node(op: string, inputs: FakeOperand[], attrs: Record<string, unknown>, outs: Desc[]): FakeOperand[] {
		const node: Node = { op, inputs, attrs, outputs: [] };
		node.outputs = outs.map((d) => {
			const o = new FakeOperand(this, d);
			o._node = node;
			return o;
		});
		return node.outputs;
	}

	input(name: string, desc: object): MlOperandLike {
		this.#open("input");
		const o = new FakeOperand(this, this.#desc(desc, `input ${name}`));
		o._input = String(name);
		this.#inputs[String(name)] = o;
		return o;
	}

	constant(...args: unknown[]): MlOperandLike {
		this.#open("constant");
		if (typeof args[0] === "string") {
			const d = this.#desc({ dataType: args[0], shape: [] }, "constant");
			const o = new FakeOperand(this, d);
			o._constant = Float64Array.of(Number(args[1]));
			return o;
		}
		if (args[0] instanceof FakeTensor) throw new TypeError("Tensor-backed graph constants are not supported.");
		const d = this.#desc(args[0], "constant");
		const view = args[1] as ArrayBufferView;
		if (!view || !ArrayBuffer.isView(view)) throw new TypeError("Failed to execute 'constant' on 'MLGraphBuilder': parameter 2 is not a buffer.");
		const A = ARRAYS[d.dataType]!;
		if (view.byteLength !== count(d.shape) * A.BYTES_PER_ELEMENT) throw new TypeError(`[constant] The buffer's byte length (${view.byteLength}) doesn't match the expected byte length (${count(d.shape) * A.BYTES_PER_ELEMENT}).`);
		// A copy now, as constant() takes one at the call (the view may be unaligned).
		const bytes = new Uint8Array(view.byteLength);
		bytes.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
		const o = new FakeOperand(this, d);
		o._constant = toDoubles(new A(bytes.buffer));
		return o;
	}

	build(outputs: Record<string, MlOperandLike>): Promise<MlGraphLike> {
		return this.#context._later(() => {
			this.#open("build");
			const names = Object.keys(outputs);
			if (!names.length) throw new TypeError("Failed to execute 'build' on 'MLGraphBuilder': At least one output needs to be provided.");
			const outs: Record<string, FakeOperand> = {};
			for (const name of names) {
				const o = this.#mine(outputs[name], undefined);
				if (!o._node) throw new TypeError(`Failed to execute 'build' on 'MLGraphBuilder': The operand with name "${name}" is not an output operand.`);
				outs[name] = o;
			}
			this.#built = true;
			this.#context.stats.graphs++;
			return new FakeGraph(this.#inputs, outs, this.#context.device);
		});
	}

	#binary(op: string, a: unknown, b: unknown, options: Record<string, unknown> = {}, outType?: string): MlOperandLike {
		this.#open(op);
		const x = this.#mine(a, options.label), y = this.#mine(b, options.label);
		this.#type(x, "a", op, "a", options.label);
		this.#type(y, "b", op, "b", options.label);
		if (x.dataType !== y.dataType) throw typeError(options.label, `The data types of the inputs must match: ${x.dataType} and ${y.dataType}.`);
		return this.#node(op, [x, y], {}, [{ dataType: outType ?? x.dataType, shape: broadcastShape(x.shape, y.shape, options.label) }])[0]!;
	}

	#unary(op: string, a: unknown, options: Record<string, unknown> = {}, attrs: Record<string, unknown> = {}): MlOperandLike {
		this.#open(op);
		const x = this.#mine(a, options.label);
		this.#type(x, "input", op, "input", options.label);
		return this.#node(op, [x], attrs, [{ dataType: x.dataType, shape: [...x.shape] }])[0]!;
	}

	add(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("add", a, b, o); }
	sub(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("sub", a, b, o); }
	mul(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("mul", a, b, o); }
	div(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("div", a, b, o); }
	max(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("max", a, b, o); }
	min(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("min", a, b, o); }
	pow(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("pow", a, b, o); }
	equal(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("equal", a, b, o, "uint8"); }
	greater(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("greater", a, b, o, "uint8"); }
	lesser(a: unknown, b: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#binary("lesser", a, b, o, "uint8"); }
	abs(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("abs", a, o); }
	neg(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("neg", a, o); }
	ceil(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("ceil", a, o); }
	floor(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("floor", a, o); }
	roundEven(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("roundEven", a, o); }
	exp(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("exp", a, o); }
	log(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("log", a, o); }
	sqrt(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("sqrt", a, o); }
	sin(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("sin", a, o); }
	cos(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("cos", a, o); }
	tanh(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("tanh", a, o); }
	sigmoid(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("sigmoid", a, o); }
	relu(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("relu", a, o); }
	identity(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#unary("identity", a, o); }

	clamp(a: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		const lo = options.minValue, hi = options.maxValue;
		if (lo !== undefined && hi !== undefined && Number(lo) > Number(hi)) throw typeError(options.label, "The min value should be less than or equal to the max value.");
		return this.#unary("clamp", a, options, { minValue: lo, maxValue: hi });
	}

	cast(a: unknown, type: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("cast");
		const x = this.#mine(a, options.label);
		this.#type(x, "input", "cast", "input", options.label);
		if (!OPS.cast!.limits.output!.dataTypes.includes(String(type))) throw typeError(options.label, `Unsupported data type ${String(type)} for output, must be one of [${OPS.cast!.limits.output!.dataTypes.join(", ")}].`);
		return this.#node("cast", [x], {}, [{ dataType: String(type), shape: [...x.shape] }])[0]!;
	}

	reshape(a: unknown, newShape: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("reshape");
		const x = this.#mine(a, options.label);
		const d = checkDesc({ dataType: x.dataType, shape: newShape }, String(options.label ?? "reshape"));
		if (count(d.shape) !== count(x.shape)) throw typeError(options.label, `The element count of the new shape (${count(d.shape)}) should equal the input's (${count(x.shape)}).`);
		return this.#node("reshape", [x], {}, [d])[0]!;
	}

	where(condition: unknown, trueValue: unknown, falseValue: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("where");
		const c = this.#mine(condition, options.label), t = this.#mine(trueValue, options.label), f = this.#mine(falseValue, options.label);
		this.#type(c, "condition", "where", "condition", options.label);
		if (t.dataType !== f.dataType) throw typeError(options.label, "The data types of trueValue and falseValue must match.");
		const shape = broadcastShape(c.shape, broadcastShape(t.shape, f.shape, options.label), options.label);
		return this.#node("where", [c, t, f], {}, [{ dataType: t.dataType, shape }])[0]!;
	}

	softmax(a: unknown, axis: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("softmax");
		const x = this.#mine(a, options.label);
		this.#type(x, "input", "softmax", "input", options.label);
		if (!Number.isInteger(axis) || (axis as number) < 0 || (axis as number) >= x.shape.length) throw typeError(options.label, `The axis must be in the range [0, ${x.shape.length - 1}].`);
		return this.#node("softmax", [x], { axis }, [{ dataType: x.dataType, shape: [...x.shape] }])[0]!;
	}

	transpose(a: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("transpose");
		const x = this.#mine(a, options.label);
		const rank = x.shape.length;
		const perm = (options.permutation as number[] | undefined) ?? [...Array(rank).keys()].reverse();
		if (perm.length !== rank || [...perm].sort().join() !== [...Array(rank).keys()].join()) throw typeError(options.label, `The permutation must hold each of 0..${rank - 1} once.`);
		return this.#node("transpose", [x], { permutation: perm }, [{ dataType: x.dataType, shape: perm.map((p) => x.shape[p]!) }])[0]!;
	}

	concat(inputs: unknown, axis: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("concat");
		if (!Array.isArray(inputs) || !inputs.length) throw typeError(options.label, "The inputs should not be empty.");
		const xs = inputs.map((i) => this.#mine(i, options.label));
		const first = xs[0]!, ax = axis as number;
		if (!Number.isInteger(ax) || ax < 0 || ax >= first.shape.length) throw typeError(options.label, `The axis must be in the range [0, ${first.shape.length - 1}].`);
		const shape = [...first.shape];
		for (const x of xs.slice(1)) {
			if (x.dataType !== first.dataType || x.shape.length !== first.shape.length || x.shape.some((d, i) => i !== ax && d !== first.shape[i])) throw typeError(options.label, "All inputs must have the same data type and shape, except along the axis.");
			shape[ax]! += x.shape[ax]!;
		}
		return this.#node("concat", xs, { axis: ax }, [{ dataType: first.dataType, shape }])[0]!;
	}

	split(a: unknown, splits: unknown, options: Record<string, unknown> = {}): MlOperandLike[] {
		this.#open("split");
		const x = this.#mine(a, options.label);
		const axis = (options.axis as number | undefined) ?? 0;
		if (!Number.isInteger(axis) || axis < 0 || axis >= x.shape.length) throw typeError(options.label, `The axis must be in the range [0, ${x.shape.length - 1}].`);
		const size = x.shape[axis]!;
		let sizes: number[];
		if (typeof splits === "number") {
			if (!Number.isInteger(splits) || splits <= 0 || size % splits) throw typeError(options.label, "The dimension size of the input axis must be divisible by splits.");
			sizes = new Array<number>(splits).fill(size / splits);
		} else {
			sizes = [...(splits as number[])];
			if (sizes.reduce((s, n) => s + n, 0) !== size) throw typeError(options.label, "The sum of the splits must equal the dimension size of the input axis.");
		}
		return this.#node("split", [x], { axis }, sizes.map((n) => ({ dataType: x.dataType, shape: x.shape.map((d, i) => (i === axis ? n : d)) }))) as MlOperandLike[] as FakeOperand[];
	}

	slice(a: unknown, starts: unknown, sizes: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("slice");
		const x = this.#mine(a, options.label);
		const st = starts as number[], sz = sizes as number[], steps = (options.strides as number[] | undefined) ?? x.shape.map(() => 1);
		if (!Array.isArray(st) || !Array.isArray(sz) || st.length !== x.shape.length || sz.length !== x.shape.length) throw typeError(options.label, "The lengths of starts and sizes must equal the rank of the input.");
		const shape = sz.map((n, d) => {
			if (!Number.isInteger(st[d]) || !Number.isInteger(n) || st[d]! < 0 || n <= 0 || st[d]! + n > x.shape[d]!) throw typeError(options.label, `For dimension (${d}): the starting index and size must lie within the input.`);
			return Math.ceil(n / steps[d]!);
		});
		return this.#node("slice", [x], { starts: st, strides: steps }, [{ dataType: x.dataType, shape }])[0]!;
	}

	reverse(a: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("reverse");
		const x = this.#mine(a, options.label);
		const axes = (options.axes as number[] | undefined) ?? [...Array(x.shape.length).keys()];
		if (!Array.isArray(axes) || axes.some((ax) => !Number.isInteger(ax) || ax < 0 || ax >= x.shape.length) || new Set(axes).size !== axes.length)
			throw typeError(options.label, `The values in axes must be in the range [0, ${x.shape.length - 1}], each once.`);
		return this.#node("reverse", [x], { axes }, [{ dataType: x.dataType, shape: [...x.shape] }])[0]!;
	}

	quantizeLinear(a: unknown, scale: unknown, zeroPoint: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		return this.#quantize("quantizeLinear", a, scale, zeroPoint, options);
	}

	dequantizeLinear(a: unknown, scale: unknown, zeroPoint: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		return this.#quantize("dequantizeLinear", a, scale, zeroPoint, options);
	}

	#quantize(op: string, a: unknown, scale: unknown, zeroPoint: unknown, options: Record<string, unknown>): MlOperandLike {
		this.#open(op);
		const x = this.#mine(a, options.label), s = this.#mine(scale, options.label), z = this.#mine(zeroPoint, options.label);
		this.#type(x, "input", op, "input", options.label);
		this.#type(s, "scale", op, "scale", options.label);
		this.#type(z, "zeroPoint", op, "zeroPoint", options.label);
		if (op === "dequantizeLinear" && x.dataType !== z.dataType) throw typeError(options.label, "The data type of input and zeroPoint must be the same.");
		// (as Chromium has it: the ranks equal, each dimension the input's or 1)
		for (const [what, v] of [["scale", s], ["zeroPoint", z]] as const) {
			if (v.shape.length !== x.shape.length) throw typeError(options.label, `The rank of ${what} is not equal to the rank of input.`);
			if (v.shape.some((d, i) => d !== 1 && d !== x.shape[i])) throw typeError(options.label, `The shape of ${what} is not broadcastable to the shape of input.`);
		}
		return this.#node(op, [x, s, z], {}, [{ dataType: op === "quantizeLinear" ? z.dataType : "float32", shape: [...x.shape] }])[0]!;
	}

	pad(a: unknown, beginningPadding: unknown, endingPadding: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("pad");
		const x = this.#mine(a, options.label);
		this.#type(x, "input", "pad", "input", options.label);
		const begin = beginningPadding as number[], end = endingPadding as number[], mode = String(options.mode ?? "constant");
		if (!Array.isArray(begin) || !Array.isArray(end) || begin.length !== x.shape.length || end.length !== x.shape.length) throw typeError(options.label, "The lengths of the paddings must equal the rank of the input.");
		if (!["constant", "edge", "reflection"].includes(mode)) throw typeError(options.label, `Failed to read the 'mode' property from 'MLPadOptions': The provided value '${mode}' is not a valid enum value of type MLPaddingMode.`);
		if (mode === "reflection" && x.shape.some((d, i) => begin[i]! >= d || end[i]! >= d)) throw typeError(options.label, "The padding must be less than the dimension size for reflection mode.");
		return this.#node("pad", [x], { begin, mode, value: options.value }, [{ dataType: x.dataType, shape: x.shape.map((d, i) => d + begin[i]! + end[i]!) }])[0]!;
	}

	#reduce(op: string, a: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open(op);
		const x = this.#mine(a, options.label);
		this.#type(x, "input", op, "input", options.label);
		const axes = (options.axes as number[] | undefined) ?? [...Array(x.shape.length).keys()];
		for (const ax of axes) if (!Number.isInteger(ax) || ax < 0 || ax >= x.shape.length) throw typeError(options.label, `The values in axes must be in the range [0, ${x.shape.length - 1}].`);
		const shape = options.keepDimensions ? x.shape.map((d, i) => (axes.includes(i) ? 1 : d)) : x.shape.filter((_d, i) => !axes.includes(i));
		return this.#node(op, [x], { axes }, [{ dataType: x.dataType, shape }])[0]!;
	}

	reduceSum(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#reduce("reduceSum", a, o); }
	reduceMean(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#reduce("reduceMean", a, o); }
	reduceMax(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#reduce("reduceMax", a, o); }
	reduceMin(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#reduce("reduceMin", a, o); }

	argMax(a: unknown, axis: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("argMax");
		const x = this.#mine(a, options.label);
		const ax = axis as number, type = String(options.outputDataType ?? "int32");
		if (!Number.isInteger(ax) || ax < 0 || ax >= x.shape.length) throw typeError(options.label, `The axis must be in the range [0, ${x.shape.length - 1}].`);
		if (!["int32", "int64"].includes(type)) throw typeError(options.label, `Unsupported data type ${type} for output, must be one of [int32, int64].`);
		const shape = options.keepDimensions ? x.shape.map((d, i) => (i === ax ? 1 : d)) : x.shape.filter((_d, i) => i !== ax);
		return this.#node("argMax", [x], { axis: ax }, [{ dataType: type, shape }])[0]!;
	}

	matmul(a: unknown, b: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("matmul");
		const x = this.#mine(a, options.label), y = this.#mine(b, options.label);
		this.#type(x, "a", "matmul", "a", options.label);
		this.#type(y, "b", "matmul", "b", options.label);
		if (x.shape.length !== 2 || y.shape.length !== 2) throw typeError(options.label, "Unsupported rank for argument a or b, must be 2.");
		if (x.shape[1] !== y.shape[0]) throw typeError(options.label, `The number of columns (${x.shape[1]}) in the first matrix isn't equal to the number of rows (${y.shape[0]}) in the second matrix.`);
		return this.#node("matmul", [x, y], {}, [{ dataType: x.dataType, shape: [x.shape[0]!, y.shape[1]!] }])[0]!;
	}

	gemm(a: unknown, b: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("gemm");
		const x = this.#mine(a, options.label), y = this.#mine(b, options.label);
		this.#type(x, "a", "gemm", "a", options.label);
		this.#type(y, "b", "gemm", "b", options.label);
		if (x.shape.length !== 2 || y.shape.length !== 2) throw typeError(options.label, "Unsupported rank for argument a or b, must be 2.");
		const [an, ak] = options.aTranspose ? [x.shape[1]!, x.shape[0]!] : [x.shape[0]!, x.shape[1]!];
		const [bk, bm] = options.bTranspose ? [y.shape[1]!, y.shape[0]!] : [y.shape[0]!, y.shape[1]!];
		if (ak !== bk) throw typeError(options.label, `The number of columns (${ak}) in the first matrix isn't equal to the number of rows (${bk}) in the second matrix.`);
		const ins = [x, y];
		if (options.c !== undefined) {
			const c = this.#mine(options.c, options.label);
			broadcastShape(c.shape, [an, bm], options.label);
			ins.push(c);
		}
		return this.#node("gemm", ins, { aTranspose: options.aTranspose, bTranspose: options.bTranspose, alpha: options.alpha, beta: options.beta }, [{ dataType: x.dataType, shape: [an, bm] }])[0]!;
	}

	conv2d(input: unknown, filter: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open("conv2d");
		const x = this.#mine(input, options.label), f = this.#mine(filter, options.label);
		this.#type(x, "input", "conv2d", "input", options.label);
		this.#type(f, "filter", "conv2d", "filter", options.label);
		if (x.shape.length !== 4 || f.shape.length !== 4) throw typeError(options.label, "Unsupported rank for argument input or filter, must be 4.");
		const inputLayout = String(options.inputLayout ?? "nchw"), filterLayout = String(options.filterLayout ?? "oihw");
		if (!["nchw", "nhwc"].includes(inputLayout)) throw typeError(options.label, `'${inputLayout}' is not a valid enum value of type MLInputOperandLayout.`);
		if (!["oihw", "hwio", "ohwi", "ihwo"].includes(filterLayout)) throw typeError(options.label, `'${filterLayout}' is not a valid enum value of type MLConv2dFilterOperandLayout.`);
		const [, hA, wA, cA] = layoutAxes(inputLayout);
		const groups = (options.groups as number | undefined) ?? 1;
		const [sh, sw] = pair(options.strides, [1, 1], "strides", options.label), [dh, dw] = pair(options.dilations, [1, 1], "dilations", options.label);
		const [pt, pb, pl, pr] = quad(options.padding, options.label);
		const oc = f.shape[filterLayout.indexOf("o")]!, kh = f.shape[filterLayout.indexOf("h")]!, kw = f.shape[filterLayout.indexOf("w")]!, ic = f.shape[filterLayout.indexOf("i")]!;
		const h = x.shape[hA]!, w = x.shape[wA]!, c = x.shape[cA]!;
		if (!Number.isInteger(groups) || groups <= 0 || c % groups || oc % groups) throw typeError(options.label, "The groups must divide the input and output channels.");
		if (ic !== c / groups) throw typeError(options.label, "The groups is invalid.");
		const oh = Math.floor((h + pt + pb - (dh * (kh - 1) + 1)) / sh) + 1, ow = Math.floor((w + pl + pr - (dw * (kw - 1) + 1)) / sw) + 1;
		if (oh <= 0 || ow <= 0) throw typeError(options.label, "The effective filter is larger than the padded input.");
		const ins = [x, f];
		if (options.bias !== undefined) {
			const b = this.#mine(options.bias, options.label);
			if (b.shape.length !== 1 || b.shape[0] !== oc) throw typeError(options.label, `The bias shape should be [${oc}].`);
			ins.push(b);
		}
		const shape = [x.shape[0]!, 0, 0, 0];
		shape[hA] = oh;
		shape[wA] = ow;
		shape[cA] = oc;
		const conv: Conv = { n: x.shape[0]!, h, w, c, oh, ow, oc, kh, kw, nhwc: inputLayout === "nhwc" };
		return this.#node("conv2d", ins, { conv, strides: [sh, sw], dilations: [dh, dw], padding: [pt, pb, pl, pr], groups, filterLayout }, [{ dataType: x.dataType, shape }])[0]!;
	}

	#pool(op: string, input: unknown, options: Record<string, unknown> = {}): MlOperandLike {
		this.#open(op);
		const x = this.#mine(input, options.label);
		this.#type(x, "input", op, "input", options.label);
		if (x.shape.length !== 4) throw typeError(options.label, "Unsupported rank for argument input, must be 4.");
		const layout = String(options.layout ?? "nchw");
		const [, hA, wA] = layoutAxes(layout);
		const window = pair(options.windowDimensions, [x.shape[hA]!, x.shape[wA]!], "windowDimensions", options.label);
		const st = pair(options.strides, [1, 1], "strides", options.label), pad = quad(options.padding, options.label);
		const shape = [...x.shape];
		shape[hA] = Math.floor((x.shape[hA]! + pad[0] + pad[1] - window[0]) / st[0]) + 1;
		shape[wA] = Math.floor((x.shape[wA]! + pad[2] + pad[3] - window[1]) / st[1]) + 1;
		if (shape[hA]! <= 0 || shape[wA]! <= 0) throw typeError(options.label, "The window is larger than the padded input.");
		return this.#node(op, [x], { layout, windowDimensions: window, strides: st, padding: pad }, [{ dataType: x.dataType, shape }])[0]!;
	}

	averagePool2d(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#pool("averagePool2d", a, o); }
	maxPool2d(a: unknown, o?: Record<string, unknown>): MlOperandLike { return this.#pool("maxPool2d", a, o); }
}

/** createKernel's `nn` option for the fake: `{ nn: fakeNn() }`. */
export function fakeNn(opts: FakeMlOptions = {}): { ml: FakeMl; builder: typeof FakeGraphBuilder; describe: string } {
	const without = (opts.without ?? []).filter((op) => OPS[op]);
	return { ml: new FakeMl(opts), builder: without.length ? builderWithout(without) : FakeGraphBuilder, describe: `FakeMl (JavaScript, ${Object.keys(OPS).length - without.length} operations)` };
}

/**
 * A builder class that lacks some operations, as a browser's does: not a
 * subclass (the methods would still be up its prototype chain, where
 * nn.ts finds an operation), but one whose own methods hand the others to
 * a FakeGraphBuilder it holds.
 */
function builderWithout(without: readonly string[]): typeof FakeGraphBuilder {
	const drop = new Set(without);
	type Held = { _b: Record<string, (...args: unknown[]) => unknown> };
	const Shaped = function (this: Held, context: MlContextLike) {
		Object.defineProperty(this, "_b", { value: new FakeGraphBuilder(context) });
	};
	for (const k of Object.getOwnPropertyNames(FakeGraphBuilder.prototype)) {
		if (k === "constructor" || drop.has(k)) continue;
		Object.defineProperty(Shaped.prototype, k, { value(this: Held, ...args: unknown[]) { return this._b[k]!(...args); }, writable: true, configurable: true });
	}
	return Shaped as unknown as typeof FakeGraphBuilder;
}
