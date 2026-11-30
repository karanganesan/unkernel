// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// A neural network accelerator for the guest on the browser's WebNN: the
// host side of kwnn (a compute accelerator device in the kernel,
// drivers/accel/kwnn.c: /dev/accel/accel0 while this side can make a WebNN
// context, and at no other time). nn/PROTOCOL.md is the contract with the
// guest's library; .agents/nn.md has the design and the measurements.
//
// Two parts, on the kernel's thread (inline, and in the kernel's worker in
// worker mode, where navigator.ml is too and the guest's memory lies):
//  - NnDevice, the kernel's end: the wasm_driver_nn_* imports (none
//    suspends) and IRQ 15. It reads each job's struct at submit (the
//    command stream, and for every buffer the segments of guest memory the
//    kernel holds for the job), keeps the finished jobs for the kernel's
//    reap, and is the only code here that touches guest memory: it gives
//    views of a job's buffers while the job is alive, and nothing after its
//    file closed.
//  - NnHost, WebNN's end and the API (`vm.nn`): a probe that decides
//    whether the guest has the device at all (a context made and destroyed:
//    no navigator.ml, or a refused createContext(), is no device), one
//    MLContext per open file made with the options the guest sent, and the
//    jobs: JSON messages run in order, each a WebNN call.
//
// Nothing here names an operation, a data type or a context option. A
// "call" message is builder[name](...args) for any name that is an own
// method of the builder other than its constructor, build, input and
// constant, so an operation a browser adds works at once; each data type's
// size is what a tensor of it reads back; opSupportLimits() goes to the
// guest as it is; context options pass through unread.
//
// Guest memory: a job's READ buffers (constants, tensor writes) are read
// when their message runs, which is inside the submit import unless an
// earlier message is still waiting on a promise; WebNN copies at those
// calls. A buffer of one segment goes to WebNN as a view, with no copy
// here; one of several is gathered first. A WRITE buffer (a tensor read)
// of one segment is the read's own destination: the browser writes the
// tensor's bytes into the guest's memory itself (readTensor()'s
// outputData), with no copy and no buffer here; one of several is read
// into a spare buffer and scattered. The kernel holds every buffer's
// pages from the submit until it has reaped the job, also after the job's
// file was closed or the device went, and this side completes every job
// it took exactly once, and only once nothing is writing its buffers
// any more: that is the whole rule that keeps the browser's late writes
// off memory the guest has given to something else.
//
// Snapshots keep nothing: a restored kernel's driver fails what was in
// flight and takes the attach state from this (new) host.

import type { FakeMlOptions } from "./nn-fake.ts";

const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

/** Spare buffers kept for tensor reads into buffers of several segments, and their bytes in all. */
/** Commands up to this many bytes are kept to be recognized when they come again. */
const CMD_KEPT = 512;
const SPARE_MAX = 4;
const SPARE_MAX_BYTES = 64 << 20;

/** IRQ bit for the accelerator (WASM_IRQ_NN). */
export const IRQ_NN = 15;

/** wasm_driver_nn_status(): the level, then events the read clears. */
export const NN_ST_ATTACHED = 1 << 0;
export const NN_EV_DONE = 1 << 8;
export const NN_EV_CHANGE = 1 << 9;

/** struct kwnn_hbuf flags. */
export const NN_BUF_READ = 1 << 0;
export const NN_BUF_WRITE = 1 << 1;

/** The interface version in struct kwnn_hinfo, and the command stream's (nn/PROTOCOL.md). */
export const NN_HOST_VERSION = 1;
export const NN_STREAM_VERSION = 1;

/** Bytes of struct kwnn_hjob, kwnn_hbuf, kwnn_hseg, kwnn_hdone and of struct kwnn_hinfo before its text. */
export const NN_HJOB_SIZE = 48;
export const NN_HBUF_SIZE = 24;
export const NN_HSEG_SIZE = 16;
export const NN_HDONE_SIZE = 16;
export const NN_HINFO_SIZE = 16;

/** What one job may carry (struct kwnn_hinfo: the kernel refuses more). */
export const NN_MAX_CMD = 4 << 20;
export const NN_MAX_BUFS = 4096;
export const NN_MAX_REPLY = 1 << 20;

const ENODEV = 19, EINVAL = 22, EIO = 5, EBUSY = 16, EPROTO = 71, ECANCELED = 125;

// ---------------------------------------------------------------------------
// WebNN, as far as this file uses it (the SDK's TypeScript has no WebNN types).

export interface MlTensorLike {
	destroy?(): void;
}
export interface MlOperandLike {
	readonly dataType: string;
	readonly shape: readonly number[];
}
export interface MlGraphLike {
	readonly devices?: readonly string[];
	destroy?(): void;
}
export interface MlContextLike {
	opSupportLimits(): Record<string, unknown>;
	createTensor(desc: object): Promise<MlTensorLike>;
	createConstantTensor?(desc: object, data: ArrayBufferView): Promise<MlTensorLike>;
	writeTensor(tensor: MlTensorLike, data: ArrayBufferView): void;
	/** With `outputData` the bytes go there, when the promise resolves. */
	readTensor(tensor: MlTensorLike, outputData?: ArrayBufferView): Promise<ArrayBuffer | undefined | void>;
	dispatch(graph: MlGraphLike, inputs: Record<string, MlTensorLike>, outputs: Record<string, MlTensorLike>): void;
	destroy(): void;
	readonly lost?: Promise<{ message?: string } | undefined>;
	readonly accelerated?: boolean;
}
export interface MlBuilderLike {
	input(name: string, desc: object): MlOperandLike;
	constant(...args: unknown[]): MlOperandLike;
	build(outputs: Record<string, MlOperandLike>): Promise<MlGraphLike>;
}
/** navigator.ml's shape. */
export interface MlLike {
	createContext(options?: object): Promise<MlContextLike>;
}
export type MlBuilderCtor = new (context: MlContextLike) => MlBuilderLike;

// ---------------------------------------------------------------------------
// The kernel's end.

/** A buffer of a job: the segments of guest memory the kernel holds for it. */
export interface NnBuf {
	flags: number;
	size: number;
	segs: Array<[addr: number, len: number]>;
}

/** A job as the kernel handed it over. */
export interface NnJob {
	ctx: number;
	id: number;
	/** The command stream, copied out at submit. */
	cmd: string;
	/**
	 * Where the command's parsed messages are kept when the same bytes may
	 * come again (a program's compute, frame after frame): the job that
	 * parses fills it, the next with the same command reads it. Nothing
	 * writes to a message. `quick`: the messages as NnHost runs them when
	 * they are all `compute` (null: they are not).
	 */
	parsed?: { msgs: unknown; quick?: unknown };
	bufs: NnBuf[];
	replyAt: number;
	replyMax: number;
	/** False once it was completed: nothing of it is written or run any more. */
	alive: boolean;
	/** Reads the browser itself is still writing into its buffers. */
	direct: number;
	/** The status to complete it with once `direct` is 0 (abort()), or undefined. */
	aborted: number | undefined;
	/** When the submit import returned (performance.now()). */
	at: number;
}

/** What NnDevice asks of WebNN's end. */
export interface NnEnd {
	/** A file was opened: 0, or a negative errno. */
	open(ctx: number): number;
	/** Its file was released: its context goes; its jobs are the device's to end (abortAll()). */
	close(ctx: number): void;
	/** A job; it ends with device.complete() or abort(). 0, or a negative errno (then neither follows). */
	submit(job: NnJob): number;
}

export interface NnDeviceStats {
	submitted: number;
	completed: number;
	/** Jobs ended before their end: their file closed, or the device went. */
	aborted: number;
	bytesRead: number;
	bytesWritten: number;
	/** Buffers given to WebNN as a view on guest memory (to read, or as a tensor read's destination), and gathered or scattered through a copy. */
	views: number;
	copies: number;
	/** Segments of all buffers (one each when the guest's pages are adjacent). */
	segments: number;
	/** Time (ms) inside the submit import, from its return to the job's completion, and from there to the kernel's reap. */
	submitMs: number;
	flightMs: number;
	reapMs: number;
	/** Time (ms) gathering and scattering buffers of several segments. */
	copyMs: number;
}

export interface NnDeviceOptions {
	enabled?: boolean;
	/** Does the kernel have the kwnn driver (its module imports wasm_driver_nn_init)? Default: it does. */
	driver?: boolean;
	memory: () => WebAssembly.Memory;
	raise: () => void;
}

interface Done {
	ctx: number;
	job: number;
	status: number;
	replyLen: number;
	at: number;
}

/** The kernel's end of kwnn: imports, IRQ 15, jobs between submit and reap. */
export class NnDevice {
	readonly enabled: boolean;
	/** Did the kernel ask (wasm_driver_nn_init)? False for a kernel without kwnn. */
	probed = false;
	/**
	 * Why this kernel can have no device whatever the host has, or null: it
	 * has no kwnn driver, or it is a machine saved without the accelerator
	 * (createKernel({ restore })), whose driver never asked for one and
	 * will not ask now. WebNN's end then makes no context.
	 */
	without: string | null;
	end: NnEnd | undefined;
	stats: NnDeviceStats = { submitted: 0, completed: 0, aborted: 0, bytesRead: 0, bytesWritten: 0, views: 0, copies: 0, segments: 0, submitMs: 0, flightMs: 0, reapMs: 0, copyMs: 0 };
	#attached = false;
	/** Has WebNN's end said yet whether there is a device? Its first word is an event either way. */
	#settled = false;
	/** What the host is (attached), or why there is none: the text of struct kwnn_hinfo. */
	#text = "";
	#events = 0;
	/** By ctx * 2^32 + id. */
	#jobs = new Map<number, NnJob>();
	/** The memory's buffer and views on all of it, made again when the memory grows. */
	#buf: ArrayBufferLike | undefined;
	#mem8!: Uint8Array;
	#dv!: DataView;
	/** The last short command: its bytes, its text and its parsed messages (NnJob.parsed). */
	#lastCmd: { bytes: Uint8Array; text: string; parsed: { msgs: unknown } } | undefined;
	#done: Done[] = [];
	/** Where buffers of several segments are gathered: one, grown as needed, since WebNN copies at its calls. */
	#gather: Uint8Array | undefined;
	#memory: () => WebAssembly.Memory;
	#raise: () => void;

	constructor(opts: NnDeviceOptions) {
		this.enabled = !!opts.enabled;
		this.without = opts.driver === false ? "this kernel has no kwnn driver" : null;
		this.#memory = opts.memory;
		this.#raise = opts.raise;
	}

	get attached(): boolean {
		return this.#attached;
	}

	/** Jobs the kernel has given and not yet reaped. */
	get inFlight(): number {
		return this.#jobs.size;
	}

	/** WebNN's end: a context can be made (`text` says on what). The kernel registers its device. */
	attach(text: string): void {
		const change = !this.#attached || !this.#settled;
		this.#text = text;
		this.#attached = true;
		this.#settled = true;
		if (!change) return;
		this.#events |= NN_EV_CHANGE;
		this.#raise();
	}

	/**
	 * WebNN's end: none can be made (`why`, which the kernel logs once). The
	 * kernel unplugs its device, if it had one; jobs in flight end with
	 * -ENODEV.
	 */
	detach(why: string): void {
		const change = this.#attached || !this.#settled;
		this.#text = why;
		this.#attached = false;
		this.#settled = true;
		for (const j of [...this.#jobs.values()]) this.abort(j, -ENODEV);
		if (!change) return;
		this.#events |= NN_EV_CHANGE;
		this.#raise();
	}

	#u8(): Uint8Array {
		const buf = this.#memory().buffer;
		if (buf !== this.#buf) {
			this.#buf = buf;
			this.#mem8 = new Uint8Array(buf);
			this.#dv = new DataView(buf);
		}
		return this.#mem8;
	}

	/**
	 * A READ buffer's bytes: a view on guest memory when it is one segment,
	 * else gathered. Valid until the caller yields or asks for another
	 * buffer: what it is passed to must copy it at once, as WebNN does.
	 * undefined once the job is no longer alive.
	 */
	bytes(job: NnJob, index: number): Uint8Array | undefined {
		const b = job.bufs[index];
		if (!job.alive || !b || !(b.flags & NN_BUF_READ)) return undefined;
		const mem = this.#u8();
		this.stats.bytesRead += b.size;
		if (b.segs.length === 1) {
			this.stats.views++;
			const [addr, len] = b.segs[0]!;
			return mem.subarray(addr, addr + Math.min(len, b.size));
		}
		this.stats.copies++;
		const t0 = performance.now();
		if (!this.#gather || this.#gather.length < b.size) this.#gather = new Uint8Array(b.size);
		const out = this.#gather.subarray(0, b.size);
		// (a large one is not kept for the small ones after it)
		if (this.#gather.length > SPARE_MAX_BYTES) this.#gather = undefined;
		let n = 0;
		for (const [addr, len] of b.segs) {
			const take = Math.min(len, b.size - n);
			out.set(mem.subarray(addr, addr + take), n);
			n += take;
			if (n >= b.size) break;
		}
		this.stats.copyMs += performance.now() - t0;
		return out;
	}

	/**
	 * A WRITE buffer of one segment, as the destination of a tensor read: the
	 * view on guest memory, with the job marked as written to until settled()
	 * is called for it, once. undefined for a buffer of several segments (the
	 * caller reads into memory of its own and calls fill()), or of another
	 * size than `size`.
	 */
	direct(job: NnJob, index: number, size: number): Uint8Array | undefined {
		const b = job.bufs[index];
		if (!job.alive || !b || !(b.flags & NN_BUF_WRITE) || b.size !== size || b.segs.length !== 1) return undefined;
		const [addr] = b.segs[0]!;
		job.direct++;
		this.stats.views++;
		this.stats.bytesWritten += size;
		return this.#u8().subarray(addr, addr + size);
	}

	/** A read into direct()'s view has ended (resolved or rejected): nothing of it is written any more. */
	settled(job: NnJob): void {
		if (--job.direct === 0 && job.aborted !== undefined) this.#end(job, job.aborted);
	}

	/** Fill a WRITE buffer from `data`; false when the job is gone or the sizes differ. */
	fill(job: NnJob, index: number, data: Uint8Array): boolean {
		const b = job.bufs[index];
		if (!job.alive || !b || !(b.flags & NN_BUF_WRITE) || data.length !== b.size) return false;
		const mem = this.#u8();
		const t0 = performance.now();
		let n = 0;
		for (const [addr, len] of b.segs) {
			const take = Math.min(len, b.size - n);
			mem.set(data.subarray(n, n + take), addr);
			n += take;
			if (n >= b.size) break;
		}
		this.stats.copyMs += performance.now() - t0;
		this.stats.bytesWritten += b.size;
		if (b.segs.length > 1) this.stats.copies++;
		return true;
	}

	/**
	 * WebNN's end: `job` finished with `status` (0, or a negative errno for
	 * what no reply can say) and `reply` (UTF-8 JSON, which must fit: a
	 * longer one is the caller's to shorten), with all of its reads settled.
	 * Nothing happens for a job that is no longer alive.
	 */
	complete(job: NnJob, status: number, reply?: Uint8Array): void {
		if (!job.alive) return;
		let replyLen = 0;
		if (reply && reply.length <= job.replyMax) {
			this.#u8().set(reply, job.replyAt);
			replyLen = reply.length;
		} else if (reply) status = status || -EPROTO;
		this.#end(job, status, replyLen);
	}

	/**
	 * End `job` before its end, with `status`: at once, or, while the browser
	 * is still writing into its buffers, when that has settled. No more of
	 * it runs (its messages check `alive`).
	 */
	abort(job: NnJob, status: number): void {
		if (!job.alive) return;
		job.alive = false;
		this.stats.aborted++;
		if (job.direct) job.aborted = status;
		else this.#end(job, status);
	}

	/** abort() every job of a file. */
	abortAll(ctx: number, status: number): void {
		for (const j of [...this.#jobs.values()]) if (j.ctx === ctx) this.abort(j, status);
	}

	/** Hand `job` back to the kernel: from here on nothing of it is touched. */
	#end(job: NnJob, status: number, replyLen = 0): void {
		job.alive = false;
		job.aborted = undefined;
		if (!this.#jobs.delete(job.ctx * 0x100000000 + job.id)) return;
		this.stats.completed++;
		const now = performance.now();
		this.stats.flightMs += now - job.at;
		if (this.#done.push({ ctx: job.ctx, job: job.id, status, replyLen, at: now }) === 1) {
			this.#events |= NN_EV_DONE;
			this.#raise();
		}
	}

	imports(): Record<string, unknown> {
		return {
			wasm_driver_nn_init: (): number => {
				this.probed = true;
				return this.enabled ? 1 : -ENODEV;
			},
			wasm_driver_nn_status: (): number => {
				const s = (this.#attached ? NN_ST_ATTACHED : 0) | this.#events;
				this.#events = 0;
				return s;
			},
			wasm_driver_nn_info: (buf: number | bigint, max: number): number => {
				// Nothing to say before WebNN's end has decided.
				if (!this.#settled) return 0;
				const text = textEncoder.encode(this.#text);
				const room = max >>> 0;
				if (room < NN_HINFO_SIZE + 1) return -EINVAL;
				const mem = this.#u8();
				const at = Number(buf);
				const dv = new DataView(mem.buffer, at, NN_HINFO_SIZE);
				dv.setUint32(0, NN_HOST_VERSION, true);
				dv.setUint32(4, NN_MAX_CMD, true);
				dv.setUint32(8, NN_MAX_BUFS, true);
				dv.setUint32(12, NN_MAX_REPLY, true);
				const n = Math.min(text.length, room - NN_HINFO_SIZE - 1);
				mem.set(text.subarray(0, n), at + NN_HINFO_SIZE);
				mem[at + NN_HINFO_SIZE + n] = 0;
				return NN_HINFO_SIZE + n + 1;
			},
			wasm_driver_nn_open: (ctx: number): number => {
				if (!this.#attached || !this.end) return -ENODEV;
				return this.end.open(ctx >>> 0);
			},
			wasm_driver_nn_close: (ctx: number): void => {
				ctx >>>= 0;
				// Its jobs end now, or as soon as the browser has stopped writing their buffers; the kernel reaps them all the same.
				this.abortAll(ctx, -ECANCELED);
				this.end?.close(ctx);
			},
			wasm_driver_nn_submit: (ptr: number | bigint): number => {
				if (!this.#attached || !this.end) return -ENODEV;
				const t0 = performance.now();
				const mem = this.#u8(), dv = this.#dv;
				const at = Number(ptr);
				const ctx = dv.getUint32(at, true), id = dv.getUint32(at + 4, true);
				const cmdAt = u64(dv, at + 8), cmdLen = dv.getUint32(at + 16, true);
				const nbufs = dv.getUint32(at + 20, true), bufsAt = u64(dv, at + 24);
				const replyAt = u64(dv, at + 32), replyMax = dv.getUint32(at + 40, true);
				if (cmdLen > NN_MAX_CMD || nbufs > NN_MAX_BUFS || replyMax > NN_MAX_REPLY) return -EINVAL;
				const key = ctx * 0x100000000 + id;
				if (this.#jobs.has(key)) return -EBUSY;
				const bufs: NnBuf[] = [];
				for (let i = 0; i < nbufs; i++) {
					const o = bufsAt + i * NN_HBUF_SIZE;
					const segsAt = u64(dv, o), nsegs = dv.getUint32(o + 8, true);
					const flags = dv.getUint32(o + 12, true), size = u64(dv, o + 16);
					const segs: Array<[number, number]> = [];
					let total = 0;
					for (let s = 0; s < nsegs; s++) {
						const addr = u64(dv, segsAt + s * NN_HSEG_SIZE), len = u64(dv, segsAt + s * NN_HSEG_SIZE + 8);
						segs.push([addr, len]);
						total += len;
					}
					if (total < size) return -EINVAL;
					this.stats.segments += nsegs;
					bufs.push({ flags, size, segs });
				}
				// The command: the last one's text and messages where the bytes are the same, else a copy decoded
				// (TextDecoder may refuse a shared memory's view, and the kernel reuses the bytes).
				let last = this.#lastCmd;
				if (last && last.bytes.length === cmdLen) {
					const b = last.bytes;
					for (let i = 0; i < cmdLen; i++) {
						if (mem[cmdAt + i] !== b[i]) {
							last = undefined;
							break;
						}
					}
				} else last = undefined;
				if (!last) {
					const bytes = mem.slice(cmdAt, cmdAt + cmdLen);
					last = { bytes, text: textDecoder.decode(bytes), parsed: { msgs: undefined } };
					if (cmdLen <= CMD_KEPT) this.#lastCmd = last;
				}
				const job: NnJob = { ctx, id, cmd: last.text, parsed: last.parsed, bufs, replyAt, replyMax, alive: true, direct: 0, aborted: undefined, at: t0 };
				this.#jobs.set(key, job);
				const r = this.end.submit(job);
				if (r) {
					job.alive = false;
					this.#jobs.delete(key);
					return r;
				}
				this.stats.submitted++;
				// (a job that ended during the call counted its flight from t0: take the call's time off again)
				const now = performance.now();
				this.stats.submitMs += now - t0;
				if (this.#jobs.has(key)) job.at = now;
				else this.stats.flightMs -= now - t0;
				return 0;
			},
			wasm_driver_nn_reap: (ptr: number | bigint, max: number): number => {
				const n = Math.min(max >>> 0, this.#done.length);
				if (!n) return 0;
				this.#u8();
				const dv = this.#dv, at = Number(ptr);
				// (all of them, the usual case, without a second list)
				const batch = n === this.#done.length ? this.#done : this.#done.splice(0, n);
				if (batch === this.#done) this.#done = [];
				const now = performance.now();
				for (let i = 0; i < n; i++) {
					const d = batch[i]!, o = at + i * NN_HDONE_SIZE;
					this.stats.reapMs += now - d.at;
					dv.setUint32(o, d.ctx, true);
					dv.setUint32(o + 4, d.job, true);
					dv.setInt32(o + 8, d.status, true);
					dv.setUint32(o + 12, d.replyLen, true);
				}
				if (this.#done.length) {
					this.#events |= NN_EV_DONE;
					this.#raise();
				}
				return n;
			},
		};
	}

	/** At the snapshot point: nothing of WebNN's can be kept. */
	saveState(): NnSnapshot {
		return { attached: this.#attached };
	}

	/**
	 * A restored kernel (loadSnapshot): it does not ask for init again. Its
	 * restore notifier fails what was in flight and reads the status, so a
	 * change event makes it take this host's state.
	 */
	restoreState(_s: NnSnapshot): void {
		this.probed = true;
		this.#events |= NN_EV_CHANGE;
		this.#raise();
	}
}

/** The device in a snapshot: whether the saved machine had it attached (the new host decides anew). */
export interface NnSnapshot {
	attached: boolean;
}

// ---------------------------------------------------------------------------
// WebNN's end.

/** createKernel's `nn` option. */
export interface NnOptions {
	/**
	 * navigator.ml, or anything of its shape (nn-fake.ts's FakeMl in tests
	 * and the CLI). Default: this thread's navigator.ml; without one there
	 * is no device.
	 */
	ml?: MlLike;
	/** The MLGraphBuilder constructor that goes with `ml`. Default: globalThis.MLGraphBuilder. */
	builder?: MlBuilderCtor;
	/**
	 * The SDK's reference WebNN in JavaScript (nn-fake.ts) in place of `ml`:
	 * true, or its options. For tests, and for Node, which has no WebNN. It
	 * is made on the kernel's thread, so unlike `ml` it works in worker mode.
	 */
	fake?: boolean | FakeMlOptions;
	/**
	 * MLContextOptions for a guest program that sends none, passed to
	 * createContext() as they are. Which member asks for a GPU or an NPU is
	 * the browser's affair, and it ignores the members it does not have.
	 */
	contextOptions?: Record<string, unknown>;
	/** Bytes of constants and tensors one open file may hold in the browser. Default 4 GiB. */
	maxBytes?: number;
	/** What the device says it is (DRM_KWNN_DEV_QUERY's text). Default: "WebNN" and the browser's user agent. */
	describe?: string;
	/** Log each host line as "[host] nn: ..." (default true). */
	log?: boolean;
}
export type NnOption = boolean | NnOptions;

/** vm.nn.status */
export interface NnStatus {
	/** probing; attached (the guest has the device); absent (it has none: `why`). */
	state: "probing" | "attached" | "absent";
	why: string | null;
	/** What the device says it is, once attached. */
	description: string | null;
	/** How long the probe took (ms), or null while it runs. */
	probeMs: number | null;
}

export interface NnContextInfo {
	ctx: number;
	options: Record<string, unknown> | null;
	graphs: number;
	tensors: number;
	bytes: number;
	jobs: number;
	/** MLGraph.devices of its graphs, where the browser has it. */
	devices: string[];
	lost: string | null;
}

export interface NnStats {
	contexts: number;
	opened: number;
	jobs: number;
	messages: number;
	failed: number;
	graphs: number;
	buildMs: number;
	dispatches: number;
	constantBytes: number;
	tensorBytesIn: number;
	tensorBytesOut: number;
	/** Messages the browser refused, by operation or message name. */
	refused: Record<string, number>;
	losses: number;
	device: NnDeviceStats | null;
}

/** The shape of vm.nn. */
export interface Nn {
	readonly status: NnStatus;
	readonly stats: NnStats;
	readonly contexts: NnContextInfo[];
	/** Settles once the probe has decided (resolves with the device's description, rejects with why there is none). */
	readonly ready: Promise<string>;
}

/** What crosses from the kernel's worker to its owner when the state changes. */
export interface NnState {
	status: NnStatus;
	contexts: NnContextInfo[];
}

/** The options that can cross to the kernel's worker (`ml` and `builder` are objects of one thread). */
export type NnSpec = Omit<NnOptions, "ml" | "builder">;

export function nnSpec(opt: NnOption | undefined): NnSpec | undefined {
	if (!opt) return undefined;
	if (opt === true) return {};
	const { ml: _ml, builder: _builder, ...spec } = opt;
	return spec;
}

const NO_STATS: NnStats = {
	contexts: 0, opened: 0, jobs: 0, messages: 0, failed: 0, graphs: 0, buildMs: 0, dispatches: 0,
	constantBytes: 0, tensorBytesIn: 0, tensorBytesOut: 0, refused: {}, losses: 0, device: null,
};

/**
 * vm.nn in worker mode, on the owner's thread: WebNN's end runs in the
 * kernel's worker (navigator.ml is there too, and the guest's memory), and
 * says here what it is doing.
 */
export class NnRemote implements Nn {
	readonly ready: Promise<string>;
	#state: NnState = { status: { state: "probing", why: null, description: null, probeMs: null }, contexts: [] };
	#stats: NnStats = NO_STATS;
	#settled = false;
	#resolve!: (s: string) => void;
	#reject!: (e: Error) => void;

	constructor() {
		this.ready = new Promise<string>((res, rej) => ((this.#resolve = res), (this.#reject = rej)));
		this.ready.catch(() => {});
	}

	get status(): NnStatus {
		return { ...this.#state.status };
	}

	get contexts(): NnContextInfo[] {
		return this.#state.contexts;
	}

	get stats(): NnStats {
		return this.#stats;
	}

	/** @internal The worker's "nn" message. */
	receive(state: NnState): void {
		this.#state = state;
		if (this.#settled || state.status.state === "probing") return;
		this.#settled = true;
		if (state.status.state === "attached") this.#resolve(state.status.description ?? "");
		else this.#reject(new Error(state.status.why ?? "no accelerator"));
	}

	/** @internal The worker's stats, with each report. */
	setStats(stats: NnStats | undefined): void {
		if (stats) this.#stats = stats;
	}
}

type Obj =
	| { kind: "builder"; builder: MlBuilderLike; inputs: Record<string, { dataType: string; shape: number[] }>; bytes: number; built: boolean }
	| { kind: "operand"; operand: MlOperandLike; builder: number }
	| { kind: "graph"; graph: MlGraphLike; bytes: number; io?: GraphIo; inputs: Record<string, Desc>; outputs: Record<string, Desc> }
	| { kind: "tensor"; tensor: MlTensorLike; bytes: number }
	| { kind: "data"; data: Uint8Array; fill: number };

interface Desc {
	dataType: string;
	shape: number[];
}

/** Tensors the host keeps for a graph's "compute" messages. */
interface GraphIo {
	inputs: Record<string, MlTensorLike>;
	outputs: Record<string, MlTensorLike>;
	sizes: Record<string, number>;
}

interface Ctx {
	id: number;
	ml: MlContextLike | undefined;
	options: Record<string, unknown> | null;
	objs: Map<number, Obj>;
	/** Jobs waiting for the one that runs. */
	queue: NnJob[];
	running: boolean;
	closed: boolean;
	lost: string | null;
	bytes: number;
	jobs: number;
	devices: Set<string>;
	types: Record<string, number>;
	ops: Set<string>;
}

interface Message {
	op: string;
	[key: string]: unknown;
}

const REPLY_EMPTY = textEncoder.encode('{"ok":[]}');

/** A `compute` message as #quick() runs it: the graph's id, and its inputs and outputs by name, with their buffers' indexes and their keys in GraphIo.sizes. */
interface QuickStep {
	graph: number;
	ins: string[];
	inKeys: string[];
	inBufs: number[];
	outs: string[];
	outKeys: string[];
	outBufs: number[];
}

/** The messages of a job as QuickSteps where they are all `compute` messages of the usual form, else null. */
function quickSteps(msgs: Message[]): QuickStep[] | null {
	if (!msgs.length || msgs.length > 64) return null;
	const steps: QuickStep[] = [];
	const side = (map: unknown, prefix: string, names: string[], keys: string[], bufs: number[]): boolean => {
		if (map === undefined) return true;
		if (!map || typeof map !== "object" || Array.isArray(map)) return false;
		for (const [name, index] of Object.entries(map as Record<string, unknown>)) {
			if (typeof index !== "number") return false;
			names.push(name);
			keys.push(prefix + name);
			bufs.push(index);
		}
		return true;
	};
	for (const m of msgs) {
		if (!m || typeof m !== "object" || m.op !== "compute" || typeof m.graph !== "number") return null;
		const s: QuickStep = { graph: m.graph, ins: [], inKeys: [], inBufs: [], outs: [], outKeys: [], outBufs: [] };
		if (!side(m.inputs, "i:", s.ins, s.inKeys, s.inBufs) || !side(m.outputs, "o:", s.outs, s.outKeys, s.outBufs)) return null;
		steps.push(s);
	}
	return steps;
}

/** A 64-bit field of the kernel's (an address or a size, below 2^53) without a BigInt made for it. */
function u64(dv: DataView, at: number): number {
	return dv.getUint32(at, true) + dv.getUint32(at + 4, true) * 0x100000000;
}
const NOT_OPERATIONS = new Set(["constructor", "build", "input", "constant"]);

function errorName(e: unknown): string {
	return (e as { name?: string })?.name ?? "Error";
}
function errorMessage(e: unknown): string {
	return String((e as { message?: string })?.message ?? e);
}

/** A message's failure that is the guest's doing, not the browser's. */
class StreamError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "StreamError";
	}
}

function descOf(o: MlOperandLike): Desc {
	return { dataType: o.dataType, shape: [...o.shape] };
}

/** The own methods of a builder's prototype chain that are operations. */
function operationsOf(builder: MlBuilderLike): Set<string> {
	const ops = new Set<string>();
	for (let p = Object.getPrototypeOf(builder); p && p !== Object.prototype; p = Object.getPrototypeOf(p)) {
		for (const k of Object.getOwnPropertyNames(p)) {
			if (NOT_OPERATIONS.has(k) || k.startsWith("_")) continue;
			const d = Object.getOwnPropertyDescriptor(p, k);
			if (d && typeof d.value === "function") ops.add(k);
		}
	}
	return ops;
}

/** The guest's accelerator on WebNN: the probe, the contexts and their jobs (vm.nn). */
export class NnHost implements Nn, NnEnd {
	device: NnDevice | undefined;
	/** Called when the status or the list of contexts changed (the kernel's worker tells its owner). */
	onChange: (() => void) | undefined;
	readonly ready: Promise<string>;
	#ml: MlLike | undefined;
	#Builder: MlBuilderCtor | undefined;
	#opts: NnOptions;
	#log: (msg: string) => void;
	#ctxs = new Map<number, Ctx>();
	#status: NnStatus = { state: "probing", why: null, description: null, probeMs: null };
	#stats: Omit<NnStats, "device" | "contexts"> = {
		opened: 0, jobs: 0, messages: 0, failed: 0, graphs: 0, buildMs: 0, dispatches: 0,
		constantBytes: 0, tensorBytesIn: 0, tensorBytesOut: 0, refused: {}, losses: 0,
	};
	/** Data type sizes in bits by the JSON of the context options that gave them (measured once each). */
	#types = new Map<string, Record<string, number>>();
	/** Buffers of finished tensor reads, kept for the next ones. */
	#spares: Uint8Array[] = [];
	#down = false;
	#probing = false;
	#readyResolve!: (s: string) => void;
	#readyReject!: (e: Error) => void;

	constructor(opts: NnOptions, log: (msg: string) => void) {
		this.#opts = opts;
		this.#log = (m) => (opts.log ?? true) && log(`[host] nn: ${m}`);
		const g = globalThis as { navigator?: { ml?: MlLike }; MLGraphBuilder?: MlBuilderCtor };
		this.#ml = opts.ml ?? g.navigator?.ml;
		this.#Builder = opts.builder ?? (opts.ml ? undefined : g.MLGraphBuilder);
		this.ready = new Promise<string>((res, rej) => ((this.#readyResolve = res), (this.#readyReject = rej)));
		this.ready.catch(() => {});
	}

	get status(): NnStatus {
		return { ...this.#status };
	}

	get stats(): NnStats {
		return { ...this.#stats, refused: { ...this.#stats.refused }, contexts: this.#ctxs.size, device: this.device ? { ...this.device.stats } : null };
	}

	/** What onChange's listener sends on. */
	state(): NnState {
		return { status: this.status, contexts: this.contexts };
	}

	get contexts(): NnContextInfo[] {
		return [...this.#ctxs.values()].map((c) => {
			let graphs = 0, tensors = 0;
			for (const o of c.objs.values()) {
				if (o.kind === "graph") graphs++;
				else if (o.kind === "tensor") tensors++;
			}
			return { ctx: c.id, options: c.options, graphs, tensors, bytes: c.bytes, jobs: c.jobs, devices: [...c.devices], lost: c.lost };
		});
	}

	/**
	 * Decide whether the guest has the device: make a context with the
	 * default options and destroy it. Called once the kernel exists (the
	 * boot does not wait for it), and again after a context was lost.
	 */
	async probe(): Promise<void> {
		if (this.#probing || this.#down) return;
		this.#probing = true;
		const t0 = performance.now();
		const first = this.#status.state === "probing";
		try {
			if (this.device?.without) throw new Error(this.device.without);
			if (!this.#ml) throw new Error("no navigator.ml on this thread (WebNN is off or missing in this browser)");
			if (!this.#Builder) throw new Error("no MLGraphBuilder on this thread");
			const ctx = await this.#ml.createContext(this.#opts.contextOptions);
			let limits: Record<string, unknown>;
			try {
				limits = ctx.opSupportLimits();
			} finally {
				try {
					ctx.destroy();
				} catch {}
			}
			if (this.#down) return;
			const nops = Object.keys(limits).filter((k) => limits[k] && typeof limits[k] === "object" && !["input", "constant", "output"].includes(k)).length;
			const description = this.#opts.describe ?? describeHost(nops);
			this.#status = { state: "attached", why: null, description, probeMs: performance.now() - t0 };
			if (first) this.#log(`a WebNN context can be made (${this.#status.probeMs!.toFixed(0)} ms, ${nops} operations): the guest gets /dev/accel/accel0`);
			this.device?.attach(description);
			this.#readyResolve(description);
			this.onChange?.();
		} catch (e) {
			if (this.#down) return;
			// (a browser's refusal by its name, NotSupportedError: ...; a plain Error's message says it all)
			const why = errorName(e) === "Error" ? errorMessage(e) : `${errorName(e)}: ${errorMessage(e)}`;
			this.#status = { state: "absent", why, description: null, probeMs: performance.now() - t0 };
			this.#log(`no accelerator for the guest: ${why}`);
			this.device?.detach(why);
			this.#readyReject(new Error(why));
			this.onChange?.();
		} finally {
			this.#probing = false;
		}
	}

	open(ctx: number): number {
		if (this.#down) return -ENODEV;
		this.#ctxs.set(ctx, { id: ctx, ml: undefined, options: null, objs: new Map(), queue: [], running: false, closed: false, lost: null, bytes: 0, jobs: 0, devices: new Set(), types: {}, ops: new Set() });
		this.#stats.opened++;
		this.onChange?.();
		return 0;
	}

	close(ctx: number): void {
		const c = this.#ctxs.get(ctx);
		if (!c) return;
		// (the device has aborted its jobs: none of them runs on)
		c.closed = true;
		c.queue.length = 0;
		this.#ctxs.delete(ctx);
		// Everything made on it goes with the context; reads in flight reject, which settles them.
		try {
			c.ml?.destroy();
		} catch (e) {
			this.#log(`closing context ${ctx}: ${errorMessage(e)}`);
		}
		c.objs.clear();
		this.onChange?.();
	}

	submit(job: NnJob): number {
		const c = this.#ctxs.get(job.ctx);
		if (!c || c.closed) return -ENODEV;
		if (c.lost) return -EIO;
		this.#stats.jobs++;
		c.jobs++;
		if (c.running) {
			c.queue.push(job);
			return 0;
		}
		this.#start(c, job);
		return 0;
	}

	/** @internal The kernel exited. */
	shutdown(): void {
		this.#down = true;
		for (const c of this.#ctxs.values()) {
			c.closed = true;
			try {
				c.ml?.destroy();
			} catch {}
		}
		this.#ctxs.clear();
	}

	// --- jobs ---------------------------------------------------------------

	#start(c: Ctx, job: NnJob): void {
		let msgs: Message[];
		if (!job.alive) {
			// Aborted while it waited (the device went).
			this.#next(c);
			return;
		}
		try {
			const parsed: unknown = job.parsed?.msgs ?? JSON.parse(job.cmd);
			if (!Array.isArray(parsed)) throw new StreamError("a job is a JSON array of messages");
			msgs = parsed as Message[];
			if (job.parsed) job.parsed.msgs = parsed;
		} catch (e) {
			this.#finish(c, job, { error: { index: -1, op: "", name: "StreamError", message: `not a job: ${errorMessage(e)}` } });
			this.#next(c);
			return;
		}
		c.running = true;
		// A program's inference, frame after frame, is the same compute messages again: run without the general loop.
		const parsed = job.parsed;
		if (parsed) {
			if (parsed.quick === undefined) parsed.quick = quickSteps(msgs);
			if (parsed.quick && this.#quick(c, job, parsed.quick as QuickStep[])) return;
		}
		this.#run(c, job, msgs, 0, [], []);
	}

	/**
	 * A job of `compute` messages in the plain case, which is the usual
	 * one: every graph has its tensors (it was computed before) and every
	 * buffer is one piece of guest memory of its tensor's size. Each
	 * message's inputs are written and it is dispatched, all before any
	 * read is waited for; the reads go into the guest's memory and are
	 * counted, with no promise made beyond the browser's own. Does the
	 * same as #run() for these messages, failures included. False, with
	 * nothing done, where it is not the plain case: #run() takes it.
	 */
	#quick(c: Ctx, job: NnJob, steps: QuickStep[]): boolean {
		const dev = this.device, ml = c.ml, bufs = job.bufs;
		if (!dev || !ml) return false;
		for (let n = 0; n < steps.length; n++) {
			const s = steps[n]!, g = c.objs.get(s.graph);
			if (!g || g.kind !== "graph" || !g.io) return false;
			const io = g.io;
			for (let i = 0; i < s.ins.length; i++) {
				const b = bufs[s.inBufs[i]!];
				if (!b || !(b.flags & NN_BUF_READ) || b.segs.length !== 1 || !io.inputs[s.ins[i]!] || b.size !== io.sizes[s.inKeys[i]!]) return false;
			}
			for (let i = 0; i < s.outs.length; i++) {
				const b = bufs[s.outBufs[i]!];
				if (!b || !(b.flags & NN_BUF_WRITE) || b.segs.length !== 1 || !io.outputs[s.outs[i]!] || b.size !== io.sizes[s.outKeys[i]!]) return false;
			}
		}
		// Reads asked for and not settled, and one for this loop, so that the job does not end inside it.
		let left = 1;
		let failure: { index: number; op: string; name: string; message: string } | undefined;
		let failed = false;
		const settle = (): void => {
			if (--left) return;
			if (failure && !failed) this.#count(failure.op);
			this.#finish(c, job, failure ? { error: failure } : undefined);
		};
		const read = (): void => {
			dev.settled(job);
			settle();
		};
		const unread = (e: unknown): void => {
			failure ??= { index: -1, op: "read", name: errorName(e), message: errorMessage(e) };
			read();
		};
		for (let n = 0; n < steps.length; n++) {
			const s = steps[n]!;
			try {
				this.#stats.messages++;
				const g = c.objs.get(s.graph) as Extract<Obj, { kind: "graph" }>, io = g.io!;
				for (let i = 0; i < s.ins.length; i++) {
					const data = this.#bytes(job, s.inBufs[i]);
					this.#stats.tensorBytesIn += data.length;
					ml.writeTensor(io.inputs[s.ins[i]!]!, data);
				}
				ml.dispatch(g.graph, io.inputs, io.outputs);
				this.#stats.dispatches++;
				for (let i = 0; i < s.outs.length; i++) {
					const size = io.sizes[s.outKeys[i]!]!;
					this.#stats.tensorBytesOut += size;
					const view = dev.direct(job, s.outBufs[i]!, size);
					if (!view) throw new StreamError(`buffer ${s.outBufs[i]} is not one the job gave to write`);
					let p: Promise<unknown>;
					try {
						p = ml.readTensor(io.outputs[s.outs[i]!]!, view);
					} catch (e) {
						dev.settled(job);
						throw e;
					}
					left++;
					p.then(read, unread);
				}
			} catch (e) {
				// As a message of #run() fails: the job ends with this, once the reads already asked for have settled.
				this.#count("compute");
				this.#stats.failed++;
				failure = { index: n, op: "compute", name: errorName(e), message: errorMessage(e) };
				failed = true;
				break;
			}
		}
		this.#next(c);
		settle();
		return true;
	}

	/**
	 * Run a job's messages from `i` on: in order, synchronously until one
	 * returns a promise the next needs. Tensor reads do not hold the next
	 * message up (WebNN orders them itself); the job ends when they have all
	 * settled, and the context's next job may start before that.
	 */
	#run(c: Ctx, job: NnJob, msgs: Message[], i: number, results: unknown[], pending: Promise<void>[]): void {
		for (; i < msgs.length; i++) {
			if (c.closed) return;
			if (!job.alive) {
				// Aborted between two messages: the context's next job may still run (it fails by itself if the context is gone).
				this.#next(c);
				return;
			}
			const m = msgs[i]!;
			let r: unknown;
			try {
				if (!m || typeof m !== "object" || typeof m.op !== "string") throw new StreamError("a message is an object with an op");
				this.#stats.messages++;
				r = this.#exec(c, job, m, results, pending);
			} catch (e) {
				this.#fail(c, job, i, m, e, pending);
				return;
			}
			if (r instanceof Promise) {
				const at = i;
				r.then(
					() => this.#run(c, job, msgs, at + 1, results, pending),
					(e) => this.#fail(c, job, at, m, e, pending),
				);
				return;
			}
		}
		// The messages are out: the next job may run while this one's reads settle.
		this.#next(c);
		if (!pending.length) {
			this.#finish(c, job, results.length ? { ok: results } : undefined);
			return;
		}
		let failure: { index: number; op: string; name: string; message: string } | undefined;
		Promise.all(pending.map((p) => p.catch((e) => {
			failure ??= { index: -1, op: "read", name: errorName(e), message: errorMessage(e) };
		}))).then(() => {
			if (failure) {
				this.#count(failure.op);
				this.#finish(c, job, { error: failure });
			} else this.#finish(c, job, results.length ? { ok: results } : undefined);
		});
	}

	#next(c: Ctx): void {
		c.running = false;
		const job = c.queue.shift();
		if (job && !c.closed) this.#start(c, job);
	}

	#count(what: string): void {
		this.#stats.refused[what] = (this.#stats.refused[what] ?? 0) + 1;
	}

	#fail(c: Ctx, job: NnJob, index: number, m: Message, e: unknown, pending: Promise<void>[]): void {
		const what = m?.op === "call" && typeof m.name === "string" ? m.name : String(m?.op ?? "");
		this.#count(what);
		this.#stats.failed++;
		const error = { index, op: what, name: errorName(e), message: errorMessage(e) };
		// Reads already asked for still settle before the job ends, so that nothing is written after its reply.
		Promise.all(pending.map((p) => p.catch(() => {}))).then(() => this.#finish(c, job, { error }));
		this.#next(c);
	}

	#finish(_c: Ctx, job: NnJob, reply: object | undefined): void {
		if (!this.device || !job.alive) return;
		if (!reply) {
			this.device.complete(job, 0, REPLY_EMPTY);
			return;
		}
		let bytes = textEncoder.encode(JSON.stringify(reply));
		if (bytes.length > job.replyMax) bytes = textEncoder.encode(JSON.stringify({ error: { index: -1, op: "", name: "ReplyTooLarge", message: `the reply is ${bytes.length} bytes, the job left room for ${job.replyMax}`, need: bytes.length } }));
		this.device.complete(job, 0, bytes.length <= job.replyMax ? bytes : undefined);
	}

	// --- messages -----------------------------------------------------------

	#obj<K extends Obj["kind"]>(c: Ctx, id: unknown, kind: K): Extract<Obj, { kind: K }> {
		const o = typeof id === "number" ? c.objs.get(id) : undefined;
		if (!o || o.kind !== kind) throw new StreamError(`no ${kind} ${String(id)}`);
		return o as Extract<Obj, { kind: K }>;
	}

	#put(c: Ctx, id: unknown, o: Obj): void {
		if (typeof id !== "number" || !Number.isInteger(id) || id <= 0) throw new StreamError(`a bad id ${String(id)}`);
		if (c.objs.has(id)) throw new StreamError(`id ${id} is taken`);
		c.objs.set(id, o);
	}

	#account(c: Ctx, bytes: number): void {
		const max = this.#opts.maxBytes ?? 4 * 2 ** 30;
		if (c.bytes + bytes > max) throw new StreamError(`over the host's limit of ${max} bytes for one open file (it holds ${c.bytes}, this needs ${bytes})`);
		c.bytes += bytes;
	}

	#bytesOf(c: Ctx, desc: Desc): number {
		const bits = c.types[desc.dataType];
		if (!bits) throw new StreamError(`a data type of unknown size: ${desc.dataType}`);
		let n = 1;
		for (const d of desc.shape) n *= d;
		return Math.ceil((n * bits) / 8);
	}

	/** Arguments from JSON: {"$": id} an operand, {"n": text} a number JSON cannot carry. */
	#decode(c: Ctx, v: unknown): unknown {
		if (Array.isArray(v)) return v.map((x) => this.#decode(c, x));
		if (v && typeof v === "object") {
			const o = v as Record<string, unknown>;
			if ("$" in o) return this.#obj(c, o.$, "operand").operand;
			if ("n" in o) {
				const n = String(o.n);
				return n === "inf" ? Infinity : n === "-inf" ? -Infinity : n === "nan" ? NaN : BigInt(n);
			}
			const out: Record<string, unknown> = {};
			for (const k of Object.keys(o)) Object.defineProperty(out, k, { value: this.#decode(c, o[k]), enumerable: true, writable: true, configurable: true });
			return out;
		}
		return v;
	}

	#mlOf(c: Ctx): MlContextLike {
		if (!c.ml) throw new StreamError("no context yet: the first message of a file is \"context\"");
		return c.ml;
	}

	#exec(c: Ctx, job: NnJob, m: Message, results: unknown[], pending: Promise<void>[]): unknown {
		switch (m.op) {
		case "context":
			return this.#context(c, m, results);
		case "limits":
			results.push(this.#mlOf(c).opSupportLimits());
			return;
		case "builder": {
			const builder = new this.#Builder!(this.#mlOf(c));
			if (!c.ops.size) c.ops = operationsOf(builder);
			this.#put(c, m.id, { kind: "builder", builder, inputs: {}, bytes: 0, built: false });
			return;
		}
		case "input": {
			const b = this.#obj(c, m.b, "builder");
			const operand = b.builder.input(String(m.name), m.desc as object);
			this.#put(c, m.id, { kind: "operand", operand, builder: m.b as number });
			b.inputs[String(m.name)] = descOf(operand);
			return;
		}
		case "constant": {
			const b = this.#obj(c, m.b, "builder");
			let operand: MlOperandLike;
			if ("value" in m) operand = b.builder.constant(String(m.dataType), this.#decode(c, m.value));
			else if ("tensor" in m) operand = b.builder.constant(this.#obj(c, m.tensor, "tensor").tensor);
			else {
				const data = "data" in m ? this.#take(c, m.data) : this.#bytes(job, m.buf);
				this.#account(c, data.length);
				b.bytes += data.length;
				this.#stats.constantBytes += data.length;
				operand = b.builder.constant(m.desc as object, data);
			}
			this.#put(c, m.id, { kind: "operand", operand, builder: m.b as number });
			return;
		}
		case "call": {
			const b = this.#obj(c, m.b, "builder");
			const name = String(m.name);
			if (!c.ops.has(name)) throw new StreamError(`no operation ${name}`);
			const args = this.#decode(c, m.args ?? []);
			if (!Array.isArray(args)) throw new StreamError("args is a list");
			const r = (b.builder as unknown as Record<string, (...a: unknown[]) => unknown>)[name]!(...args);
			const list = Array.isArray(r);
			const operands = (list ? r : [r]) as MlOperandLike[];
			for (const o of operands) if (!o || typeof o !== "object" || !("dataType" in o)) throw new StreamError(`${name} gave no operand`);
			if ("base" in m) {
				// For a caller that cannot know how many operands an operation gives: ids from `base` on, and what they are.
				const base = m.base as number;
				operands.forEach((operand, k) => this.#put(c, base + k, { kind: "operand", operand, builder: m.b as number }));
				results.push({ list, operands: operands.map(descOf) });
			} else if (list) {
				const ids = m.ids;
				if (!Array.isArray(ids) || ids.length !== operands.length) throw new StreamError(`${name} gives ${operands.length} operands: ids must name as many`);
				operands.forEach((operand, k) => this.#put(c, ids[k], { kind: "operand", operand, builder: m.b as number }));
			} else {
				this.#put(c, m.id, { kind: "operand", operand: operands[0]!, builder: m.b as number });
			}
			return;
		}
		case "describe": {
			const ids = m.ids;
			if (!Array.isArray(ids)) throw new StreamError("ids is a list");
			results.push(ids.map((id) => descOf(this.#obj(c, id, "operand").operand)));
			return;
		}
		case "build": {
			const b = this.#obj(c, m.b, "builder");
			const outs = m.outputs as Record<string, unknown>;
			if (!outs || typeof outs !== "object") throw new StreamError("outputs maps names to operands");
			const operands: Record<string, MlOperandLike> = {};
			const outputs: Record<string, Desc> = {};
			for (const name of Object.keys(outs)) {
				const o = this.#obj(c, outs[name], "operand").operand;
				operands[name] = o;
				outputs[name] = descOf(o);
			}
			const t0 = performance.now();
			return b.builder.build(operands).then((graph) => {
				this.#stats.graphs++;
				this.#stats.buildMs += performance.now() - t0;
				b.built = true;
				// The builder is spent: its operands go, the graph keeps what its constants hold.
				for (const [id, o] of c.objs) if (o.kind === "operand" && o.builder === m.b) c.objs.delete(id);
				c.objs.delete(m.b as number);
				for (const d of graph.devices ?? []) c.devices.add(d);
				this.#put(c, m.id, { kind: "graph", graph, bytes: b.bytes, inputs: b.inputs, outputs });
				results.push({ inputs: b.inputs, outputs, devices: graph.devices ? [...graph.devices] : null, buildMs: +(performance.now() - t0).toFixed(3) });
			});
		}
		case "tensor": {
			const ml = this.#mlOf(c);
			const desc = m.desc as Desc;
			const bytes = this.#bytesOf(c, desc);
			this.#account(c, bytes);
			const made = m.constant
				? ml.createConstantTensor ? ml.createConstantTensor(desc, this.#bytes(job, m.buf)) : Promise.reject(new StreamError("this context has no createConstantTensor()"))
				: ml.createTensor(desc);
			return made.then(
				(tensor) => this.#put(c, m.id, { kind: "tensor", tensor, bytes }),
				(e) => {
					c.bytes -= bytes;
					throw e;
				},
			);
		}
		case "write": {
			const t = this.#obj(c, m.tensor, "tensor");
			const data = this.#bytes(job, m.buf);
			this.#stats.tensorBytesIn += data.length;
			this.#mlOf(c).writeTensor(t.tensor, data);
			return;
		}
		case "dispatch": {
			const g = this.#obj(c, m.graph, "graph");
			const map = (v: unknown): Record<string, MlTensorLike> => {
				const out: Record<string, MlTensorLike> = {};
				const o = (v ?? {}) as Record<string, unknown>;
				for (const name of Object.keys(o)) out[name] = this.#obj(c, o[name], "tensor").tensor;
				return out;
			};
			this.#mlOf(c).dispatch(g.graph, map(m.inputs), map(m.outputs));
			this.#stats.dispatches++;
			return;
		}
		case "read": {
			const t = this.#obj(c, m.tensor, "tensor");
			this.#read(c, job, m.buf, t.tensor, t.bytes, pending);
			return;
		}
		case "compute":
			return this.#compute(c, job, m, pending);
		case "data": {
			const size = m.size as number;
			if (!Number.isInteger(size) || size <= 0 || size > 2 ** 31 - 1) throw new StreamError("a bad size");
			this.#account(c, size);
			this.#put(c, m.id, { kind: "data", data: new Uint8Array(size), fill: 0 });
			return;
		}
		case "append": {
			const d = this.#obj(c, m.data, "data");
			const part = this.#bytes(job, m.buf);
			if (d.fill + part.length > d.data.length) throw new StreamError("more than the data's size");
			d.data.set(part, d.fill);
			d.fill += part.length;
			return;
		}
		case "destroy": {
			const ids = m.ids;
			if (!Array.isArray(ids)) throw new StreamError("ids is a list");
			for (const id of ids) this.#destroy(c, id as number);
			return;
		}
		default:
			throw new StreamError(`no message ${m.op}`);
		}
	}

	#bytes(job: NnJob, index: unknown): Uint8Array {
		const data = typeof index === "number" ? this.device?.bytes(job, index) : undefined;
		if (!data) throw new StreamError(`buffer ${String(index)} is not one the job gave to read`);
		return data;
	}

	#writable(job: NnJob, index: unknown, bytes: number): void {
		const b = typeof index === "number" ? job.bufs[index] : undefined;
		if (!b || !(b.flags & NN_BUF_WRITE)) throw new StreamError(`buffer ${String(index)} is not one the job gave to write`);
		if (b.size !== bytes) throw new StreamError(`buffer ${String(index)} holds ${b.size} bytes, the tensor ${bytes}`);
	}

	/**
	 * Read `tensor` (of `bytes` bytes) into the job's WRITE buffer `index`:
	 * the browser writes the guest's memory itself where the buffer is one
	 * segment, else a spare buffer, which is then scattered.
	 */
	#read(c: Ctx, job: NnJob, index: unknown, tensor: MlTensorLike, bytes: number, pending: Promise<void>[]): void {
		this.#writable(job, index, bytes);
		const ml = this.#mlOf(c), dev = this.device!;
		this.#stats.tensorBytesOut += bytes;
		const view = dev.direct(job, index as number, bytes);
		if (view) {
			// The job is held until this has ended, however it ends.
			let p: Promise<unknown>;
			try {
				p = ml.readTensor(tensor, view);
			} catch (e) {
				dev.settled(job);
				throw e;
			}
			pending.push(p.then(() => {}).finally(() => dev.settled(job)));
			return;
		}
		const spare = this.#spare(bytes);
		pending.push(ml.readTensor(tensor, spare).then(() => void dev.fill(job, index as number, spare)).finally(() => this.#unspare(spare)));
	}

	/** A buffer of `n` bytes for a tensor read, from the spare ones if one is large enough. */
	#spare(n: number): Uint8Array {
		let best = -1;
		for (let i = 0; i < this.#spares.length; i++) {
			const len = this.#spares[i]!.length;
			if (len >= n && (best < 0 || len < this.#spares[best]!.length)) best = i;
		}
		const whole = best >= 0 ? this.#spares.splice(best, 1)[0]! : new Uint8Array(n);
		return whole.length === n ? whole : whole.subarray(0, n);
	}

	#unspare(b: Uint8Array): void {
		const whole = b.length === b.buffer.byteLength ? b : new Uint8Array(b.buffer);
		let held = whole.length;
		for (const x of this.#spares) held += x.length;
		if (this.#spares.length < SPARE_MAX && held <= SPARE_MAX_BYTES) this.#spares.push(whole);
	}

	/** A "data" object's bytes, once: it is consumed. */
	#take(c: Ctx, id: unknown): Uint8Array {
		const d = this.#obj(c, id, "data");
		if (d.fill !== d.data.length) throw new StreamError(`data ${String(id)} has ${d.fill} of its ${d.data.length} bytes`);
		c.objs.delete(id as number);
		c.bytes -= d.data.length;
		return d.data;
	}

	#destroy(c: Ctx, id: number): void {
		const o = c.objs.get(id);
		if (!o) return;
		c.objs.delete(id);
		if (o.kind === "graph") {
			c.bytes -= o.bytes;
			for (const t of Object.values(o.io?.inputs ?? {})) t.destroy?.();
			for (const t of Object.values(o.io?.outputs ?? {})) t.destroy?.();
			for (const n of Object.values(o.io?.sizes ?? {})) c.bytes -= n;
			o.graph.destroy?.();
		} else if (o.kind === "tensor") {
			c.bytes -= o.bytes;
			o.tensor.destroy?.();
		} else if (o.kind === "data") c.bytes -= o.data.length;
		else if (o.kind === "builder") {
			c.bytes -= o.built ? 0 : o.bytes;
			for (const [k, x] of c.objs) if (x.kind === "operand" && x.builder === id) c.objs.delete(k);
		}
	}

	/** The first message of a file: its MLContext, and what a library needs to know of it. */
	#context(c: Ctx, m: Message, results: unknown[]): Promise<void> {
		if (c.ml) throw new StreamError("this file has its context");
		const options = (m.options && typeof m.options === "object" ? m.options : this.#opts.contextOptions ?? null) as Record<string, unknown> | null;
		c.options = options;
		return this.#ml!.createContext(options ?? undefined).then(async (ml) => {
			if (c.closed) {
				ml.destroy();
				return;
			}
			c.ml = ml;
			void ml.lost?.then((info) => this.#lost(c, info?.message ?? "the context was lost"));
			const limits = ml.opSupportLimits();
			const key = JSON.stringify(options);
			let types = this.#types.get(key);
			if (!types) {
				types = await measureTypes(ml, limits);
				this.#types.set(key, types);
			}
			c.types = types;
			c.ops = operationsOf(new this.#Builder!(ml));
			const reply: Record<string, unknown> = { version: NN_STREAM_VERSION, limits, types, operations: [...c.ops].sort() };
			if (typeof ml.accelerated === "boolean") reply.accelerated = ml.accelerated;
			results.push(reply);
		});
	}

	/** "compute": write the inputs, dispatch, read the outputs, on tensors the host keeps for the graph. */
	#compute(c: Ctx, job: NnJob, m: Message, pending: Promise<void>[]): unknown {
		const g = this.#obj(c, m.graph, "graph");
		const ins = (m.inputs ?? {}) as Record<string, unknown>, outs = (m.outputs ?? {}) as Record<string, unknown>;
		const go = (io: GraphIo): void => {
			const ml = this.#mlOf(c);
			for (const name of Object.keys(ins)) {
				const t = io.inputs[name];
				if (!t) throw new StreamError(`the graph has no input ${name}`);
				const data = this.#bytes(job, ins[name]);
				if (data.length !== io.sizes[`i:${name}`]) throw new StreamError(`input ${name} takes ${io.sizes[`i:${name}`]} bytes, the buffer has ${data.length}`);
				this.#stats.tensorBytesIn += data.length;
				ml.writeTensor(t, data);
			}
			ml.dispatch(g.graph, io.inputs, io.outputs);
			this.#stats.dispatches++;
			for (const name of Object.keys(outs)) {
				const t = io.outputs[name];
				if (!t) throw new StreamError(`the graph has no output ${name}`);
				this.#read(c, job, outs[name], t, io.sizes[`o:${name}`]!, pending);
			}
		};
		if (g.io) return go(g.io);
		// The graph's own tensors, made at its first compute.
		const ml = this.#mlOf(c);
		const io: GraphIo = { inputs: {}, outputs: {}, sizes: {} };
		const made: Promise<void>[] = [];
		let bytes = 0;
		for (const [name, desc] of Object.entries(g.inputs)) {
			const n = this.#bytesOf(c, desc);
			io.sizes[`i:${name}`] = n;
			bytes += n;
			made.push(ml.createTensor({ ...desc, writable: true }).then((t) => void (io.inputs[name] = t)));
		}
		for (const [name, desc] of Object.entries(g.outputs)) {
			const n = this.#bytesOf(c, desc);
			io.sizes[`o:${name}`] = n;
			bytes += n;
			made.push(ml.createTensor({ ...desc, readable: true }).then((t) => void (io.outputs[name] = t)));
		}
		this.#account(c, bytes);
		return Promise.all(made).then(() => {
			g.io = io;
			go(io);
		});
	}

	#lost(c: Ctx, message: string): void {
		if (c.closed || c.lost) return;
		c.lost = message;
		this.#stats.losses++;
		this.#log(`context ${c.id} was lost: ${message}`);
		// What runs fails by itself (the context's promises reject); what waited ends here, and the file's later jobs are refused (-EIO) until it is closed.
		for (const j of c.queue.splice(0)) this.device?.abort(j, -EIO);
		this.onChange?.();
		void this.probe();
	}
}

/** Each data type's size in bits: a readable tensor of 16 elements, read back. */
async function measureTypes(ml: MlContextLike, limits: Record<string, unknown>): Promise<Record<string, number>> {
	const names = new Set<string>();
	for (const k of ["input", "constant", "output"]) {
		const types = (limits[k] as { dataTypes?: unknown } | undefined)?.dataTypes;
		if (Array.isArray(types)) for (const t of types) names.add(String(t));
	}
	const out: Record<string, number> = {};
	await Promise.all([...names].map(async (dataType) => {
		try {
			const t = await ml.createTensor({ dataType, shape: [16], readable: true });
			const n = ((await ml.readTensor(t)) as ArrayBuffer).byteLength;
			t.destroy?.();
			out[dataType] = (n * 8) / 16;
		} catch {
			// A type this context makes no tensor of: usable inside graphs, not as an input or output.
		}
	}));
	return out;
}

function describeHost(operations: number): string {
	const nav = (globalThis as { navigator?: { userAgent?: string } }).navigator;
	const ua = /(?:Chrome|Chromium|Edg|Firefox|Version)\/[\d.]+/.exec(nav?.userAgent ?? "")?.[0];
	return `WebNN${ua ? ` (${ua})` : ""}, ${operations} operations`;
}
