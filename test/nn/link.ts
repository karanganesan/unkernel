// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// The host's end of kwnn's socket link (nn/PROTOCOL.md, The socket link):
// what the kernel's driver is to a guest program, for a program built on
// this machine whose libkwnn was given KWNN_LINK. NnDevice and NnHost
// (js/core/nn.ts) are joined as createKernel joins them, on a memory of
// this file's own; a connection is an open file, and a job's frame is laid
// out in that memory as the driver lays out a struct kwnn_hjob, so the host
// runs the code it runs under a kernel. Erasable TypeScript only: relay.mjs
// serves it to a page as it is, and runs it in Node on the stand-in.

import { NN_BUF_READ, NN_BUF_WRITE, NN_EV_CHANGE, NN_HBUF_SIZE, NN_HDONE_SIZE, NN_HINFO_SIZE, NN_HJOB_SIZE, NN_HSEG_SIZE, NN_MAX_BUFS, NN_MAX_CMD, NN_MAX_REPLY, NN_ST_ATTACHED,
	NnDevice, NnHost, type NnOptions } from "../../js/core/nn.ts";

export const LINK_MAGIC = 0x4c4e574b; // "KWNL"
export const LINK_VERSION = 1;
export const LINK_SUBMIT = 1;
export const LINK_DONE = 2;

const ENODEV = 19, EPROTO = 71;
const PAGE = 65536;
const HELLO_SIZE = 8, SUBMIT_SIZE = 20, BUF_SIZE = 16, INFO_ROOM = 4096;

type Imports = {
	wasm_driver_nn_init(): number;
	wasm_driver_nn_status(): number;
	wasm_driver_nn_info(buf: number, max: number): number;
	wasm_driver_nn_open(ctx: number): number;
	wasm_driver_nn_close(ctx: number): void;
	wasm_driver_nn_submit(job: number): number;
	wasm_driver_nn_reap(done: number, max: number): number;
};

interface Flight {
	conn: Conn;
	id: number;
	/** The job's block in the memory, and in it its reply and the buffers the host fills. */
	at: number;
	replyAt: number;
	writes: Array<[at: number, size: number]>;
}

interface Conn {
	ctx: number;
	send: (bytes: Uint8Array) => void;
	open: boolean;
	/** Bytes received and not yet a whole frame. */
	have: Uint8Array;
	n: number;
	hello: boolean;
}

export interface NnLinkConnection {
	feed(bytes: Uint8Array): void;
	close(): void;
}

/** A WebNN (`nn`, as createKernel's option) served to socket connections. */
export class NnLink {
	readonly host: NnHost;
	readonly device: NnDevice;
	#memory: WebAssembly.Memory;
	#k: Imports;
	#log: (line: string) => void;
	/** Free blocks of the memory, by address: [at, size]. */
	#free: Array<[number, number]> = [];
	#top = PAGE;
	#flights = new Map<string, Flight>();
	#nextCtx = 1;
	#drain = false;
	#doneAt: number;
	#infoAt: number;
	#attached = false;
	/** Resolved once the host has said whether there is an accelerator. */
	#settled: Promise<void>;

	constructor(nn: NnOptions, log: (line: string) => void) {
		// Shared, so that the views the browser is writing into stay valid when the memory grows.
		this.#memory = new WebAssembly.Memory({ initial: 64, maximum: 65536, shared: true });
		this.#log = log;
		this.device = new NnDevice({ enabled: true, memory: () => this.#memory, raise: () => this.#raise() });
		this.host = new NnHost(nn, log);
		this.host.device = this.device;
		this.device.end = this.host;
		this.#k = this.device.imports() as unknown as Imports;
		this.#k.wasm_driver_nn_init();
		this.#doneAt = this.#alloc(64 * NN_HDONE_SIZE);
		this.#infoAt = this.#alloc(INFO_ROOM);
		this.#settled = this.host.ready.then(() => {}, () => {});
		void this.host.probe();
	}

	/** What the host is, or why it has no accelerator. */
	async describe(): Promise<{ attached: boolean; text: string }> {
		await this.#settled;
		return { attached: this.#attached, text: this.#info().text };
	}

	shutdown(): void {
		this.host.shutdown();
	}

	#u8(): Uint8Array {
		return new Uint8Array(this.#memory.buffer);
	}

	#alloc(size: number): number {
		size = (size + 15) & ~15;
		for (let i = 0; i < this.#free.length; i++) {
			const f = this.#free[i]!;
			if (f[1] < size) continue;
			const at = f[0];
			if (f[1] === size) this.#free.splice(i, 1);
			else (f[0] += size), (f[1] -= size);
			return at;
		}
		const at = this.#top;
		const need = at + size - this.#memory.buffer.byteLength;
		if (need > 0) this.#memory.grow(Math.ceil(need / PAGE));
		this.#top = at + size;
		return at;
	}

	#release(at: number, size: number): void {
		size = (size + 15) & ~15;
		const free = this.#free;
		let i = 0;
		while (i < free.length && free[i]![0] < at) i++;
		free.splice(i, 0, [at, size]);
		if (i + 1 < free.length && at + size === free[i + 1]![0]) (free[i]![1] += free[i + 1]![1]), free.splice(i + 1, 1);
		if (i > 0 && free[i - 1]![0] + free[i - 1]![1] === at) (free[i - 1]![1] += free[i]![1]), free.splice(i, 1);
		const last = free[free.length - 1];
		if (last && last[0] + last[1] === this.#top) (this.#top = last[0]), free.pop();
	}

	#info(): { text: string; maxCmd: number; maxBufs: number; maxReply: number } {
		const n = this.#k.wasm_driver_nn_info(this.#infoAt, INFO_ROOM);
		if (n <= NN_HINFO_SIZE) return { text: "", maxCmd: NN_MAX_CMD, maxBufs: NN_MAX_BUFS, maxReply: NN_MAX_REPLY };
		const dv = new DataView(this.#memory.buffer);
		const at = this.#infoAt;
		return {
			maxCmd: dv.getUint32(at + 4, true), maxBufs: dv.getUint32(at + 8, true), maxReply: dv.getUint32(at + 12, true),
			text: new TextDecoder().decode(this.#u8().slice(at + NN_HINFO_SIZE, at + n - 1)),
		};
	}

	/** The device's interrupt: handled once the host's call that raised it has returned, as a kernel's is. */
	#raise(): void {
		if (this.#drain) return;
		this.#drain = true;
		queueMicrotask(() => {
			this.#drain = false;
			this.#irq();
		});
	}

	#irq(): void {
		const k = this.#k;
		const st = k.wasm_driver_nn_status();
		if (st & NN_EV_CHANGE) this.#attached = !!(st & NN_ST_ATTACHED);
		for (;;) {
			const n = k.wasm_driver_nn_reap(this.#doneAt, 64);
			if (!n) break;
			const dv = new DataView(this.#memory.buffer);
			for (let i = 0; i < n; i++) {
				const o = this.#doneAt + i * NN_HDONE_SIZE;
				const key = `${dv.getUint32(o, true)}:${dv.getUint32(o + 4, true)}`;
				const f = this.#flights.get(key);
				if (!f) continue;
				this.#flights.delete(key);
				this.#done(f, dv.getInt32(o + 8, true), dv.getUint32(o + 12, true));
			}
		}
	}

	/** A job is the host's no longer: its frame goes back, and its block is free. */
	#done(f: Flight, status: number, replyLen: number): void {
		const u8 = this.#u8();
		if (f.conn.open) {
			const data = status === 0;
			let size = 20 + replyLen;
			if (data) for (const [, n] of f.writes) size += n;
			const out = new Uint8Array(size);
			const dv = new DataView(out.buffer);
			dv.setUint32(0, LINK_DONE, true);
			dv.setUint32(4, f.id, true);
			dv.setInt32(8, status, true);
			dv.setUint32(12, replyLen, true);
			dv.setUint32(16, data ? 1 : 0, true);
			out.set(u8.subarray(f.replyAt, f.replyAt + replyLen), 20);
			let at = 20 + replyLen;
			if (data) for (const [from, n] of f.writes) (out.set(u8.subarray(from, from + n), at), (at += n));
			f.conn.send(out);
		}
		const dv = new DataView(this.#memory.buffer);
		this.#release(f.at, dv.getUint32(f.at + 44, true));
	}

	/** A connection: an open file of the device. `send` takes the bytes for the peer; `end` is called when the link ends it. */
	connect(send: (bytes: Uint8Array) => void, end: () => void = () => {}): NnLinkConnection {
		const c: Conn = { ctx: this.#nextCtx++, send, open: true, have: new Uint8Array(4096), n: 0, hello: false };
		const fail = (why: string) => {
			if (!c.open) return;
			this.#log(`link: connection ${c.ctx}: ${why}`);
			close();
			end();
		};
		const close = () => {
			if (!c.open) return;
			c.open = false;
			if (c.hello) this.#k.wasm_driver_nn_close(c.ctx);
		};
		const hello = async (version: number) => {
			await this.#settled;
			if (!c.open) return;
			// (the first interrupt may not have been handled yet)
			this.#irq();
			const info = this.#info();
			let status = version !== LINK_VERSION ? -EPROTO : this.#attached ? this.#k.wasm_driver_nn_open(c.ctx) : -ENODEV;
			const text = new TextEncoder().encode(version !== LINK_VERSION ? `this relay speaks version ${LINK_VERSION} of the link, not ${version}` : info.text);
			const out = new Uint8Array(28 + text.length);
			const dv = new DataView(out.buffer);
			dv.setUint32(0, LINK_MAGIC, true);
			dv.setUint32(4, LINK_VERSION, true);
			dv.setInt32(8, status, true);
			dv.setUint32(12, info.maxCmd, true);
			dv.setUint32(16, info.maxBufs, true);
			dv.setUint32(20, info.maxReply, true);
			dv.setUint32(24, text.length, true);
			out.set(text, 28);
			c.hello = status === 0;
			send(out);
			if (status) fail(`refused (${status}): ${new TextDecoder().decode(text)}`);
			else pump();
		};
		let waiting = false;
		/** Take whole frames off what was received. */
		const pump = () => {
			let at = 0;
			while (c.open) {
				const dv = new DataView(c.have.buffer, at, c.n - at);
				if (!c.hello) {
					if (waiting || dv.byteLength < HELLO_SIZE) break;
					if (dv.getUint32(0, true) !== LINK_MAGIC) return fail("not a kwnn link");
					waiting = true;
					at += HELLO_SIZE;
					void hello(dv.getUint32(4, true));
					break;
				}
				if (dv.byteLength < SUBMIT_SIZE) break;
				if (dv.getUint32(0, true) !== LINK_SUBMIT) return fail(`unknown frame ${dv.getUint32(0, true)}`);
				const id = dv.getUint32(4, true), cmdSize = dv.getUint32(8, true), nbufs = dv.getUint32(12, true), replySize = dv.getUint32(16, true);
				if (cmdSize > NN_MAX_CMD || nbufs > NN_MAX_BUFS || replySize > NN_MAX_REPLY) return fail("a job larger than the device takes");
				let size = SUBMIT_SIZE + nbufs * BUF_SIZE + cmdSize;
				if (dv.byteLength < SUBMIT_SIZE + nbufs * BUF_SIZE) break;
				let room = 0;
				for (let i = 0; i < nbufs; i++) {
					const o = SUBMIT_SIZE + i * BUF_SIZE;
					const n = Number(dv.getBigUint64(o, true));
					if (dv.getUint32(o + 8, true) & NN_BUF_READ) size += n;
					room += (n + 15) & ~15;
				}
				if (dv.byteLength < size) {
					// (room for the whole frame at once, where it says how long it is)
					if (c.have.length < at + size) {
						const more = new Uint8Array(Math.max(at + size, c.have.length * 2));
						more.set(c.have.subarray(0, c.n));
						c.have = more;
					}
					break;
				}
				this.#submit(c, id, c.have.subarray(at, at + size), cmdSize, nbufs, replySize, room);
				at += size;
			}
			if (at) {
				c.have.copyWithin(0, at, c.n);
				c.n -= at;
				// (a large frame's room is not kept for the small ones after it)
				if (c.have.length > (4 << 20) && c.n < 4096) c.have = c.have.slice(0, 4096);
			}
		};
		return {
			feed: (bytes) => {
				if (!c.open) return;
				if (c.n + bytes.length > c.have.length) {
					const more = new Uint8Array(Math.max(c.n + bytes.length, c.have.length * 2));
					more.set(c.have.subarray(0, c.n));
					c.have = more;
				}
				c.have.set(bytes, c.n);
				c.n += bytes.length;
				pump();
			},
			close,
		};
	}

	/** Lay a job's frame out as the driver lays out a struct kwnn_hjob, and submit it. */
	#submit(c: Conn, id: number, frame: Uint8Array, cmdSize: number, nbufs: number, replySize: number, room: number): void {
		const fdv = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
		const head = NN_HJOB_SIZE + nbufs * (NN_HBUF_SIZE + NN_HSEG_SIZE);
		const total = ((head + 15) & ~15) + ((cmdSize + 15) & ~15) + ((replySize + 15) & ~15) + room;
		const at = this.#alloc(total);
		const u8 = this.#u8();
		const dv = new DataView(this.#memory.buffer);
		const bufsAt = at + NN_HJOB_SIZE, segsAt = bufsAt + nbufs * NN_HBUF_SIZE;
		const cmdAt = at + ((head + 15) & ~15), replyAt = cmdAt + ((cmdSize + 15) & ~15);
		let dataAt = replyAt + ((replySize + 15) & ~15);
		let from = SUBMIT_SIZE + nbufs * BUF_SIZE;
		u8.set(frame.subarray(from, from + cmdSize), cmdAt);
		from += cmdSize;
		const writes: Array<[number, number]> = [];
		for (let i = 0; i < nbufs; i++) {
			const o = SUBMIT_SIZE + i * BUF_SIZE;
			const size = Number(fdv.getBigUint64(o, true)), flags = fdv.getUint32(o + 8, true);
			if (flags & NN_BUF_READ) (u8.set(frame.subarray(from, from + size), dataAt), (from += size));
			if (flags & NN_BUF_WRITE) writes.push([dataAt, size]);
			const s = segsAt + i * NN_HSEG_SIZE, h = bufsAt + i * NN_HBUF_SIZE;
			dv.setBigUint64(s, BigInt(dataAt), true);
			dv.setBigUint64(s + 8, BigInt(size), true);
			dv.setBigUint64(h, BigInt(s), true);
			dv.setUint32(h + 8, 1, true);
			dv.setUint32(h + 12, flags, true);
			dv.setBigUint64(h + 16, BigInt(size), true);
			dataAt += (size + 15) & ~15;
		}
		dv.setUint32(at, c.ctx, true);
		dv.setUint32(at + 4, id, true);
		dv.setBigUint64(at + 8, BigInt(cmdAt), true);
		dv.setUint32(at + 16, cmdSize, true);
		dv.setUint32(at + 20, nbufs, true);
		dv.setBigUint64(at + 24, BigInt(bufsAt), true);
		dv.setBigUint64(at + 32, BigInt(replyAt), true);
		dv.setUint32(at + 40, replySize, true);
		// (the struct's padding: this block's size, for its release)
		dv.setUint32(at + 44, total, true);
		const f: Flight = { conn: c, id, at, replyAt, writes };
		const key = `${c.ctx}:${id}`;
		this.#flights.set(key, f);
		const r = this.#k.wasm_driver_nn_submit(at);
		if (r) {
			this.#flights.delete(key);
			this.#done(f, r, 0);
		}
	}
}
