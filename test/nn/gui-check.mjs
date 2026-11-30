#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// The accelerator's window (`kwbox nn gui`, guest/src/kwnn-gui.c) on Node:
// the base shell with a display and the SDK's stand-in for WebNN, the
// window driven through the SDK's keyboard and pointer, checked by what it
// logs (--log) and by its pictures:
//
//   1  it starts, says what it draws on, and blurs the picture; the frame
//      has the picture on the left and another, smoother one on the right
//   2  Right changes sigma (a new graph, a new blur); a press on the slider
//      does too
//   3  C computes the same blur in C: the two differ by at most 1 of 255
//   4  Space lets the picture drift: blurs keep coming; D asks for the next
//      kind of device (a context each, one refused)
//   5  the Test page runs the tool's tests: none fails
//   6  the Info page, and Esc: the window ends, the display is black again
//   7  without an accelerator (no nn option) the window says so and blurs
//      in C
//
//   node test/nn/gui-check.mjs [--size WxH] [--out DIR] [--kernel FILE]
//
// --size is the display's (default 1280x720); --out DIR keeps a PNG of
// each page (blur.png, tests.png, info.png, none.png). Exit 0 when every
// check passed, 1 on a failure, 2 when it could not run.
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { crc32, deflateSync } from "node:zlib";
import { createKernel } from "../../js/node.ts";

const args = process.argv.slice(2);
const opt = (name, dflt) => (args.includes(name) ? args[args.indexOf(name) + 1] : dflt);
const [W, H] = opt("--size", "1280x720").split("x").map(Number);
const out = opt("--out") && resolve(opt("--out"));
const kernel = opt("--kernel") && resolve(opt("--kernel"));
if (out) mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let fails = 0;
const report = (name, ok, detail = "") => {
	console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
	if (!ok) fails++;
};

function png(frame) {
	const { width, height, data } = frame;
	const raw = Buffer.alloc((width * 3 + 1) * height);
	for (let y = 0; y < height; y++)
		for (let x = 0; x < width; x++) {
			const i = (y * width + x) * 4, o = y * (width * 3 + 1) + 1 + x * 3;
			raw[o] = data[i], raw[o + 1] = data[i + 1], raw[o + 2] = data[i + 2];
		}
	const chunk = (type, body) => {
		const b = Buffer.alloc(12 + body.length);
		b.writeUInt32BE(body.length, 0);
		b.write(type, 4, "latin1");
		body.copy(b, 8);
		b.writeUInt32BE(crc32(b.subarray(4, 8 + body.length)), 8 + body.length);
		return b;
	};
	const head = Buffer.alloc(13);
	head.writeUInt32BE(width, 0), head.writeUInt32BE(height, 4), head[8] = 8, head[9] = 2;
	return Buffer.concat([Buffer.from("\x89PNG\r\n\x1a\n", "latin1"), chunk("IHDR", head), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

// Linux key codes (input-event-codes.h).
const KEY = { ESC: 1, 2: 3, 3: 4, D: 32, C: 46, SPACE: 57, RIGHT: 106 };

/** Start the window in a machine with or without the accelerator: what the checks need of it. */
async function start(nn) {
	const vm = await createKernel({ kernel, nn, display: { width: W, height: H }, log: () => {} });
	if (nn) await vm.nn.ready;
	// (the node, usable, before the window looks for it)
	if (nn) for (let i = 0; i < 200 && !/^crw-rw-rw-/m.test((await vm.exec("sh", ["-c", "ls -l /dev/accel/ 2>/dev/null"])).stdout); i++) await sleep(20);
	const p = await vm.spawn("kwbox", ["nn", "gui", "--log"], { pty: false });
	let log = "";
	void (async () => {
		const dec = new TextDecoder();
		for await (const b of p.stdout) log += dec.decode(b, { stream: true });
	})().catch(() => {});
	void p.stderr.cancel();
	return {
		vm, p,
		get log() { return log; },
		async line(re, from = 0, ms = 60000) {
			for (const end = Date.now() + ms; Date.now() < end; await sleep(20)) {
				const m = re.exec(log.slice(from));
				if (m) return m;
			}
			throw new Error(`the window did not log ${re} within ${ms} ms; it logged:\n${log}`);
		},
		async key(code) {
			vm.evdev.key(code, true);
			vm.evdev.key(code, false);
			await sleep(60);
		},
		async shot(name) {
			await sleep(400);
			const f = await vm.readFrame();
			if (out && f) writeFileSync(join(out, `${name}.png`), png(f));
			return f;
		},
	};
}

/** The mean difference between horizontal neighbours in a box of a frame: high for a sharp picture, low for a blurred one. */
function roughness(f, x0, y0, x1, y1) {
	let sum = 0, n = 0;
	for (let y = y0; y < y1; y += 2)
		for (let x = x0; x < x1 - 1; x++) {
			const i = (y * f.width + x) * 4;
			sum += Math.abs(f.data[i] - f.data[i + 4]) + Math.abs(f.data[i + 1] - f.data[i + 5]) + Math.abs(f.data[i + 2] - f.data[i + 6]);
			n++;
		}
	return sum / n;
}

try {
	// (a stand-in with a GPU, and no context for an NPU: what D steps through)
	const g = await start({ fake: { devices: ["gpu"], refuseKinds: ["npu"] } });
	const ready = await g.line(/kwnn gui: ready (\d+)x(\d+) picture (\d+)x(\d+) scale (\d+) (.*)/);
	report("the window starts on the display", Number(ready[1]) === W && Number(ready[2]) === H && /^FakeMl/.test(ready[6]), ready[0]);
	const first = await g.line(/kwnn gui: blur sigma=4\.0 taps=25 ms=([\d.]+)/);
	let f = await g.shot("blur");
	// The two pictures' boxes: below the page names, the left and the right half.
	const top = Math.round(H * 0.25), bottom = Math.round(H * 0.6), q = Math.round(W / 4);
	const sharp = roughness(f, q - 80, top, q + 80, bottom), smooth = roughness(f, 3 * q - 80, top, 3 * q + 80, bottom);
	report("the picture and its blur are on the display", !!f && f.width === W && f.height === H && sharp > 12 && smooth < sharp / 3, `neighbouring pixels differ by ${sharp.toFixed(1)} on the left, ${smooth.toFixed(1)} on the right; the first blur took ${first[1]} ms`);

	let at = g.log.length;
	await g.key(KEY.RIGHT);
	const next = await g.line(/kwnn gui: blur sigma=4\.5 taps=29 /, at);
	report("Right: another sigma, another graph", !!next, next[0]);
	at = g.log.length;
	// A press at three quarters of the slider, whose box the window logs (kwnn-gui.c slider_box()).
	const [sx, sy, sw, sh] = (await g.line(/kwnn gui: slider (\d+) (\d+) (\d+) (\d+)/)).slice(1).map(Number);
	g.vm.evdev.moveTo((sx + sw * 0.75) / W, (sy + sh / 2) / H);
	g.vm.evdev.tabletButton(0x110, true);
	await sleep(80);
	g.vm.evdev.tabletButton(0x110, false);
	const slid = await g.line(/kwnn gui: blur sigma=(9\.0|9\.5) taps=\d+ /, at).catch((e) => e);
	report("a press on the slider sets sigma", !(slid instanceof Error), slid instanceof Error ? g.log.slice(at) : slid[0]);

	at = g.log.length;
	await g.key(KEY.C);
	const cpu = await g.line(/kwnn gui: cpu ms=([\d.]+) worst=(-?\d+)/, at, 180000);
	report("C: the same blur in C on the guest's CPU", Number(cpu[2]) >= 0 && Number(cpu[2]) <= 1, cpu[0]);

	at = g.log.length;
	await g.key(KEY.SPACE);
	const rate = await g.line(/(?:kwnn gui: blur [^\n]* fps=[\d.]+\n){2}kwnn gui: blur [^\n]* ms=([\d.]+) fps=([\d.]+)\n/, at);
	report("Space: the picture drifts, blur after blur", Number(rate[2]) > 0, `${rate[2]} blurs a second, ${rate[1]} ms each`);
	await g.key(KEY.SPACE);

	// D: the next kind of device, a new context each; one the host refuses leaves the window as it is.
	at = g.log.length;
	await g.key(KEY.D);
	await g.line(/kwnn gui: device cpu: FakeMl[^\n]*\n(?:[^]*?)kwnn gui: blur /, at);
	await g.key(KEY.D);
	const onGpu = await g.line(/kwnn gui: device gpu: FakeMl[^\n]*\n(?:[^]*?)kwnn gui: blur [^\n]*/, at);
	f = await g.shot("gpu");
	await g.key(KEY.D);
	const noNpu = await g.line(/kwnn gui: device npu refused/, at);
	await g.key(KEY.D);
	await g.line(/kwnn gui: device default: /, at);
	report("D: another kind of device, a new context", !!onGpu && !!noNpu && !!f, "default, cpu, gpu, npu (refused), default");

	at = g.log.length;
	await g.key(KEY[2]);
	const tests = await g.line(/kwnn gui: tests passed=(\d+) skipped=(\d+) failed=(\d+)/, at, 180000);
	await g.shot("tests");
	report("the Test page runs the tool's tests", Number(tests[1]) >= 9 && tests[3] === "0", tests[0]);
	await g.key(KEY[3]);
	await g.line(/kwnn gui: page Info/, at);
	f = await g.shot("info");
	report("the Info page", !!f && roughness(f, 0, Math.round(H * 0.2), W, Math.round(H * 0.5)) > 1);
	await g.key(KEY.ESC);
	const end = await g.p.ended;
	await sleep(200);
	f = await g.vm.readFrame();
	report("Esc ends the window", end.type === "exit" && end.code === 0 && /kwnn gui: quit after \d+ blurs/.test(g.log) && (!f || f.data.every((v, i) => (i & 3) === 3 || v === 0)), JSON.stringify(end));
	const trouble = (await g.vm.exec("dmesg", [])).stdout.split("\n").filter((l) => /WARNING|BUG|Oops|Call trace/.test(l));
	report("no kernel trouble", !trouble.length, trouble.join("; "));
	g.vm.stop();

	const none = await start(undefined);
	const said = await none.line(/kwnn gui: ready \d+x\d+ picture \d+x\d+ scale \d+ (no accelerator.*)/);
	const c = await none.line(/kwnn gui: cpu ms=([\d.]+) worst=-1/, 0, 180000);
	f = await none.shot("none");
	report("without an accelerator the window says so and blurs in C", !!f && roughness(f, 3 * q - 80, top, 3 * q + 80, bottom) < roughness(f, q - 80, top, q + 80, bottom) / 3, `${said[1]}; ${c[0]}`);
	await none.key(KEY.ESC);
	await none.p.ended;
	none.vm.stop();
} catch (e) {
	console.error(e?.stack || e);
	process.exit(fails ? 1 : 2);
}
console.log(fails ? `${fails} FAILED` : "all passed");
process.exit(fails ? 1 : 0);
