#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// The page's neural network option in headless Chromium: starts the page's
// Vite dev server (web/, on a free port, or --port N) with the local base
// bundle (KW_KERNEL: vendor/build/bundle/unkernel.wasm where it exists, or
// --kernel FILE; else the dev server's own choice, which without local
// distro images is the newest release), loads the page on the base shell
// (?distro=none: no image to fetch, and `kwbox nn` is in the base) and
// checks, in the real page:
//
//   1  the accelerator is on by default (KW.config.nn, no ?nn=), vm.nn
//      settles attached, the Environment tab's Neural networks row names
//      what the browser gave, and Settings has the option's box, ticked
//   2  `kwbox nn info` in the guest names the device, and `kwbox nn test`
//      passes
//   3  the launcher's Neural networks tile (Tools) opens the tool's window
//      on the page's display: its terminal shows the device, the canvas
//      (#fb) the picture and its blur (a screenshot: neighbouring pixels
//      differ much on the left half and little on the right), the blur was
//      computed by the browser (vm.nn.stats), and the row counts the
//      context; Right on the page's keyboard gives another graph
//   4  ?nn=0: nothing is asked of the browser: no vm.nn, no row, and the
//      guest has no /dev/accel
//
// With --no-feature Chromium starts without the WebNN feature, as a browser
// that has none: the row must say "no accelerator" and where the flag is,
// the option's note that this boot has none, the guest must have no device
// (`kwbox nn info` exits 3), and the tile's window must open all the same
// and blur in C.
//
//   node test/nn/page-check.mjs [--kernel FILE] [--built] [--inline] [--cpus N] [--no-feature] [--port N] [--shots DIR] [--chrome BIN] [--timeout S] [--verbose]
//
// --built: the built Node server (web/.output) instead of the dev server;
// its kernel is the one the build took (build with
// KW_KERNEL=../vendor/build/bundle/unkernel.wasm pnpm build:web for the
// local base), --kernel is not used. --inline: ?worker=0 (default the page's
// worker mode, where WebNN's end is the kernel worker's navigator.ml).
// --cpus N: the SMP kernel. --shots DIR keeps pictures of the page
// (settings.png, window.png, page.png). The browser: BIN, $CHROME, else the
// newest Playwright Chromium, started as test/nn/check.mjs starts it. Exit 0
// when every check passed, 1 on a failure, 2 when it could not run.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer as netServer } from "node:net";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { inflateSync } from "node:zlib";
import { sleep, startServer } from "../../web/test/lib.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const build = process.env.KW_BUILD ? resolve(process.env.KW_BUILD) : join(root, "vendor/build");
const args = process.argv.slice(2);
const opt = (n, d) => (args.includes(n) ? args[args.indexOf(n) + 1] : d);
const kernel = opt("--kernel", existsSync(join(build, "bundle/unkernel.wasm")) ? join(build, "bundle/unkernel.wasm") : "");
const timeout = Number(opt("--timeout", "600")) * 1000;
const inline = args.includes("--inline");
const built = args.includes("--built");
const feature = !args.includes("--no-feature");
const verbose = args.includes("--verbose");
const cpus = Number(opt("--cpus", "1"));
const shots = opt("--shots") && resolve(opt("--shots"));
if (shots) mkdirSync(shots, { recursive: true });
const t0 = performance.now();
const secs = () => ((performance.now() - t0) / 1000).toFixed(1);
const say = (s) => console.log(`[${secs()}] ${s}`);

let fails = 0;
const report = (name, ok, detail) => {
	console.log(`${ok ? "PASS" : "FAIL"} ${name}  ${detail}`);
	if (!ok) fails++;
};

function chromium() {
	const explicit = opt("--chrome", process.env.CHROME);
	if (explicit) return explicit;
	for (const base of [process.env.PLAYWRIGHT_BROWSERS_PATH, join(homedir(), ".cache/ms-playwright"), "/opt/pw-browsers"]) {
		if (!base || !existsSync(base)) continue;
		const dirs = readdirSync(base).filter((d) => /^chromium-\d+$/.test(d)).sort((a, b) => Number(b.slice(9)) - Number(a.slice(9)));
		for (const d of dirs) {
			const p = join(base, d, "chrome-linux64/chrome");
			if (existsSync(p)) return p;
		}
		if (existsSync(join(base, "chromium"))) return join(base, "chromium");
	}
	return "chromium";
}

/** Decode an 8-bit RGB or RGBA PNG (Page.captureScreenshot's) to { width, height, rgba }. */
function decodePng(buf) {
	let at = 8, width = 0, height = 0, type = 0;
	const idat = [];
	while (at < buf.length) {
		const len = buf.readUInt32BE(at), name = buf.toString("latin1", at + 4, at + 8), data = buf.subarray(at + 8, at + 8 + len);
		if (name === "IHDR") { width = data.readUInt32BE(0); height = data.readUInt32BE(4); type = data[9]; }
		else if (name === "IDAT") idat.push(data);
		at += 12 + len;
	}
	const bpp = type === 6 ? 4 : 3, raw = inflateSync(Buffer.concat(idat)), stride = width * bpp, rgba = new Uint8Array(width * height * 4);
	let prev = new Uint8Array(stride);
	for (let y = 0; y < height; y++) {
		const f = raw[y * (stride + 1)], line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), cur = new Uint8Array(stride);
		for (let i = 0; i < stride; i++) {
			const a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
			const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
			cur[i] = (line[i] + [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][f]) & 255;
		}
		for (let x = 0; x < width; x++) rgba.set([cur[x * bpp], cur[x * bpp + 1], cur[x * bpp + 2], 255], (y * width + x) * 4);
		prev = cur;
	}
	return { width, height, rgba };
}

/** The mean difference between horizontal neighbours in a box of a picture: high for a sharp picture, low for a blurred one. */
function roughness(img, x0, y0, x1, y1) {
	let sum = 0, n = 0;
	for (let y = Math.round(y0); y < y1; y += 2)
		for (let x = Math.round(x0); x < x1 - 1; x++) {
			const i = (y * img.width + x) * 4;
			sum += Math.abs(img.rgba[i] - img.rgba[i + 4]) + Math.abs(img.rgba[i + 1] - img.rgba[i + 5]) + Math.abs(img.rgba[i + 2] - img.rgba[i + 6]);
			n++;
		}
	return n ? sum / n : 0;
}

const port = Number(opt("--port", "0")) || await new Promise((r) => {
	const s = netServer().listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => r(p)); });
});
say(built ? `built server (web/.output) on 127.0.0.1:${port}` : `dev server on 127.0.0.1:${port}${kernel ? ` with KW_KERNEL=${kernel}` : ""}`);
const server = await startServer({ port, host: "127.0.0.1", dev: !built, env: kernel && !built ? { KW_KERNEL: resolve(kernel) } : {} }).catch((e) => {
	console.error(`the ${built ? "built" : "dev"} server did not start: ${e.message}`);
	process.exit(2);
});
const chromeBin = chromium();
const profile = mkdtempSync(join(tmpdir(), "kw-nnpage-"));
const dport = 30000 + Math.floor(Math.random() * 20000);
// As test/nn/check.mjs: WebNN's contexts are made through the GPU process (--enable-unsafe-swiftshader where there is no GPU).
const chrome = spawn(chromeBin, ["--headless", "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader", "--no-first-run",
	...(feature ? ["--enable-features=WebMachineLearningNeuralNetwork"] : []),
	"--hide-scrollbars", "--window-size=1280,800", `--remote-debugging-port=${dport}`, `--user-data-dir=${profile}`, "about:blank"],
	{ stdio: ["ignore", "ignore", verbose ? "inherit" : "ignore"] });
say(`${chromeBin} ${feature ? "with" : "without"} the WebNN feature`);
const cleanup = async () => {
	chrome.kill("SIGKILL");
	await server.kill();
	rmSync(profile, { recursive: true, force: true });
};
const watchdog = setTimeout(async () => {
	console.error(`no result within ${timeout / 1000} s`);
	await cleanup();
	process.exit(2);
}, timeout);

try {
	let target;
	for (let i = 0; i < 100 && !target; i++) {
		await sleep(100);
		try { target = (await (await fetch(`http://127.0.0.1:${dport}/json/list`)).json()).find((t) => t.type === "page"); } catch {}
	}
	if (!target) throw new Error(`${chromeBin} did not start`);
	const ws = new WebSocket(target.webSocketDebuggerUrl);
	await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
	let id = 0;
	const pending = new Map();
	ws.onmessage = (m) => {
		const msg = JSON.parse(m.data);
		if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
		if (msg.method === "Runtime.consoleAPICalled") {
			const line = msg.params.args.map((a) => a.value ?? a.description).join(" ");
			if (verbose || /neural|kwnn|webnn/i.test(line)) say(`page: ${line.slice(0, 300)}`);
		}
		if (msg.method === "Inspector.targetCrashed") {
			console.error(`[${secs()}] the page crashed`);
			void cleanup().then(() => process.exit(2));
		}
	};
	const send = (method, params = {}) => new Promise((r) => {
		pending.set(++id, r);
		ws.send(JSON.stringify({ id, method, params }));
	});
	const evaluate = async (expression) => {
		const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
		if (r.result?.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description ?? r.result.exceptionDetails.text);
		return r.result?.result?.value;
	};
	const waitFor = async (expression, ms, step = 200) => {
		const end = performance.now() + ms;
		for (;;) {
			const v = await evaluate(expression).catch(() => undefined);
			if (v || performance.now() > end) return v;
			await sleep(step);
		}
	};
	// The base shell: sh, as root.
	const sh = (cmd, ms = 120000) => evaluate(`KW.vm.exec("sh", ["-c", ${JSON.stringify(cmd)}], { timeout: ${ms} }).then((r) => ({ code: r.exitCode, out: (r.stdout + r.stderr).trim() }))`);
	const openPage = async (u) => {
		say(`open ${u}`);
		await send("Page.navigate", { url: u });
		await sleep(500);
		if (!await waitFor("typeof globalThis.KW?.ready === 'function'", 120000)) throw new Error("the page did not load");
		await evaluate("KW.ready().then(() => 1)");
	};
	const row = () => evaluate(`KW.ui.diagText().split("\\n").find((x) => /\\] Neural networks: /.test(x))?.trim() ?? ""`);
	const rowAt = async (re, ms = 15000) => (await waitFor(`(() => { const l = KW.ui.diagText().split("\\n").find((x) => /\\] Neural networks: /.test(x)); return l && ${re}.test(l) ? l.trim() : ""; })()`, ms)) || (await row()) || "(no Neural networks row)";
	const shot = async (name, clip) => {
		const s = await send("Page.captureScreenshot", { format: "png", ...(clip ? { clip: { ...clip, scale: 1 } } : {}) });
		const png = Buffer.from(s.result.data, "base64");
		if (shots) writeFileSync(join(shots, name), png);
		return png;
	};
	const nnState = async () => JSON.parse(await evaluate("JSON.stringify(KW.vm.nn ? { status: KW.vm.nn.status, stats: KW.vm.nn.stats, contexts: KW.vm.nn.contexts } : null)"));
	await send("Inspector.enable");
	await send("Runtime.enable");
	await send("Page.enable");
	const base = `http://127.0.0.1:${port}/?distro=none&cpus=${cpus}&data=0&autosuspend=0&askleave=0&autohide=0${inline ? "&worker=0" : ""}`;

	// 1: on by default, and what the browser gave
	await openPage(base);
	const cfg = JSON.parse(await evaluate("JSON.stringify({ nn: KW.config.nn, worker: KW.config.worker, cpus: KW.config.cpus, ml: typeof navigator.ml })"));
	say(`config: ${JSON.stringify(cfg)}`);
	await evaluate("KW.vm.nn ? KW.vm.nn.ready.then(() => 1, () => 0) : 0");
	const st = await nnState();
	if (feature) {
		const r1 = await rowAt("/\\[pass\\] Neural networks: /");
		say(`row: ${r1}`);
		report("the accelerator is on by default, and the browser gave one", cfg.nn === true && st?.status.state === "attached" && /WebNN/.test(st.status.description ?? "") && /\[pass\] Neural networks: WebNN/.test(r1) && r1.includes("/dev/accel/accel0"),
			`${JSON.stringify(cfg)}; status ${JSON.stringify(st?.status)}; ${r1.slice(0, 200)}`);
	} else {
		const r1 = await rowAt("/\\[info\\] Neural networks: no accelerator/");
		say(`row: ${r1}`);
		report("a browser without WebNN: the row says there is no accelerator, and where the flag is", cfg.nn === true && cfg.ml === "undefined" && st?.status.state === "absent" && /navigator\.ml/.test(st.status.why ?? "") && /\[info\] Neural networks: no accelerator/.test(r1) && r1.includes("chrome://flags/#web-machine-learning-neural-network"),
			`${JSON.stringify(cfg)}; status ${JSON.stringify(st?.status)}; ${r1.slice(0, 300)}`);
	}
	// The option's box in Settings (Display and sound) and its note.
	const box = JSON.parse(await evaluate(`(async () => {
		const until = async (f) => { for (let i = 0; i < 50 && !f(); i++) await new Promise((r) => setTimeout(r, 100)); return f(); };
		document.querySelector("#dock-settings")?.click();
		const tab = await until(() => document.getElementById("tab-display"));
		tab?.click();
		const el = await until(() => document.getElementById("opt-nn"));
		el?.scrollIntoView({ block: "center" });
		const label = el?.closest("label") ?? el?.parentElement;
		return JSON.stringify(el ? { checked: el.checked, disabled: el.disabled, text: (label?.innerText ?? "").replace(/\\s+/g, " ").trim() } : null);
	})()`));
	if (shots) await shot("settings.png");
	report("the option's box in Settings", !!box && box.checked === true && box.disabled === false && /Neural networks/.test(box.text) && (feature ? /where it has one/.test(box.text) : /This boot has none/.test(box.text)), JSON.stringify(box));
	await evaluate(`document.querySelector('button[aria-label="Close Settings"]')?.click(), 1`).catch(() => {});
	await sleep(300);

	// 2: the guest's tool on the device
	// (the node appears a moment after the device: the hotplug helper makes it)
	if (feature) await waitFor(`KW.vm.exec("sh", ["-c", "test -c /dev/accel/accel0"]).then((r) => r.exitCode === 0)`, 20000, 300);
	const info = await sh("kwbox nn info");
	const dev = await sh("ls -l /dev/accel/ 2>&1; dmesg | grep -i kwnn");
	say(`guest: ${info.out.split("\n").slice(0, 3).join(" | ")} || ${dev.out.replace(/\n/g, " | ").slice(0, 300)}`);
	if (feature) {
		report("kwbox nn info names the device", info.code === 0 && /\/dev\/accel\/accel0/.test(info.out) && /WebNN/.test(info.out), `exit ${info.code}; ${info.out.split("\n").slice(0, 4).join(" | ")}`);
		const test = await sh("kwbox nn test", 300000);
		const sum = /(\d+) passed, (\d+) skipped, (\d+) failure/.exec(test.out);
		report("kwbox nn test passes", test.code === 0 && !!sum && Number(sum[1]) >= 9 && sum[3] === "0", `exit ${test.code}; ${sum?.[0] ?? test.out.slice(-400)}`);
	} else {
		report("the guest has no device, and its tool says so", info.code === 3 && /no accelerator/.test(info.out) && /No such file|cannot access/.test(dev.out) && /kwnn: no accelerator/.test(dev.out), `exit ${info.code}; ${info.out.split("\n")[0]}; ${dev.out.replace(/\n/g, " | ").slice(0, 300)}`);
	}

	// 3: the launcher's tile, and its window on the page's display
	// (in worker mode the counters come with the worker's reports: wait until they stand still)
	let before = await nnState();
	for (let i = 0; i < 10 && before; i++) {
		await sleep(1200);
		const next = await nnState();
		if (JSON.stringify(next.stats) === JSON.stringify(before.stats)) break;
		before = next;
	}
	const clicked = await evaluate(`(async () => {
		const until = async (f) => { for (let i = 0; i < 50 && !f(); i++) await new Promise((r) => setTimeout(r, 100)); return f(); };
		await until(() => document.querySelector("#dock-launcher"));
		if (!document.querySelector("#launcher")) document.querySelector("#dock-launcher").click();
		const folder = await until(() => document.querySelector('#launcher-grid [data-folder="tools"]'));
		if (!folder) return "no Tools folder";
		folder.click();
		const b = await until(() => document.querySelector('#launcher-folder [data-app="kwnn"]'));
		if (!b) return "no Neural networks tile";
		if (b.getAttribute("aria-disabled") === "true") return "disabled: " + b.title;
		b.click();
		return "clicked";
	})()`);
	say(`the Neural networks tile: ${clicked}`);
	const rectOf = `(() => { const c = document.getElementById("fb"); if (!c) return null; const r = c.getBoundingClientRect(); return r.width > 50 && r.height > 50 ? JSON.stringify({ x: r.x, y: r.y, width: r.width, height: r.height, w: c.width, h: c.height }) : null; })()`;
	// The window's two pictures: wait until the right one is the left one's blur (in C without an accelerator, which takes longer).
	let rect = null, sharp = 0, smooth = 0, png;
	for (const end = performance.now() + (feature ? 60000 : 180000); performance.now() < end; await sleep(500)) {
		rect = JSON.parse(await evaluate(rectOf).catch(() => "null") ?? "null");
		if (!rect) continue;
		png = await shot("window.png", { x: rect.x, y: rect.y, width: rect.width, height: rect.height });
		const img = decodePng(png), q = img.width / 4;
		sharp = roughness(img, q - q / 3, img.height * 0.25, q + q / 3, img.height * 0.6);
		smooth = roughness(img, 3 * q - q / 3, img.height * 0.25, 3 * q + q / 3, img.height * 0.6);
		if (sharp > 8 && smooth > 0.2 && smooth < sharp / 3) break;
	}
	const term = await evaluate(`(() => { const w = KW.windows.list().find((x) => x.name === "kwnn" || /neural/i.test(x.name ?? "")); return w ? KW.windows.text(w.n).trim() : "(no terminal of the app: " + JSON.stringify(KW.windows.list().map((x) => x.name)) + ")"; })()`).catch((e) => e.message);
	report("the tile opens the tool's window on the page's display", clicked === "clicked" && !!rect && sharp > 8 && smooth > 0.2 && smooth < sharp / 3,
		`tile ${clicked}; canvas ${rect ? `${rect.w}x${rect.h} shown at ${Math.round(rect.width)}x${Math.round(rect.height)}` : "none"}; neighbouring pixels differ by ${sharp.toFixed(1)} on the left, ${smooth.toFixed(1)} on the right`);
	if (!rect) console.log(`--- the app's terminal:\n${term}`);
	if (feature) {
		report("its terminal shows the device", /^device\s+\/dev\/accel\/accel0 \(kwnn/m.test(term), term.split("\n").filter((l) => /^(device|host|\$ kwbox)/.test(l)).slice(0, 4).join(" | ").slice(0, 300));
		const r3 = await rowAt("/1 context open now/");
		const after = await nnState();
		report("the blur was the browser's, and the row counts it", after.stats.dispatches > before.stats.dispatches && after.stats.graphs > before.stats.graphs && after.stats.contexts === 1 && /1 context open now/.test(r3) && after.stats.failed === before.stats.failed,
			`contexts ${after.stats.contexts}, graphs ${before.stats.graphs} -> ${after.stats.graphs}, computations ${before.stats.dispatches} -> ${after.stats.dispatches}, failed jobs ${before.stats.failed} -> ${after.stats.failed}; ${r3.slice(0, 260)}`);
		// The page's keyboard reaches the window: Right is another sigma, so another graph.
		if (rect) {
			const cx = rect.x + rect.width / 2, cy = rect.y + rect.height * 0.4;
			for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x: cx, y: cy, button: "left", clickCount: 1 });
			await sleep(300);
			for (const type of ["rawKeyDown", "keyUp"]) await send("Input.dispatchKeyEvent", { type, key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39, nativeVirtualKeyCode: 39 });
			const more = await waitFor(`KW.vm.nn.stats.graphs > ${after.stats.graphs} && KW.vm.nn.stats.graphs`, 20000);
			report("Right on the page's keyboard: another graph", !!more, `graphs ${after.stats.graphs} -> ${more || (await nnState()).stats.graphs}`);
			await sleep(600);
			await shot("window.png", { x: rect.x, y: rect.y, width: rect.width, height: rect.height });
		}
	} else {
		report("its terminal says there is no accelerator", /^kwnn: no accelerator: /m.test(term), term.split("\n").filter((l) => /^(kwnn:|\$ kwbox)/.test(l)).slice(0, 3).join(" | ").slice(0, 300));
	}
	if (shots) await shot("page.png");
	// The window ends with its process (no pkill in the base shell).
	await sh(`for p in /proc/[0-9]*; do case "$(tr '\\0' ' ' < $p/cmdline 2>/dev/null)" in "kwbox nn gui"*) kill \${p#/proc/};; esac; done; true`);
	const gone = await waitFor(`!(${rectOf}) && 1`, 20000);
	const trouble = (await sh("dmesg")).out.split("\n").filter((l) => /WARNING|BUG|Oops|Call trace/.test(l));
	report("the window ends, no kernel trouble", !!gone && !trouble.length, trouble.join("; ") || "the display closed");

	// 4: off
	await openPage(`${base}&nn=0`);
	const off = JSON.parse(await evaluate("JSON.stringify({ nn: KW.config.nn, vm: !!KW.vm.nn })"));
	await sleep(1500);
	const rowOff = await row();
	const devOff = await sh("ls /dev/accel 2>&1; kwbox nn info >/dev/null 2>&1; echo exit $?; dmesg | grep -c kwnn");
	report("?nn=0: no accelerator is asked for", off.nn === false && off.vm === false && rowOff === "" && /exit 3/.test(devOff.out) && /No such file|cannot access/.test(devOff.out),
		`${JSON.stringify(off)}; row "${rowOff}"; guest: ${devOff.out.replace(/\n/g, " | ")}`);
} catch (e) {
	console.error(`error: ${e.stack ?? e}`);
	fails = fails || -1;
} finally {
	clearTimeout(watchdog);
	await cleanup();
}
console.log(fails === 0 ? `all passed (${secs()} s)` : fails < 0 ? "could not run" : `${fails} failed`);
process.exit(fails === 0 ? 0 : fails < 0 ? 2 : 1);
