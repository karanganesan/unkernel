#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// The blur demo's graph on WebNN in a headless Chrome on this host, with no
// guest: the plain way of what .agents/nn.md's demo sends through the
// device (the guest's tool knows faster ways and picks by measuring:
// guest/src/kwnn-tool.h, which test/nn/check.mjs --direct runs on the page
// too), run directly on navigator.ml to show that the graph works and what
// it costs.
//
//   node test/nn/blur.mjs [--image FILE] [--size WxH] [--sigma S] [--out DIR]
//        [--browser BIN] [--flags "FLAG ..."] [--runs N]
//
// A Gaussian blur is a convolution, so it needs no model file: the picture
// goes in as it is in memory (uint8, [1, H, W, 4], RGBA), and the graph is
//
//   cast to float32 -> pad (reflection, radius r) -> conv2d 1 x k -> conv2d k x 1
//     -> clamp 0..255 -> roundEven -> cast to uint8
//
// with the two convolutions depthwise (groups = 4: each channel by itself)
// and their filter the 1-D Gaussian of sigma S (k = 2r + 1, r = ceil(3 S)),
// a constant. Which data types `cast` takes and whether `pad` reflects are
// asked of the context (opSupportLimits(), a try): where it cannot, the
// page converts to float32 itself, or pads with the edge or with zeros,
// and says so. The result is compared with the same blur in JavaScript
// (float32, the same order of operations).
//
// --image: anything the browser decodes (SVG, PNG, JPEG), drawn into the
// size on white, aspect kept; default assets/logo-wordmark.svg. --out
// writes blur-in.png and blur-out.png there. Exit 0 when the graph ran and
// no channel differs from the reference by more than 1; 2 without WebNN.
// The browser and its flags are test/nn/probe.mjs's.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { homedir, tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const args = process.argv.slice(2);
const opt = (name, dflt) => {
	const i = args.indexOf(name);
	return i >= 0 ? args[i + 1] : dflt;
};
const image = resolve(opt("--image", join(root, "assets/logo-wordmark.svg")));
const [width, height] = opt("--size", "1280x720").split("x").map(Number);
const sigma = Number(opt("--sigma", "6"));
const runs = Number(opt("--runs", "9"));
const out = opt("--out");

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
async function page(cfg) {
	const post = (path, body, type) => fetch(path, { method: "POST", body, headers: type ? { "content-type": type } : {} });
	const r = { ml: typeof navigator.ml === "object", notes: [] };
	try {
		if (!r.ml) return post("/done", JSON.stringify(r));
		const { width: W, height: H, sigma, runs } = cfg;

		// The picture: drawn on white into W x H, aspect kept.
		const img = new Image();
		img.src = "/image";
		await img.decode();
		const canvas = new OffscreenCanvas(W, H);
		const c2d = canvas.getContext("2d", { willReadFrequently: true });
		c2d.fillStyle = "#fff";
		c2d.fillRect(0, 0, W, H);
		const iw = img.naturalWidth || W, ih = img.naturalHeight || H;
		const s = Math.min((W * 0.9) / iw, (H * 0.9) / ih);
		c2d.drawImage(img, (W - iw * s) / 2, (H - ih * s) / 2, iw * s, ih * s);
		const src = c2d.getImageData(0, 0, W, H).data; // Uint8ClampedArray, RGBA
		await post("/png?name=blur-in.png", await canvas.convertToBlob({ type: "image/png" }));

		// The 1-D Gaussian.
		const rad = Math.ceil(3 * sigma), k = 2 * rad + 1;
		const g = new Float32Array(k);
		let sum = 0;
		for (let i = 0; i < k; i++) sum += g[i] = Math.exp(-((i - rad) ** 2) / (2 * sigma * sigma));
		for (let i = 0; i < k; i++) g[i] /= sum;
		r.kernel = { sigma, radius: rad, taps: k };

		const ctx = await navigator.ml.createContext();
		const lim = ctx.opSupportLimits();
		const takes = (op, operand, type) => !!lim[op]?.[operand]?.dataTypes?.includes(type);
		// What this context can do decides the graph's shape; nothing is assumed.
		const bytesIn = takes("cast", "input", "uint8") && lim.input.dataTypes.includes("uint8");
		const bytesOut = takes("cast", "output", "uint8") && lim.output.dataTypes.includes("uint8");
		if (!bytesIn) r.notes.push("cast takes no uint8: the page converts the picture to float32");
		if (!bytesOut) r.notes.push("cast gives no uint8: the page converts the result from float32");
		const nhwc = lim.preferredInputLayout !== "nchw";
		r.layout = lim.preferredInputLayout;

		const C = 4;
		const b = new MLGraphBuilder(ctx);
		const x = b.input("image", { dataType: bytesIn ? "uint8" : "float32", shape: [1, H, W, C] });
		let y = bytesIn ? b.cast(x, "float32") : x;
		// Reflection keeps the borders from darkening; a context without it pads with the edge, or zeros.
		let padded = null;
		for (const mode of ["reflection", "edge", "constant"]) {
			try {
				padded = b.pad(y, [0, rad, rad, 0], [0, rad, rad, 0], { mode });
				r.padding = mode;
				break;
			} catch (e) {
				r.notes.push(`pad ${mode}: ${e.message}`);
			}
		}
		y = padded;
		// One filter per channel (groups = C): [C, 1, k, 1] and [C, k, 1, 1] in ohwi.
		const row = new Float32Array(C * k), col = new Float32Array(C * k);
		for (let c = 0; c < C; c++) for (let i = 0; i < k; i++) row[c * k + i] = col[c * k + i] = g[i];
		const conv = { inputLayout: "nhwc", filterLayout: "ohwi", groups: C };
		y = b.conv2d(y, b.constant({ dataType: "float32", shape: [C, 1, k, 1] }, row), conv);
		y = b.conv2d(y, b.constant({ dataType: "float32", shape: [C, k, 1, 1] }, col), conv);
		if (bytesOut) y = b.cast(b.roundEven(b.clamp(y, { minValue: 0, maxValue: 255 })), "uint8");
		r.outShape = y.shape;
		let t0 = performance.now();
		const graph = await b.build({ blurred: y });
		r.buildMs = +(performance.now() - t0).toFixed(1);
		r.devices = graph.devices ? [...graph.devices] : null;
		if (!nhwc) r.notes.push("the context prefers nchw: the graph still names nhwc, which the backend converts");

		const tin = await ctx.createTensor({ dataType: bytesIn ? "uint8" : "float32", shape: [1, H, W, C], writable: true });
		const tout = await ctx.createTensor({ dataType: bytesOut ? "uint8" : "float32", shape: [1, H, W, C], readable: true });
		const input = bytesIn ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength) : new Float32Array(src);
		const output = bytesOut ? new Uint8Array(W * H * C) : new Float32Array(W * H * C);
		r.bytes = { in: input.byteLength, out: output.byteLength };
		const times = [];
		for (let i = 0; i < runs; i++) {
			t0 = performance.now();
			ctx.writeTensor(tin, new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
			ctx.dispatch(graph, { image: tin }, { blurred: tout });
			await ctx.readTensor(tout, new Uint8Array(output.buffer));
			times.push(performance.now() - t0);
		}
		r.firstMs = +times[0].toFixed(1);
		times.sort((a, c) => a - c);
		r.medianMs = +times[times.length >> 1].toFixed(1);
		r.minMs = +times[0].toFixed(1);
		const result = new Uint8ClampedArray(W * H * C);
		if (bytesOut) result.set(output);
		else for (let i = 0; i < result.length; i++) result[i] = Math.round(output[i]); // clamps
		c2d.putImageData(new ImageData(result, W, H), 0, 0);
		await post("/png?name=blur-out.png", await canvas.convertToBlob({ type: "image/png" }));

		// The same blur in JavaScript: float32, rows then columns, the padding the graph got.
		const at = (i, n) => {
			if (r.padding === "reflection") return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
			if (r.padding === "edge") return i < 0 ? 0 : i >= n ? n - 1 : i;
			return i < 0 || i >= n ? -1 : i;
		};
		t0 = performance.now();
		const PH = H + 2 * rad; // rows of the padded picture the first pass keeps
		const tmp = new Float32Array(PH * W * C);
		for (let py = 0; py < PH; py++) {
			const sy = at(py - rad, H);
			for (let px = 0; px < W; px++)
				for (let c = 0; c < C; c++) {
					let acc = 0;
					for (let i = 0; i < k; i++) {
						const sx = at(px + i - rad, W);
						const v = sy < 0 || sx < 0 ? 0 : src[(sy * W + sx) * C + c];
						acc = Math.fround(acc + Math.fround(g[i] * v));
					}
					tmp[(py * W + px) * C + c] = acc;
				}
		}
		let maxDiff = 0, differing = 0;
		for (let py = 0; py < H; py++)
			for (let px = 0; px < W; px++)
				for (let c = 0; c < C; c++) {
					let acc = 0;
					for (let i = 0; i < k; i++) acc = Math.fround(acc + Math.fround(g[i] * tmp[((py + i) * W + px) * C + c]));
					const want = Math.min(255, Math.max(0, acc));
					const d = Math.abs(result[(py * W + px) * C + c] - want);
					if (d > maxDiff) maxDiff = d;
					if (d > 0.5 + 1e-3) differing++;
				}
		r.jsMs = +(performance.now() - t0).toFixed(0);
		r.maxDiff = +maxDiff.toFixed(3);
		r.differing = differing;
		// How much the picture changed: the mean absolute difference from the source (0 would mean no blur).
		let change = 0;
		for (let i = 0; i < result.length; i++) change += Math.abs(result[i] - src[i]);
		r.meanChange = +(change / result.length).toFixed(2);
		ctx.destroy();
	} catch (e) {
		r.failed = `${e.name}: ${e.message}`;
	}
	return post("/done", JSON.stringify(r));
}

const types = { ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp" };
let finish;
const done = new Promise((r) => (finish = r));
const pngs = {};
const server = createServer(async (req, res) => {
	const url = new URL(req.url, "http://x");
	const body = async () => {
		const chunks = [];
		for await (const c of req) chunks.push(c);
		return Buffer.concat(chunks);
	};
	if (req.method === "POST" && url.pathname === "/done") {
		const b = await body();
		res.end();
		finish(JSON.parse(b.toString()));
	} else if (req.method === "POST" && url.pathname === "/png") {
		pngs[url.searchParams.get("name") === "blur-in.png" ? "blur-in.png" : "blur-out.png"] = await body();
		res.end();
	} else if (url.pathname === "/image") {
		res.setHeader("content-type", types[extname(image).toLowerCase()] ?? "application/octet-stream");
		res.end(readFileSync(image));
	} else if (url.pathname === "/") {
		res.setHeader("content-type", "text/html");
		res.end(`<!doctype html><meta charset="utf-8"><title>kwnn blur</title><script type="module">(${page.toString()})(${JSON.stringify({ width, height, sigma, runs })})</script>`);
	} else {
		res.statusCode = 404;
		res.end();
	}
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const flags = ["--enable-features=WebMachineLearningNeuralNetwork", ...(opt("--flags", "") || "").split(" ").filter(Boolean)];
const browser = findChrome();
const profile = mkdtempSync(join(tmpdir(), "kwnn-blur-"));
const chrome = spawn(browser, ["--headless", "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader", ...flags, `--user-data-dir=${profile}`, "--remote-debugging-port=0", `http://127.0.0.1:${server.address().port}/`], { stdio: "ignore" });
const timeout = setTimeout(() => finish({ ml: true, failed: "the page did not answer within 300 s" }), 300_000);
const r = await done;
clearTimeout(timeout);
chrome.kill("SIGKILL");
server.close();
await new Promise((res) => setTimeout(res, 200));
rmSync(profile, { recursive: true, force: true });

if (!r.ml) {
	console.log("no navigator.ml in this browser: nothing to blur with");
	process.exit(2);
}
if (r.failed) {
	console.log(`FAILED: ${r.failed}`);
	for (const n of r.notes ?? []) console.log(`  note: ${n}`);
	process.exit(1);
}
if (out) {
	mkdirSync(out, { recursive: true });
	for (const [name, bytes] of Object.entries(pngs)) writeFileSync(join(out, name), bytes);
}
console.log(`picture: ${image.replace(root + "/", "")} drawn into ${width}x${height} RGBA (${r.bytes.in} bytes in, ${r.bytes.out} out)`);
console.log(`kernel: sigma ${r.kernel.sigma}, radius ${r.kernel.radius}, ${r.kernel.taps} taps, as two depthwise conv2d; padding ${r.padding}; layout ${r.layout}`);
console.log(`graph: built in ${r.buildMs} ms on ${r.devices ? r.devices.join(",") : "?"}; output shape [${r.outShape}]`);
console.log(`run (writeTensor, dispatch, readTensor): first ${r.firstMs} ms, median of ${runs} ${r.medianMs} ms, least ${r.minMs} ms`);
console.log(`the same blur in JavaScript: ${r.jsMs} ms; largest difference ${r.maxDiff} of 255, ${r.differing} channel values off by more than 0.5`);
console.log(`mean change from the source: ${r.meanChange} of 255`);
for (const n of r.notes) console.log(`note: ${n}`);
if (out) console.log(`wrote ${Object.keys(pngs).map((n) => join(out, n)).join(" and ")}`);
process.exit(r.maxDiff <= 1 ? 0 : 1);
