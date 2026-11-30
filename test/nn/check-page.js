// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// The page of check.mjs: boots unkernel from its sources (/js/web.ts) on
// the base shell with `nn: true`, so the guest's accelerator is this
// browser's WebNN (the page's navigator.ml, or the kernel worker's with
// worker=1), runs the steps in the guest through vm.exec() and posts what
// they printed; the harness judges. Query: worker=1, cpus=N, mem=MIB,
// steps=NAME,NAME (of info, test, blur, bench, devices), size=WxH and sigma=S (the
// blur), cmd=SHELL (one more step, "cmd"), direct=1 (the same blur on
// navigator.ml from this page, for the guest's overhead), options=JSON
// (MLContextOptions for the guest's programs: nn.contextOptions), gui=WxH
// (a display of that size and the tool's window on it, `kwbox nn gui`:
// its blur, then the same in C, a picture of each posted as a PNG).
const q = new URLSearchParams(location.search);
const { createKernel } = await import("/js/web.ts");
const t0 = performance.now();
const secs = () => ((performance.now() - t0) / 1000).toFixed(1);

const post = (path, body) => fetch(path, { method: "POST", body }).catch(() => {});
function log(s) {
	const line = `[${secs()}] ${s}`;
	document.getElementById("log").append(line + "\n");
	post("/log", line);
}
addEventListener("error", (e) => log(`error: ${e.message}`));
addEventListener("unhandledrejection", (e) => log(`error: ${e.reason?.stack || e.reason}`));

const [W, H] = (q.get("size") || "640x480").split("x").map(Number);
const sigma = Number(q.get("sigma") || 4);

/** The picture `kwbox nn blur test:WxH` makes (guest/src/kwnn.c test_picture()). */
function testPicture(w, h) {
	const p = new Uint8Array(w * h * 4);
	for (let y = 0; y < h; y++)
		for (let x = 0; x < w; x++) {
			const i = (y * w + x) * 4, check = ((x >> 5) ^ (y >> 5)) & 1;
			const d = Math.hypot(x - w * 0.5, y - h * 0.5), ring = d % 48 < 6;
			p[i] = ring ? 255 : Math.trunc((x * 255) / (w > 1 ? w - 1 : 1));
			p[i + 1] = ring ? 255 : check ? 220 : 40;
			p[i + 2] = ring ? 255 : Math.trunc((y * 255) / (h > 1 ? h - 1 : 1));
			p[i + 3] = 255;
			if (((x + y) & 15) === 0) p[i] = p[i + 1] = p[i + 2] = 0;
		}
	return p;
}

/**
 * The blur's graph on this thread's navigator.ml, built the way the guest's tool built it (`way`: the name its
 * first line gives, guest/src/kwnn-tool.h blur_way()): build and run times.
 */
async function directBlur(options, way) {
	const r = Math.ceil(3 * sigma), k = 2 * r + 1, g = new Float32Array(k);
	let sum = 0;
	for (let i = 0; i < k; i++) sum += g[i] = Math.exp(-((i - r) ** 2) / (2 * sigma * sigma));
	for (let i = 0; i < k; i++) g[i] /= sum;
	const plan = { reflect: way !== "plain", fold: way.startsWith("folded"), chunk: way.endsWith("+split") ? 25 : 0 };
	const ctx = await navigator.ml.createContext(options ?? undefined);
	const b = new MLGraphBuilder(ctx);
	const f32 = (shape) => ({ dataType: "float32", shape });
	const swap = { permutation: [0, 2, 1, 3] };
	// r mirrored elements before and after along an axis, by slices
	const reflect = (y, axis, dims) => {
		const start = [0, 0, 0, 0], size = dims.slice();
		start[axis] = 1, size[axis] = r;
		const lo = b.reverse(b.slice(y, start, size), { axes: [axis] });
		start[axis] = dims[axis] - 1 - r;
		const hi = b.reverse(b.slice(y, start, size), { axes: [axis] });
		dims[axis] += 2 * r;
		return b.concat([lo, y, hi], axis);
	};
	// a depthwise convolution along an axis, in pieces of at most `chunk` taps
	const conv = (y, axis, dims) => {
		const c = dims[3], n = dims[axis] - (k - 1), step = plan.chunk && plan.chunk < k ? plan.chunk : k;
		let out;
		for (let at = 0; at < k; at += step) {
			const len = Math.min(step, k - at), filter = new Float32Array(c * len);
			for (let i = 0; i < c; i++) filter.set(g.subarray(at, at + len), i * len);
			const start = [0, 0, 0, 0], size = dims.slice();
			start[axis] = at, size[axis] = n + len - 1;
			const part = step < k ? b.slice(y, start, size) : y;
			const o = b.conv2d(part, b.constant(f32([c, axis === 1 ? len : 1, axis === 2 ? len : 1, 1]), filter), { inputLayout: "nhwc", filterLayout: "ohwi", groups: c });
			out = out ? b.add(out, o) : o;
		}
		dims[axis] = n;
		return out;
	};
	let t = performance.now();
	const dims = [1, H, W, 4];
	let y = b.input("image", { dataType: "uint8", shape: [1, H, W, 4] });
	if (plan.reflect) y = b.cast(reflect(reflect(y, 2, dims), 1, dims), "float32");
	else {
		y = b.pad(b.cast(y, "float32"), [0, r, r, 0], [0, r, r, 0], { mode: "reflection" });
		dims[1] += 2 * r, dims[2] += 2 * r;
	}
	if (plan.fold) {
		let shape = [1, dims[2], 1, dims[1] * 4];
		y = conv(b.reshape(b.transpose(y, swap), shape), 1, shape);
		dims[2] = shape[1];
		y = b.transpose(b.reshape(y, [1, dims[2], dims[1], 4]), swap);
		shape = [1, dims[1], 1, dims[2] * 4];
		y = conv(b.reshape(y, shape), 1, shape);
		y = b.reshape(y, [1, H, W, 4]);
	} else {
		y = conv(conv(y, 2, dims), 1, dims);
	}
	if (plan.reflect) y = b.quantizeLinear(y, b.constant(f32([1, 1, 1, 1]), new Float32Array([1])), b.constant({ dataType: "uint8", shape: [1, 1, 1, 1] }, new Uint8Array([0])));
	else y = b.cast(b.roundEven(b.clamp(y, { minValue: 0, maxValue: 255 })), "uint8");
	const graph = await b.build({ blurred: y });
	const buildMs = performance.now() - t;
	const tin = await ctx.createTensor({ dataType: "uint8", shape: [1, H, W, 4], writable: true });
	const tout = await ctx.createTensor({ dataType: "uint8", shape: [1, H, W, 4], readable: true });
	const src = testPicture(W, H), dst = new Uint8Array(src.length);
	const times = [];
	for (let i = 0; i < 7; i++) {
		t = performance.now();
		ctx.writeTensor(tin, src);
		ctx.dispatch(graph, { image: tin }, { blurred: tout });
		await ctx.readTensor(tout, dst);
		times.push(performance.now() - t);
	}
	ctx.destroy();
	return { way, buildMs, firstMs: times[0], bestMs: Math.min(...times.slice(1)), devices: graph.devices ? [...graph.devices] : null };
}

/** The tool's window on the display: what it logged, and a PNG of the blur page before and after the blur in C. */
async function window_(vm, [w, h]) {
	const p = await vm.spawn("kwbox", ["nn", "gui", "--log"], { pty: false });
	let out = "";
	void (async () => {
		const dec = new TextDecoder();
		for await (const b of p.stdout) out += dec.decode(b, { stream: true });
	})().catch(() => {});
	void p.stderr.cancel();
	const until = async (re, ms = 120000) => {
		for (const end = performance.now() + ms; performance.now() < end; await new Promise((r) => setTimeout(r, 30))) if (re.test(out)) return;
		throw new Error(`the window did not log ${re}: ${out}`);
	};
	const shot = async (name) => {
		await new Promise((r) => setTimeout(r, 500));
		const f = await vm.readFrame();
		if (!f) return;
		const cv = new OffscreenCanvas(f.width, f.height);
		cv.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(f.data), f.width, f.height), 0, 0);
		await post(`/file/${name}.png`, await cv.convertToBlob({ type: "image/png" }));
	};
	const key = (code) => (vm.evdev.key(code, true), vm.evdev.key(code, false));
	await until(/kwnn gui: blur [^\n]*\n/);
	// A few more blurs, so that the time shown is not the first one's.
	key(106), await until(/sigma=4\.5/), key(105), await until(/sigma=4\.5[^]*sigma=4\.0/);
	await shot("gui-blur");
	key(46); // C: the same blur in C
	await until(/kwnn gui: cpu ms=/, 300000);
	await shot("gui-compare");
	key(57); // Space: drift
	await new Promise((r) => setTimeout(r, 3000));
	await shot("gui-drift");
	key(57), key(3); // the Test page
	await until(/kwnn gui: tests /, 300000);
	await shot("gui-tests");
	key(4);
	await shot("gui-info");
	key(1);
	await p.ended;
	return { log: out, size: `${w}x${h}` };
}

async function main() {
	const result = { steps: {}, userAgent: navigator.userAgent, ml: "ml" in navigator, isolated: crossOriginIsolated };
	const steps = (q.get("steps") || "info,test,blur,bench").split(",").filter(Boolean);
	const options = q.get("options") ? JSON.parse(q.get("options")) : undefined;
	log(`navigator.ml ${result.ml ? "is there" : "is not there"}; cross-origin isolated: ${crossOriginIsolated}`);
	const gui = q.get("gui")?.split("x").map(Number);
	const vm = await createKernel({
		kernel: "/img/unkernel.wasm",
		nn: options ? { contextOptions: options } : true,
		...(gui ? { display: { width: gui[0], height: gui[1] } } : {}),
		worker: q.has("worker"),
		...(q.get("cpus") ? { cpus: Number(q.get("cpus")) } : {}),
		memoryMiB: Number(q.get("mem") || 1024),
		log,
	});
	log(`booted (transport ${vm.transport})`);
	if (!vm.nn) throw new Error("vm.nn is undefined: the nn option was ignored");
	result.ready = await vm.nn.ready.then((d) => d, (e) => `rejected: ${e.message}`);
	result.statusAtBoot = vm.nn.status;
	log(`nn: ${result.ready}; status ${JSON.stringify(result.statusAtBoot)}`);

	const run = async (name, cmd) => {
		log(`run ${name}: ${cmd}`);
		const t = performance.now();
		const r = await vm.exec("sh", ["-c", cmd], { timeout: 900_000 });
		const s = { exitCode: r.exitCode, signal: r.signal, stdout: r.stdout, stderr: r.stderr, ms: Math.round(performance.now() - t) };
		log(`${name}: exit ${r.exitCode ?? r.signal} after ${(s.ms / 1000).toFixed(1)} s`);
		result.steps[name] = s;
		return s;
	};
	// The device node comes when the probe has ended and kwhotplug has seen it.
	if (vm.nn.status.state === "attached") await run("node", "i=0; while [ $i -lt 100 ] && ! ls -l /dev/accel/accel* 2>/dev/null | grep -q '^crw-rw-rw-'; do sleep 0.1; i=$((i+1)); done; ls -l /dev/accel/; dmesg | grep -i 'kwnn\\|accel'");
	else await run("node", "ls -l /dev/accel/ 2>&1; dmesg | grep -i 'kwnn\\|accel'");
	if (steps.includes("info")) await run("info", "kwbox nn info; echo \"exit $?\"");
	if (steps.includes("test")) await run("test", "kwbox nn test 2>&1");
	if (steps.includes("blur")) await run("blur", `kwbox nn blur -c -s ${sigma} test:${W}x${H} /tmp/blur.ppm 2>&1 && wc -c < /tmp/blur.ppm`);
	if (steps.includes("bench")) await run("bench", "kwbox nn bench 2>&1");
	if (steps.includes("devices")) await run("devices", `kwbox nn devices -s ${sigma} ${W}x${H}`);
	if (q.get("cmd")) await run("cmd", q.get("cmd"));
	if (gui) result.gui = await window_(vm, gui).catch((e) => ({ error: String(e?.message || e) }));
	if (q.has("direct") && result.ml) {
		try {
			result.direct = await directBlur(options, /, graph ([a-z+]+),/.exec(result.steps?.blur?.stdout ?? "")?.[1] ?? "plain");
			log(`direct: ${JSON.stringify(result.direct)}`);
		} catch (e) {
			result.direct = { error: `${e.name}: ${e.message}` };
		}
	}
	result.status = vm.nn.status;
	// (in worker mode the stats come with the worker's reports: wait for one that has the jobs)
	if (vm.transport !== "inline") await new Promise((r) => setTimeout(r, 1500));
	result.stats = vm.stats().nn;
	result.contexts = vm.nn.contexts;
	result.totalS = Number(secs());
	await post("/result", JSON.stringify(result));
	log("done");
	await vm.stop();
}

main().catch(async (e) => {
	log(`error: ${e?.stack || e}`);
	await post("/result", JSON.stringify({ error: String(e?.stack || e) }));
});
