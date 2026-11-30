#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// kwnn end to end on a browser's WebNN: unkernel (the SDK from its
// sources, js/ served as JavaScript through Node's
// module.stripTypeScriptTypes) boots the base shell in headless Chrome
// with createKernel({ nn: true }), so the guest's accelerator
// (/dev/accel/accel0) is the browser's navigator.ml, and the guest's own
// tool runs on it (check-page.js):
//
//   info   kwbox nn info: must name the device and a host that is WebNN
//   test   kwbox nn test: every check must pass (operations the browser
//          lacks are skipped and counted)
//   blur   kwbox nn blur -c on a generated picture (--size WxH, default
//          640x480; --sigma S, default 4): must equal the same blur in C
//          on the guest's CPU to within 1 of 255; the times of both are
//          printed
//   bench  kwbox nn bench: a job's round trip, data in and out, a
//          convolution against C on the guest's CPU
//   devices  (when named in --steps) kwbox nn devices: the blur on each
//          kind of device the browser is asked for (default, cpu, gpu,
//          npu), with what the browser says it ran on
//
//   node test/nn/check.mjs [--worker] [--cpus N] [--no-feature] [--steps info,test,blur,bench] [--size WxH] [--sigma S] [--direct]
//        [--gui WxH] [--cmd SHELL] [--options JSON] [--kernel FILE] [--mem MIB] [--browser BIN] [--flags "FLAG ..."] [--timeout S] [--out DIR]
//
// --worker boots in worker mode: WebNN's end is then the kernel worker's
// navigator.ml. --cpus N boots the SMP kernel. --no-feature starts Chrome
// without --enable-features=WebMachineLearningNeuralNetwork: the guest
// must then have no device, `kwbox nn info` must exit 3, and dmesg must say
// why. --direct also runs the blur's graph on navigator.ml from the page,
// with no guest: the difference is what the guest's path costs. --options
// gives the guest's programs MLContextOptions (nn.contextOptions), e.g.
// '{"powerPreference":"high-performance"}'. --cmd runs one more command in
// the guest. --gui WxH gives the guest a display of that size and runs the
// tool's window on it (`kwbox nn gui`): it must blur, compute the same in C
// with the same result, run its tests and quit (with --no-feature: say
// that there is no accelerator and blur in C); it reports what a step of
// the slider and a drifting picture's blurs took, and --verbose prints the
// window's whole log. With --out its pictures are kept (gui-blur.png,
// gui-compare.png, gui-drift.png, gui-tests.png, gui-info.png). --out DIR
// keeps the page's log and Chrome's stderr.
//
// The browser: BIN, $CHROME, else the newest Playwright Chromium; started
// as test/nn/probe.mjs starts it (--enable-unsafe-swiftshader: WebNN's
// contexts are made through the GPU process). The page is cross-origin
// isolated, so worker mode shares the kernel's memory. Exit 0 when every
// step passed, 1 on a failure, 2 when it could not run.
import { spawn } from "node:child_process";
import { appendFileSync, createReadStream, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { stripTypeScriptTypes } from "node:module";
import { homedir, tmpdir } from "node:os";
import { dirname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const args = process.argv.slice(2);
const has = (name) => args.includes(name);
const opt = (name, dflt) => {
	const i = args.indexOf(name);
	return i >= 0 ? args[i + 1] : dflt;
};
const feature = !has("--no-feature");
const kernel = resolve(opt("--kernel", join(root, "vendor/build/bundle/unkernel.wasm")));
const timeout = Number(opt("--timeout", "600")) * 1000;
const keep = opt("--out");
const out = keep ? resolve(keep) : mkdtempSync(join(tmpdir(), "kw-nn-check-"));
mkdirSync(out, { recursive: true });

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
	return undefined;
}
const browser = findChrome();
if (!browser || !existsSync(kernel)) {
	console.error(!browser ? "no Chrome found (--browser BIN or $CHROME)" : `no bundle ${kernel} (kernel/build.sh kernel, base)`);
	process.exit(2);
}

let resolveResult;
const result = new Promise((r) => (resolveResult = r));
// Cross-origin isolated: the kernel's worker may share its memory, and CPUs need it.
const isolation = { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp", "cross-origin-resource-policy": "same-origin" };
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm" };
function sendFile(res, file, type) {
	res.writeHead(200, { "content-type": type, "content-length": statSync(file).size, "cache-control": "no-store", ...isolation });
	createReadStream(file).pipe(res);
}
const server = createServer(async (req, res) => {
	const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
	if (req.method === "POST") {
		const chunks = [];
		for await (const c of req) chunks.push(c);
		const body = Buffer.concat(chunks);
		res.writeHead(200, isolation);
		res.end("ok");
		if (p === "/log") {
			appendFileSync(join(out, "page.log"), body + "\n");
			if (has("--verbose")) console.log(`page: ${body}`);
		} else if (p.startsWith("/file/") && /^[\w.-]+$/.test(p.slice(6))) writeFileSync(join(out, p.slice(6)), body);
		else if (p === "/result") resolveResult(body.toString());
		return;
	}
	if (p === "/img/unkernel.wasm") return sendFile(res, kernel, "application/wasm");
	if (p.startsWith("/js/") && p.endsWith(".ts")) {
		const rel = normalize(p.slice(1));
		if (rel.startsWith("js/") && existsSync(join(root, rel))) {
			try {
				const code = stripTypeScriptTypes(readFileSync(join(root, rel), "utf8"), { mode: "strip", sourceUrl: rel });
				res.writeHead(200, { "content-type": "text/javascript", "cache-control": "no-store", ...isolation });
				res.end(code);
			} catch (e) {
				console.log(`cannot strip types of ${rel}: ${e.message}`);
				res.writeHead(500, isolation);
				res.end();
			}
			return;
		}
	}
	for (const [prefix, dir] of [["/js/", join(root, "js")], ["/test/", here]]) {
		if (!p.startsWith(prefix)) continue;
		const rel = normalize(p.slice(prefix.length));
		if (rel.startsWith("..") || !existsSync(join(dir, rel)) || !statSync(join(dir, rel)).isFile()) break;
		return sendFile(res, join(dir, rel), types[rel.slice(rel.lastIndexOf("."))] || "application/octet-stream");
	}
	res.writeHead(404, isolation);
	res.end();
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));

const query = new URLSearchParams();
if (has("--worker")) query.set("worker", "1");
for (const name of ["cpus", "mem", "steps", "size", "sigma", "cmd", "options", "gui"]) if (opt(`--${name}`)) query.set(name, opt(`--${name}`));
if (has("--direct")) query.set("direct", "1");
const pageUrl = `http://127.0.0.1:${server.address().port}/test/check.html?${query}`;
const flags = [
	"--headless", "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader", "--no-first-run",
	...(feature ? ["--enable-features=WebMachineLearningNeuralNetwork"] : []),
	...(opt("--flags", "") || "").split(/\s+/).filter(Boolean),
	`--user-data-dir=${join(out, "chromium-profile")}`,
];
console.log(`== ${pageUrl}\n   ${browser} ${feature ? "with" : "without"} the WebNN feature${keep ? `, output in ${out}` : ""}`);
const chrome = spawn(browser, [...flags, pageUrl], { stdio: ["ignore", "ignore", "pipe"] });
let chromeErr = "";
chrome.stderr.on("data", (d) => (chromeErr += d));
chrome.on("error", (e) => {
	console.error(`cannot run ${browser}: ${e.message}`);
	process.exit(2);
});
const exited = new Promise((r) => chrome.on("exit", () => r(null)));
const body = await Promise.race([result, exited, new Promise((r) => setTimeout(() => r(null), timeout))]);
chrome.kill("SIGKILL");
server.close();
await exited;
writeFileSync(join(out, "chromium.log"), chromeErr);
const pageLog = existsSync(join(out, "page.log")) ? readFileSync(join(out, "page.log"), "utf8") : "";
const done = (code) => {
	if (!keep) rmSync(out, { recursive: true, force: true });
	process.exit(code);
};
if (!body) {
	console.error(`no result from the page (it took too long, or Chrome ended):\n${pageLog}\n${chromeErr.slice(-2000)}`);
	done(2);
}
const r = JSON.parse(body);
if (r.error) {
	console.error(`the page failed: ${r.error}\n${pageLog}`);
	done(1);
}

let fails = 0;
const report = (name, ok, detail = "") => {
	console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
	if (!ok) fails++;
};
const show = (name) => {
	const s = r.steps[name];
	if (!s) return;
	console.log(`-- ${name} (${(s.ms / 1000).toFixed(1)} s, exit ${s.exitCode ?? s.signal})`);
	const text = (s.stdout + s.stderr).trimEnd();
	if (text) console.log(text.replace(/^/gm, "   "));
};
console.log(`   ${r.userAgent.replace(/^.*(Chrome\/[\d.]+).*$/, "$1")}, navigator.ml ${r.ml ? "present" : "absent"}, ${has("--worker") ? "worker mode" : "inline"}${opt("--cpus") ? `, ${opt("--cpus")} CPUs` : ""}, the page ${r.isolated ? "is" : "is not"} cross-origin isolated`);
console.log(`   nn: ${JSON.stringify(r.statusAtBoot)}`);
show("node");
const st = r.steps;
if (feature && !r.ml) {
	console.error("this Chrome has no navigator.ml even with the feature on: nothing to check");
	done(2);
}
if (feature) {
	report("the host attached the device", r.statusAtBoot.state === "attached" && /^WebNN/.test(r.statusAtBoot.description ?? ""), r.statusAtBoot.description ?? r.statusAtBoot.why ?? "");
	report("the guest has the node", /^crw-rw-rw-.* accel\d+$/m.test(st.node?.stdout ?? "") && /kwnn: WebNN/.test(st.node?.stdout ?? ""));
	if (st.info) {
		show("info");
		const ops = Number(/^operations +(\d+)$/m.exec(st.info.stdout)?.[1] ?? 0);
		report("info", /^exit 0$/m.test(st.info.stdout) && /^device +\/dev\/accel\/accel\d+ \(kwnn /m.test(st.info.stdout) && /^host +WebNN/m.test(st.info.stdout) && ops >= 60, `${ops} operations`);
	}
	if (st.test) {
		show("test");
		const m = /kwnn test: (\d+) passed, (\d+) skipped, (\d+) failure/.exec(st.test.stdout);
		report("test", st.test.exitCode === 0 && !!m && Number(m[1]) >= 9 && m[3] === "0", m ? `${m[1]} passed, ${m[2]} skipped, ${m[3]} failed` : "no summary");
	}
	if (st.blur) {
		show("blur");
		const worst = /differ by at most (\d+) of 255/.exec(st.blur.stdout);
		const [w, h] = (opt("--size", "640x480")).split("x").map(Number);
		report("blur", st.blur.exitCode === 0 && !!worst && Number(worst[1]) <= 1 && st.blur.stdout.trimEnd().endsWith(String(`P6\n${w} ${h}\n255\n`.length + w * h * 3)), worst ? `differs from C by at most ${worst[1]}` : "");
	}
	if (st.bench) {
		show("bench");
		report("bench", st.bench.exitCode === 0 && /round trip/.test(st.bench.stdout) && !/DIFFER/.test(st.bench.stdout));
	}
	if (st.devices) {
		// Each kind of device the browser is asked for: the default one must blur; the others say what they were given.
		show("devices");
		const rows = [...st.devices.stdout.matchAll(/^(default|cpu|gpu|npu) +(\S+(?: said)?) +(\S+(?: said)?) +([a-z+]+) +(\d) +([\d.]+) ms/gm)];
		report("devices", st.devices.exitCode === 0 && rows.some((m) => m[1] === "default"), rows.map((m) => `${m[1]}: on ${m[3]}, ${m[6]} ms in ${m[5]} band${m[5] === "1" ? "" : "s"}`).join("; "));
	}
	if (r.direct) {
		const d = r.direct;
		const guest = /first run ([\d.]+) ms, then ([\d.]+) ms/.exec(st.blur?.stdout ?? "");
		console.log(d.error ? `-- direct: ${d.error}` : `-- direct (the page's navigator.ml, no guest, the ${d.way} graph${d.bands > 1 ? ` in ${d.bands} bands` : ""}): build ${d.buildMs.toFixed(1)} ms, first run ${d.firstMs.toFixed(1)} ms, then ${d.bestMs.toFixed(1)} ms on ${d.devices ?? "?"}` +
			(guest ? `; through the guest ${guest[2]} ms: ${(Number(guest[2]) - d.bestMs).toFixed(1)} ms more (${((Number(guest[2]) / d.bestMs - 1) * 100).toFixed(0)}%)` : ""));
	}
} else {
	report("no navigator.ml without the feature", !r.ml, r.ml ? "this Chrome has WebNN on by default" : "");
	if (!r.ml) {
		report("the host has no device, and says why", r.statusAtBoot.state === "absent" && /navigator\.ml/.test(r.statusAtBoot.why ?? ""), r.statusAtBoot.why ?? "");
		report("the guest has no node, and dmesg says why", /No such file/.test(st.node?.stdout ?? "") && /kwnn: no accelerator: .*navigator\.ml/.test(st.node?.stdout ?? ""));
		if (st.info) {
			show("info");
			report("kwbox nn info exits 3", /^exit 3$/m.test(st.info.stdout) && /no accelerator/.test(st.info.stderr));
		}
	}
}
if (st.cmd) show("cmd");
if (r.gui) {
	console.log(`-- the window (kwbox nn gui on a ${r.gui.size ?? "?"} display)`);
	const lines = r.gui.log?.trimEnd().split("\n") ?? [];
	console.log((r.gui.error ?? (has("--verbose") ? lines : lines.slice(0, 4).concat(r.gui.log.match(/kwnn gui: (cpu|tests|quit)[^\n]*/g) ?? [])).join("\n")).replace(/^/gm, "   "));
	// One blur at a time: from the call to its event. Drifting: two in flight, counted in twenties.
	const blurs = [...r.gui.log?.matchAll(/blur sigma=[\d.]+ taps=\d+ ms=([\d.]+)(?: step=[\d.]+)? graph=/g) ?? []].map((m) => Number(m[1]));
	const rates = [...r.gui.log?.matchAll(/ms=([\d.]+) fps=([\d.]+)/g) ?? []].map((m) => [Number(m[1]), Number(m[2])]);
	const mid = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
	const total = /quit after (\d+) blurs/.exec(r.gui.log ?? "")?.[1];
	// The slider's steps, from the input to the blur: to the neighbours, whose graphs the window built ahead, and
	// a press far along the slider, whose graph it builds then.
	const steps = [...r.gui.log?.matchAll(/blur sigma=([\d.]+) taps=(\d+) ms=[\d.]+ step=([\d.]+)/g) ?? []].map((m) => `${m[1]} (${m[2]} taps) ${m[3]} ms`);
	const ahead = (r.gui.log?.match(/kwnn gui: ahead /g) ?? []).length;
	if (steps.length) console.log(`   steps of sigma, input to blur: ${steps.join(", ")}; ${ahead} graphs built ahead`);
	if (rates.length) console.log(`   drifting: ${mid(rates.map((x) => x[1])).toFixed(1)} blurs a second (the median of ${rates.length} counts), at best ${Math.max(...rates.map((x) => x[1])).toFixed(1)}: ${mid(rates.map((x) => x[0])).toFixed(1)} ms each`);
	if (r.gui.none) report("the window, without an accelerator, blurs in C", /cpu ms=[\d.]+ worst=-1$/m.test(r.gui.log) && /quit after 0 blurs/.test(r.gui.log), /cpu ms=[\d.]+/.exec(r.gui.log)?.[0]);
	else report("the window", !r.gui.error && blurs.length > 1 && rates.length > 2 && /tests passed=\d+ skipped=\d+ failed=0/.test(r.gui.log) && /cpu ms=[\d.]+ worst=[01]$/m.test(r.gui.log) && /quit after/.test(r.gui.log),
		blurs.length ? `${total} blurs; one alone ${Math.min(...blurs).toFixed(1)} ms at best${keep ? `; pictures in ${out}` : ""}` : "");
}
if (r.stats) console.log(`   host: ${r.stats.opened} files, ${r.stats.jobs} jobs (${r.stats.failed} failed), ${r.stats.graphs} graphs built in ${r.stats.buildMs.toFixed(0)} ms, ${r.stats.dispatches} dispatches, refused: ${JSON.stringify(r.stats.refused)}` +
	(r.stats.device?.submitted ? `; buffers: ${r.stats.device.views} as views, ${r.stats.device.copies} copied (${r.stats.device.copyMs.toFixed(1)} ms), ${r.stats.device.segments} segments; ` +
		`a job on average: ${(r.stats.device.submitMs / r.stats.device.submitted * 1000).toFixed(0)} us in the submit call, ${(r.stats.device.flightMs / r.stats.device.submitted * 1000).toFixed(0)} us until done, ${(r.stats.device.reapMs / r.stats.device.submitted * 1000).toFixed(0)} us until reaped` : ""));
console.log(fails ? `${fails} FAILED` : "all passed");
done(fails ? 1 : 0);
