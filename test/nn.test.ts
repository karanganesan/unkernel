// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// kwnn end to end: the kernel's accelerator (drivers/accel/kwnn.c) on the
// SDK's host (js/core/nn.ts) with its stand-in for WebNN (nn-fake.ts
// FakeMl), driven from the guest by the library's own test (`kwbox nn
// test`, guest/src/kwnn.c on nn/lib) and by test/nn/nntest.c (built here
// with zig cc, static aarch64 musl, from a host directory mounted over 9p),
// which checks the ioctls. On the UP kernel, and on the SMP kernel in
// worker mode with the programs on CPU 1, where the driver hands its jobs
// to CPU 0 and WebNN's end runs in the kernel's worker. Also: no device
// without the option or where no context can be made (and why, in dmesg),
// a device that goes and comes back under a program, waits interrupted by
// signals, a snapshot restored with and without an accelerator, the
// Python binding (nn/py/kwnn.py, test/nn/kwnn_test.py) on a Python that
// test/nn/py-tree.sh fetches (Alpine's, mounted over 9p into the base
// shell; skipped without it), and the library as other programs get it:
// test/nn/app.c built here for each libc with the flags of the kw layer's
// kwnn.pc and run in that libc's distro image (Debian: glibc, Alpine:
// musl; each skipped without its image).
//
//   node --test test/nn.test.ts (pnpm test:nn runs test/nn-host.test.ts first)
//   UNKERNEL_TEST_KERNEL=path ...        another bundle instead of vendor/build/bundle/unkernel.wasm
//   UNKERNEL_TEST_PYTHON=dir ...         another Python tree than vendor/build/nn/py
//   UNKERNEL_TEST_LAYER=dir ...          another kw layer than vendor/build/initramfs/base-root/kw/layer
//   UNKERNEL_TEST_DISTRO_DIR=dir ...     the distro images (alpine.erofs or .ext4, debian.erofs or .ext4) instead of vendor/build/distro
//   ZIG=path ...                         zig for the guest programs (default: zig on PATH)
import test, { after, before, describe } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FakeContext, NnHost, bundledKernelUrl, createKernel, fakeNn, loadKernelModule, nodeFs } from "../js/node.ts";

type Instance = Awaited<ReturnType<typeof createKernel>>;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const testKernel = process.env.UNKERNEL_TEST_KERNEL ? path.resolve(process.env.UNKERNEL_TEST_KERNEL) : undefined;
const kernelFile = testKernel ?? fileURLToPath(bundledKernelUrl);
/** Kernel messages that must not appear. */
const KERNEL_TROUBLE = /WARNING|BUG|Oops|Call trace|INFO: rcu| stall|blocked for more|kwnn: not this host|not registered/;
const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

const hasDriver = WebAssembly.Module.imports(await loadKernelModule(readFileSync(kernelFile))).some((i) => i.name === "wasm_driver_nn_init");
const hasSmp = WebAssembly.Module.imports(await loadKernelModule(readFileSync(kernelFile), { smp: true })).some((i) => i.name === "wasm_cpu_start");
const noDriver = !hasDriver && "the kernel has no kwnn";

const pyTree = path.resolve(process.env.UNKERNEL_TEST_PYTHON ?? path.join(root, "vendor/build/nn/py"));
const noPython = !existsSync(path.join(pyTree, "lib/ld-musl-aarch64.so.1")) && `no Python tree in ${pyTree} (test/nn/py-tree.sh)`;

// The kw layer as the base build staged it (its libkwnn, header and kwnn.pc), and the distro images to run programs built against it.
const layer = path.resolve(process.env.UNKERNEL_TEST_LAYER ?? path.join(root, "vendor/build/initramfs/base-root/kw/layer"));
const distroDir = path.resolve(process.env.UNKERNEL_TEST_DISTRO_DIR ?? path.join(root, "vendor/build/distro"));
const image = (name: string) => [".erofs", ".ext4"].map((ext) => path.join(distroDir, name + ext)).find((f) => existsSync(f));
/** A libc's distro: the zig target of its programs, and pkg-config's search path there, under the layer. */
const LIBCS = [
	{ libc: "glibc", distro: "debian", target: "aarch64-linux-gnu.2.36", pc: ["usr/lib/aarch64-linux-gnu/pkgconfig", "usr/lib/pkgconfig", "usr/share/pkgconfig"] },
	{ libc: "musl", distro: "alpine", target: "aarch64-linux-musl", pc: ["usr/lib/pkgconfig", "usr/share/pkgconfig"] },
];
const noLayer = !testKernel && existsSync(path.join(layer, "usr/include/kwnn.h")) ? false : `no kw layer with libkwnn in ${layer} (kernel/build.sh base), or another kernel is tested`;

const dir = mkdtempSync(path.join(tmpdir(), "kw-nn-test-"));
const mounts = { "/mnt/nn": { fs: nodeFs(dir), readOnly: true } };
const NNTEST = "/mnt/nn/nntest";

before(() => {
	const cc = spawnSync(process.env.ZIG ?? "zig", ["cc", "-target", "aarch64-linux-musl", "-mcpu=generic", "-static", "-O2", "-s", "-o", path.join(dir, "nntest"), path.join(root, "test/nn/nntest.c"), path.join(root, "nn/lib/kwnn.c")], { encoding: "utf8" });
	assert.equal(cc.status, 0, `building nntest: ${cc.stderr}`);
});
after(() => rmSync(dir, { recursive: true, force: true }));

async function until(cond: () => boolean | Promise<boolean>, ms = 10000): Promise<boolean> {
	for (const end = Date.now() + ms; !(await cond()); ) {
		if (Date.now() > end) return false;
		await sleep(20);
	}
	return true;
}

async function dmesg(vm: Instance): Promise<string> {
	return (await vm.exec("dmesg", [])).stdout;
}

/** Kernel trouble in the guest's dmesg, if any. */
async function trouble(vm: Instance): Promise<string> {
	return (await dmesg(vm)).split("\n").filter((l) => KERNEL_TROUBLE.test(l)).join("\n");
}

/** Wait until the guest has the device node, usable by anyone (kwhotplug's doing). */
async function device(vm: Instance): Promise<void> {
	assert.ok(await until(async () => /^crw-rw-rw-/m.test((await vm.exec("sh", ["-c", "ls -l /dev/accel/ 2>/dev/null"])).stdout)), "the guest got /dev/accel/accel*, mode 0666");
}

describe("kwnn", { skip: noDriver }, () => {
	for (const c of [
		{ name: "UP", opts: {}, cpu: undefined },
		{ name: "SMP, 2 CPUs in a worker, the programs on CPU 1", opts: { cpus: 2, worker: true }, cpu: 1, skip: !hasSmp && "the bundle has no SMP patch" },
	]) {
		test(`the library's test and the ioctls (${c.name})`, { skip: c.skip, timeout: 600000 }, async (t) => {
			const vm = await createKernel({ kernel: testKernel, ...c.opts, nn: { fake: { delayMs: 2 } }, mounts, log: () => {} });
			try {
				assert.match(await vm.nn!.ready, /^FakeMl/);
				await device(vm);
				const lib = c.cpu === undefined ? await vm.exec("kwbox", ["nn", "test"]) : await vm.exec(NNTEST, ["pin", String(c.cpu), "kwbox", "nn", "test"]);
				t.diagnostic(lib.stdout);
				assert.match(lib.stdout, /kwnn test: 12 passed, 0 skipped, 0 failure\(s\)/, lib.stdout + lib.stderr);
				const raw = await vm.exec(NNTEST, ["ioctl", ...(c.cpu === undefined ? [] : [String(c.cpu)])]);
				t.diagnostic(raw.stdout);
				assert.match(raw.stdout, /^done 0 failure\(s\)$/m, raw.stdout + raw.stderr);
				assert.doesNotMatch(raw.stdout, /^FAIL/m);
				assert.equal(await trouble(vm), "");
				// The host's view (in worker mode what the worker reported).
				assert.equal(vm.nn!.status.state, "attached");
				assert.ok(await until(() => vm.stats().nn!.jobs > 50 && vm.stats().nn!.contexts === 0, 5000), JSON.stringify(vm.stats().nn));
				const s = vm.stats().nn!;
				assert.ok(s.graphs >= 9 && s.device!.submitted === s.device!.completed, JSON.stringify(s));
				const info = await vm.exec("kwbox", ["nn", "info"]);
				assert.match(info.stdout, /^device +\/dev\/accel\/accel\d+ \(kwnn 1\.0\.0: WebNN accelerator of the JavaScript host\)$/m);
				assert.match(info.stdout, /^host +FakeMl \(JavaScript, 47 operations\)$/m);
				assert.match(info.stdout, /^data types .*float32 \(32 bits\).* int64 \(64 bits\)/m);
			} finally {
				vm.stop();
			}
		});
	}

	test("the blur, against the same in C on the guest's CPU", { timeout: 600000 }, async (t) => {
		const vm = await createKernel({ kernel: testKernel, nn: { fake: true }, mounts, log: () => {} });
		try {
			await device(vm);
			const r = await vm.exec("kwbox", ["nn", "blur", "-c", "-s", "2.5", "test:96x64", "/tmp/out.ppm"]);
			t.diagnostic(r.stdout);
			assert.equal(r.exitCode, 0, r.stdout + r.stderr);
			assert.match(r.stdout, /^96x64, sigma 2\.5 \(17 taps\), graph (plain|sliced|folded)(\+split)?( in \d bands)?, padding reflection, bytes in, bytes out, on cpu$/m);
			assert.match(r.stdout, /the pictures differ by at most [01] of 255/);
			const out = await vm.exec("sh", ["-c", "head -c 13 /tmp/out.ppm; wc -c < /tmp/out.ppm"]);
			assert.equal(out.stdout, `P6\n96 64\n255\n${13 + 96 * 64 * 3}\n`);
			// Each way of building the graph, with a kernel long enough to be cut (55 taps): the same pixels.
			for (const way of ["plain", "sliced", "folded", "sliced+split", "folded+split"]) {
				const w = await vm.exec("kwbox", ["nn", "blur", "-c", "-p", way, "-b", "1", "-s", "9", "test:128x96", "/tmp/way.ppm"]);
				assert.equal(w.exitCode, 0, `${way}: ${w.stdout}${w.stderr}`);
				assert.match(w.stdout, new RegExp(`^128x96, sigma 9 \\(55 taps\\), graph ${way.replace("+", "\\+")}, padding reflection, bytes in, bytes out, on cpu$`, "m"), w.stdout);
				assert.match(w.stdout, /the pictures differ by at most [01] of 255/, `${way}: ${w.stdout}`);
			}
			// What the tuning tried is said, and a way that is none is a usage error.
			const v = await vm.exec("kwbox", ["nn", "blur", "-v", "-s", "9", "test:128x96", "/tmp/way.ppm"]);
			assert.match(v.stdout, /^tuned +in [\d.]+ ms on a 128x96 picture: folded\+split [\d.]+ ms, sliced\+split [\d.]+ ms, folded [\d.]+ ms, sliced [\d.]+ ms, plain [\d.]+ ms$/m, v.stdout);
			assert.equal((await vm.exec("kwbox", ["nn", "blur", "-p", "fast", "test:16x16", "/tmp/way.ppm"])).exitCode, 2);
			// The picture in bands, a graph each in one job: the same bytes as in one, each way, where a band is
			// shorter than the kernel reaches (4 bands of 24 rows, 27 beyond each) and where the rows do not divide.
			assert.equal((await vm.exec("kwbox", ["nn", "blur", "-b", "1", "-s", "9", "test:128x96", "/tmp/one.ppm"])).exitCode, 0);
			for (const [way, bands, size] of [["plain", 2, "128x96"], ["sliced", 3, "128x96"], ["folded", 2, "128x96"], ["sliced+split", 3, "128x96"], ["folded+split", 4, "128x96"]] as const) {
				const b = await vm.exec("sh", ["-c", `kwbox nn blur -c -p ${way} -b ${bands} -s 9 test:${size} /tmp/bands.ppm && cmp /tmp/one.ppm /tmp/bands.ppm`]);
				assert.equal(b.exitCode, 0, `${way} in ${bands} bands: ${b.stdout}${b.stderr}`);
				// (4 bands of 24 rows are fewer than the kernel reaches: 3 are built)
				assert.match(b.stdout, new RegExp(`graph ${way.replace("+", "\\+")} in ${Math.min(bands, 3)} bands, padding reflection`), b.stdout);
				assert.match(b.stdout, /the pictures differ by at most [01] of 255/, `${way} in ${bands} bands: ${b.stdout}`);
			}
			const odd = await vm.exec("sh", ["-c", "kwbox nn blur -b 1 -s 2 test:67x131 /tmp/one.ppm && kwbox nn blur -c -b 8 -s 2 test:67x131 /tmp/bands.ppm && cmp /tmp/one.ppm /tmp/bands.ppm"]);
			assert.equal(odd.exitCode, 0, odd.stdout + odd.stderr);
			assert.match(odd.stdout, /in 8 bands, .*\n(.*\n)*.*differ by at most [01] of 255/, odd.stdout);
			// What the search for the bands tried is said too (this stand-in computes one thing at a time: two are no faster,
			// but for what its JavaScript speeds up by meanwhile).
			assert.match(v.stdout, /^bands +in [\d.]+ ms on the picture: 1 [\d.]+ ms, 2 [\d.]+ ms/m, v.stdout);
			assert.equal((await vm.exec("kwbox", ["nn", "blur", "-b", "9", "test:16x16", "/tmp/way.ppm"])).exitCode, 2);
		} finally {
			vm.stop();
		}
	});

	test("bands: a host that computes graphs beside each other gets the blur in several", { timeout: 600000 }, async (t) => {
		// A stand-in whose reads take time by their size, each by itself (nn-fake.ts readMsPerMegabyte): 40 ms for this picture in one.
		const vm = await createKernel({ kernel: testKernel, nn: { fake: { readMsPerMegabyte: 40 / (96 * 64 * 4 / 2 ** 20) } }, mounts, log: () => {} });
		try {
			await device(vm);
			const r = await vm.exec("kwbox", ["nn", "blur", "-c", "-v", "-s", "2.5", "test:96x64", "/tmp/out.ppm"]);
			t.diagnostic(r.stdout);
			assert.equal(r.exitCode, 0, r.stdout + r.stderr);
			assert.match(r.stdout, /^96x64, sigma 2\.5 \(17 taps\), graph [a-z+]+ in [2-4] bands, padding reflection, bytes in, bytes out, on cpu$/m);
			assert.match(r.stdout, /^bands +in [\d.]+ ms on the picture: 1 [\d.]+ ms, 2 [\d.]+ ms/m);
			assert.match(r.stdout, /the pictures differ by at most [01] of 255/);
			const d = await vm.exec("kwbox", ["nn", "devices", "96x64"]);
			assert.match(d.stdout, /^default +not said +cpu +[a-z+]+ +[2-4] +[\d.]+ ms +\d+ ms$/m, d.stdout);
			assert.equal(await trouble(vm), "");
		} finally {
			vm.stop();
		}
	});

	test("narrower hosts: the tool asks before it uses", { timeout: 600000 }, async (t) => {
		// Stand-ins that have less, as a browser's backends differ (nn-fake.ts FakeMlOptions): what the blur's first line must say,
		// or that it cannot be built; the tool's tests pass on each, skipping what is not there.
		const blur = (way: string, what: string) => new RegExp(`^96x64, sigma 3 \\(19 taps\\), graph ${way}( in \\d bands)?, ${what}, on cpu$`, "m");
		for (const c of [
			{ fake: { without: ["reverse", "quantizeLinear", "dequantizeLinear"] }, blur: blur("plain", "padding reflection, bytes in, bytes out") },
			{ fake: { opTypes: { cast: ["float32", "int32"] } }, blur: blur("[a-z+]+", "padding reflection, float32 in, bytes out") },
			{ fake: { types: ["float32", "int32", "uint8", "int8"], layout: "nchw" as const }, blur: blur("[a-z+]+", "padding reflection, bytes in, bytes out") },
			{ fake: { types: ["float32"] }, blur: blur("[a-z+]+", "padding reflection, float32 in, float32 out") },
			{ fake: { without: ["pad", "slice"] }, blur: blur("plain", "padding zeros, bytes in, bytes out") },
			{ fake: { without: ["conv2d"] }, blur: null, skipped: 1 },
		]) {
			const vm = await createKernel({ kernel: testKernel, nn: { fake: c.fake }, mounts, log: () => {} });
			try {
				await device(vm);
				const tests = await vm.exec("kwbox", ["nn", "test"]);
				assert.match(tests.stdout, new RegExp(`kwnn test: ${12 - (c.skipped ?? 0)} passed, ${c.skipped ?? 0} skipped, 0 failure\\(s\\)`), `${JSON.stringify(c.fake)}: ${tests.stdout}${tests.stderr}`);
				const r = await vm.exec("kwbox", ["nn", "blur", "-c", "-s", "3", "test:96x64", "/tmp/o.ppm"]);
				t.diagnostic(`${JSON.stringify(c.fake)}: ${(r.stdout + r.stderr).split("\n")[0]}`);
				if (c.blur) {
					assert.equal(r.exitCode, 0, `${JSON.stringify(c.fake)}: ${r.stdout}${r.stderr}`);
					assert.match(r.stdout, c.blur, JSON.stringify(c.fake));
					// (zeros at the borders are not C's reflection)
					if (!/padding zeros/.test(r.stdout)) assert.match(r.stdout, /the pictures differ by at most [01] of 255/, `${JSON.stringify(c.fake)}: ${r.stdout}`);
				} else {
					assert.equal(r.exitCode, 1);
					assert.match(r.stderr, /^kwnn: the blur cannot be built here: conv2d: /m);
				}
				assert.equal(await trouble(vm), "");
			} finally {
				vm.stop();
			}
		}
	});

	test("kinds of device: asked for by options, and what the host gave is said", { timeout: 600000 }, async (t) => {
		// A stand-in with a GPU and no context for an NPU.
		const vm = await createKernel({ kernel: testKernel, nn: { fake: { devices: ["gpu"], refuseKinds: ["npu"] } }, mounts, log: () => {} });
		try {
			await device(vm);
			const all = await vm.exec("kwbox", ["nn", "devices", "96x64"]);
			t.diagnostic(all.stdout);
			assert.equal(all.exitCode, 0, all.stdout + all.stderr);
			assert.match(all.stdout, /^default +no +cpu +[a-z+]+ +\d +[\d.]+ ms +\d+ ms$/m);
			assert.match(all.stdout, /^cpu +no +cpu +[a-z+]+ +\d +[\d.]+ ms +\d+ ms$/m);
			assert.match(all.stdout, /^gpu +yes +gpu +[a-z+]+ +\d +[\d.]+ ms +\d+ ms$/m);
			assert.match(all.stdout, /^npu +no context: context: NotSupportedError: /m);
			const gpu = await vm.exec("kwbox", ["nn", "-d", "gpu", "info"]);
			assert.match(gpu.stdout, /^asked for +gpu: \{"deviceType":"gpu","powerPreference":"high-performance","accelerated":true\}\naccelerated +yes$/m, gpu.stdout);
			// Any options go as they are: the draft's hint alone.
			const hint = await vm.exec("kwbox", ["nn", "-o", '{"powerPreference":"high-performance"}', "blur", "test:64x48", "/tmp/o.ppm"]);
			assert.match(hint.stdout, /, on gpu$/m, hint.stdout + hint.stderr);
			const npu = await vm.exec("kwbox", ["nn", "-d", "npu", "info"]);
			assert.deepEqual([npu.exitCode, /NotSupportedError/.test(npu.stderr)], [1, true], npu.stderr);
			assert.equal((await vm.exec("kwbox", ["nn", "-d", "tpu", "info"])).exitCode, 2);
			assert.equal(await trouble(vm), "");
		} finally {
			vm.stop();
		}
	});

	test("the Python binding", { skip: noPython, timeout: 600000 }, async (t) => {
		const py = { "/mnt/py": { fs: nodeFs(pyTree), readOnly: true }, "/mnt/src": { fs: nodeFs(path.join(root, "nn/py")), readOnly: true }, "/mnt/t": { fs: nodeFs(path.join(root, "test/nn")), readOnly: true } };
		const python = (args: string) => `PYTHONHOME=/mnt/py/usr PYTHONPATH=/mnt/src PYTHONDONTWRITEBYTECODE=1 /mnt/py/lib/ld-musl-aarch64.so.1 --library-path /mnt/py/usr/lib:/mnt/py/lib /mnt/py/usr/bin/python3 ${args}`;
		const vm = await createKernel({ kernel: testKernel, nn: { fake: true }, mounts: { ...mounts, ...py }, log: () => {} });
		try {
			await device(vm);
			const r = await vm.exec("sh", ["-c", python("/mnt/t/kwnn_test.py")]);
			t.diagnostic(r.stdout);
			assert.match(r.stdout, /^kwnn python: 23 passed, 0 skipped, 0 failure\(s\)$/m, r.stdout + r.stderr);
			assert.equal(r.exitCode, 0);
			const info = await vm.exec("sh", ["-c", python("-m kwnn")]);
			assert.match(info.stdout, /^host +FakeMl/m, info.stdout + info.stderr);
			assert.equal(await trouble(vm), "");
		} finally {
			vm.stop();
		}
		// Without an accelerator the module says so.
		const vm2 = await createKernel({ kernel: testKernel, mounts: { ...mounts, ...py }, log: () => {} });
		try {
			const r = await vm2.exec("sh", ["-c", python(`-c "import kwnn; print(kwnn.available()); kwnn.ML().createContext()"`)]);
			assert.match(r.stdout, /^False$/m);
			assert.match(r.stderr, /kwnn\.NoDevice: NoDevice: no accelerator/, r.stderr);
		} finally {
			vm2.stop();
		}
	});

	for (const c of LIBCS) {
		const img = image(c.distro);
		const skip = noLayer || (spawnSync("pkg-config", ["--version"]).status !== 0 && "no pkg-config on this host") || (!img && `no ${c.distro} image in ${distroDir} (kernel/build.sh distro ${c.distro}, or UNKERNEL_TEST_DISTRO_DIR)`);
		test(`a program built against the layer's libkwnn runs in ${c.distro} (${c.libc})`, { skip, timeout: 600000 }, async (t) => {
			// What `pkg-config --cflags --libs kwnn` says in that distro, with the layer as the sysroot of this build.
			const pc = spawnSync("pkg-config", ["--cflags", "--libs", "kwnn"], { encoding: "utf8", env: { ...process.env, PKG_CONFIG_SYSROOT_DIR: layer, PKG_CONFIG_LIBDIR: c.pc.map((d) => path.join(layer, d)).join(":"), PKG_CONFIG_PATH: "" } });
			assert.equal(pc.status, 0, `pkg-config: ${pc.stderr}`);
			// (pkgconf puts the sysroot before the run path too, which is the guest's own)
			const flags = pc.stdout.trim().split(/\s+/).map((f) => (f.startsWith("-Wl,-rpath,") ? f.replace(layer, "") : f));
			t.diagnostic(`pkg-config --cflags --libs kwnn: ${flags.map((f) => f.replace(layer, "")).join(" ")}`);
			const app = `app-${c.libc}`;
			const cc = spawnSync(process.env.ZIG ?? "zig", ["cc", "-target", c.target, "-mcpu=generic", "-O2", "-o", path.join(dir, app), path.join(root, "test/nn/app.c"), ...flags], { encoding: "utf8" });
			assert.equal(cc.status, 0, `building ${app}: ${cc.stderr}`);
			const vm = await createKernel({ kernel: testKernel, distro: img, nn: { fake: true }, mounts, log: () => {} });
			try {
				await vm.nn!.ready;
				await device(vm);
				// As the image's user, with what its loader finds by itself.
				const r = await vm.exec(`/mnt/nn/${app}`, []);
				t.diagnostic(r.stdout);
				assert.match(r.stdout, /^app: 7 passed, 0 failed$/m, r.stdout + r.stderr);
				assert.equal(r.exitCode, 0);
				const who = await vm.exec("sh", ["-c", "id -u; cat /usr/lib/kw-distro"]);
				assert.equal(who.stdout, `1000\n${c.distro}\n`, who.stdout + who.stderr);
				assert.equal(await trouble(vm), "");
			} finally {
				vm.stop();
			}
		});
	}

	test("waits interrupted by signals: every job runs once", { timeout: 600000 }, async (t) => {
		const vm = await createKernel({ kernel: testKernel, nn: { fake: { delayMs: 8 } }, mounts, log: () => {} });
		try {
			await device(vm);
			const r = await vm.exec(NNTEST, ["signal"]);
			t.diagnostic(r.stdout);
			assert.match(r.stdout, /^done 0 failure\(s\)$/m, r.stdout + r.stderr);
			// The context, then one job for each tensor: none twice, none failed.
			const s = vm.stats().nn!;
			assert.deepEqual([s.jobs, s.failed], [41, 0], JSON.stringify(s));
			assert.equal(await trouble(vm), "");
		} finally {
			vm.stop();
		}
	});

	test("no device without the option, or where no context can be made", { timeout: 300000 }, async () => {
		const vm = await createKernel({ kernel: testKernel, mounts, log: () => {} });
		try {
			const r = await vm.exec("sh", ["-c", "ls /dev/accel 2>&1; dmesg | grep -c kwnn; kwbox nn info; echo exit $?"]);
			assert.match(r.stdout, /No such file/);
			assert.match(r.stdout, /^0$/m);
			assert.match(r.stdout, /^exit 3$/m);
			assert.match(r.stderr, /^kwnn: no accelerator: no \/dev\/accel device with the kwnn driver/m);
			assert.equal(vm.nn, undefined);
		} finally {
			vm.stop();
		}
		const logs: string[] = [];
		const refuse = Object.assign(new Error("WebNN is disabled due to some unresolvable issues."), { name: "NotSupportedError" });
		const vm2 = await createKernel({ kernel: testKernel, nn: { fake: { refuse } }, mounts, log: (m) => logs.push(m) });
		try {
			await assert.rejects(vm2.nn!.ready, /unresolvable/);
			assert.deepEqual([vm2.nn!.status.state, vm2.nn!.status.why], ["absent", "NotSupportedError: WebNN is disabled due to some unresolvable issues."]);
			assert.ok(await until(async () => /kwnn: no accelerator/.test(await dmesg(vm2))), "the kernel says why");
			const r = await vm2.exec("sh", ["-c", "ls /dev/accel 2>&1; dmesg | grep kwnn; kwbox nn test; echo exit $?"]);
			assert.match(r.stdout, /No such file/);
			assert.match(r.stdout, /kwnn: no accelerator: NotSupportedError: WebNN is disabled due to some unresolvable issues\.$/m);
			assert.equal(r.stdout.match(/kwnn:/g)!.length, 1, "said once");
			assert.match(r.stdout, /^exit 3$/m);
			assert.match(logs.join("\n"), /\[host\] nn: no accelerator for the guest: NotSupportedError/);
		} finally {
			vm2.stop();
		}
	});

	test("the accelerator goes and comes back under a program", { timeout: 300000 }, async () => {
		const fake = fakeNn();
		const vm = await createKernel({ kernel: testKernel, nn: { ml: fake.ml, builder: fake.builder, describe: "a stand-in" }, mounts, log: () => {} });
		try {
			await device(vm);
			await vm.exec("sh", ["-c", `setsid ${NNTEST} park /tmp/park.out > /tmp/park.log 2>&1 < /dev/null &`]);
			assert.ok(await until(async () => (await vm.exec("cat", ["/tmp/park.log"])).stdout === "ready\n"), "nntest park said ready");
			// The browser loses the context and can make no other.
			fake.ml.refuse = Object.assign(new Error("gone for the test"), { name: "NotSupportedError" });
			(fake.ml.contexts.at(-1) as FakeContext).lose("the test took it");
			assert.ok(await until(() => vm.nn!.status.state === "absent"), "the host detached");
			assert.ok(await until(async () => /^compute: /.test((await vm.exec("cat", ["/tmp/park.out"])).stdout) || (await vm.exec("ls", ["/dev/accel"])).exitCode !== 0), "the guest lost the device");
			// And it is back.
			fake.ml.refuse = undefined;
			await (vm.nn as NnHost).probe();
			assert.equal(vm.nn!.status.state, "attached");
			assert.ok(await until(async () => /^again: /m.test((await vm.exec("cat", ["/tmp/park.out"])).stdout)), "nntest park finished");
			const out = (await vm.exec("cat", ["/tmp/park.out"])).stdout;
			assert.match(out, /^compute: (the context was lost|the accelerator went away.*)\nagain: a new context works\n$/, out);
			const log = await dmesg(vm);
			assert.match(log, /kwnn: a stand-in\n[^]*kwnn: accelerator detached\n[^]*kwnn: no accelerator: NotSupportedError: gone for the test\n[^]*kwnn: a stand-in\n/, log);
			assert.equal(await trouble(vm), "");
		} finally {
			vm.stop();
		}
	});

	test("a snapshot restored without the accelerator, and with one", { timeout: 600000 }, async () => {
		const vm = await createKernel({ kernel: testKernel, nn: { fake: true }, mounts, log: () => {} });
		let snap;
		try {
			await device(vm);
			await vm.exec("sh", ["-c", `setsid ${NNTEST} park /tmp/park.out > /tmp/park.log 2>&1 < /dev/null &`]);
			assert.ok(await until(async () => (await vm.exec("cat", ["/tmp/park.log"])).stdout === "ready\n"), "nntest park said ready");
			snap = await vm.snapshot({ stop: true });
		} finally {
			vm.stop();
		}
		for (const c of [
			{ nn: undefined, want: /^compute: the accelerator went away.*\nagain: no accelerator: no \/dev\/accel device with the kwnn driver.*\n$/, node: false },
			{ nn: { fake: true }, want: /^compute: the accelerator went away.*\nagain: a new context works\n$/, node: true },
		]) {
			const vm2: Instance = await createKernel({ kernel: testKernel, restore: snap, nn: c.nn, mounts, log: () => {} });
			try {
				assert.ok(await until(async () => /^again: /m.test((await vm2.exec("cat", ["/tmp/park.out"])).stdout), 20000), "nntest park finished in the restored guest");
				const out = (await vm2.exec("cat", ["/tmp/park.out"])).stdout;
				assert.match(out, c.want, out);
				assert.equal((await vm2.exec("sh", ["-c", "ls /dev/accel/accel* 2>/dev/null"])).stdout !== "", c.node);
				assert.match(await dmesg(vm2), /kwnn: accelerator detached/);
				assert.equal(await trouble(vm2), "");
				if (c.nn) {
					const r = await vm2.exec("kwbox", ["nn", "test"]);
					assert.match(r.stdout, /kwnn test: 12 passed, 0 skipped, 0 failure\(s\)/, r.stdout + r.stderr);
				}
			} finally {
				vm2.stop();
			}
		}
		// The other way: a machine saved without the accelerator has no driver to give one, and the host says so.
		const plain = await createKernel({ kernel: testKernel, mounts, log: () => {} });
		let bare;
		try {
			await plain.exec("true", []);
			bare = await plain.snapshot({ stop: true });
		} finally {
			plain.stop();
		}
		const vm3: Instance = await createKernel({ kernel: testKernel, restore: bare, nn: { fake: true }, mounts, log: () => {} });
		try {
			await assert.rejects(vm3.nn!.ready, /saved without the accelerator/);
			assert.equal(vm3.nn!.status.state, "absent");
			const r = await vm3.exec("sh", ["-c", "ls /dev/accel 2>&1; kwbox nn info; echo exit $?"]);
			assert.match(r.stdout, /No such file[^]*exit 3\n$/, r.stdout + r.stderr);
			assert.equal(await trouble(vm3), "");
		} finally {
			vm3.stop();
		}
	});
});
