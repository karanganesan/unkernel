// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// kwnn's socket link (nn/PROTOCOL.md, The socket link): the library and the
// tool built for this machine (test/nn/native.sh) against the host served
// on a socket (test/nn/relay.mjs, test/nn/link.ts), on the SDK's stand-in
// for WebNN. No kernel is booted: the link is in the device's place.
// Skipped where this machine cannot build the library (no C compiler, or
// no <drm/drm.h>).
//
//   node --test test/nn-link.test.ts (pnpm test:nn-link; pnpm test:nn runs it too)

import { after, before, describe, test } from "node:test";
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { fakeNn } from "../js/core/nn-fake.ts";
import { NnLink } from "./nn/link.ts";

const root = path.resolve(import.meta.dirname, "..");
const dir = mkdtempSync(path.join(tmpdir(), "kw-nn-link-"));
const built = spawnSync(path.join(root, "test/nn/native.sh"), [], { encoding: "utf8", env: { ...process.env, KW_BUILD: dir } });
const skip = built.status === 0 ? false : `the library does not build on this machine: ${(built.stderr || String(built.error)).trim().split("\n")[0]}`;
const KWNN = path.join(dir, "nn/native/kwnn");
after(() => rmSync(dir, { recursive: true, force: true }));

/** Run the relay on the stand-in with a command. */
const relay = (args: string[], cmd: string[]) =>
	spawnSync(process.execPath, [path.join(root, "test/nn/relay.mjs"), "--fake", "--port", "0", "--quiet", ...args, "--", ...cmd], { encoding: "utf8", timeout: 300000 });

function run(cmd: string, args: string[], env: Record<string, string>): Promise<{ code: number | null; stdout: string; stderr: string }> {
	return new Promise((resolve, reject) => {
		const c = spawn(cmd, args, { env: { ...process.env, ...env } });
		let stdout = "", stderr = "";
		c.stdout.on("data", (d) => (stdout += d));
		c.stderr.on("data", (d) => (stderr += d));
		c.on("error", reject);
		c.on("exit", (code) => resolve({ code, stdout, stderr }));
	});
}

describe("kwnn over a socket", { skip }, () => {
	test("the tool's tests, natively through the relay", () => {
		const r = relay([], [KWNN, "test"]);
		assert.match(r.stdout, /^kwnn test: FakeMl .* on tcp:127\.0\.0\.1:\d+$/m, r.stdout + r.stderr);
		assert.match(r.stdout, /^kwnn test: 12 passed, 0 skipped, 0 failure\(s\)$/m, r.stdout + r.stderr);
		assert.equal(r.status, 0);
	});

	test("info says what the host is, and that there is no device", () => {
		const r = relay(["--options", '{"deviceType":"gpu"}'], [KWNN, "info"]);
		assert.match(r.stdout, /^device +tcp:127\.0\.0\.1:\d+ \(no device: a host on a socket, KWNN_LINK\)$/m, r.stdout + r.stderr);
		assert.match(r.stdout, /^host +FakeMl \(JavaScript, 47 operations\)$/m);
		assert.equal(r.status, 0);
	});

	test("the blur against C, in the device's memory and in bands", () => {
		const r = relay([], [KWNN, "blur", "-c", "-s", "3", "test:96x64", path.join(dir, "o.ppm")]);
		assert.match(r.stdout, /the pictures differ by at most [01] of 255/, r.stdout + r.stderr);
		assert.equal(r.status, 0);
	});

	test("a host without WebNN: no accelerator, and why", () => {
		const r = relay(["--no-feature"], [KWNN, "info"]);
		assert.match(r.stderr, /^kwnn: no accelerator: no navigator\.ml on this thread/m, r.stdout + r.stderr);
		assert.equal(r.status, 3);
	});

	test("nothing listening: no accelerator", async () => {
		const r = await run(KWNN, ["info"], { KWNN_LINK: `unix:${path.join(dir, "nobody")}` });
		assert.match(r.stderr, /^kwnn: no accelerator: KWNN_LINK=unix:.*: No such file or directory$/m);
		assert.equal(r.code, 3);
		const bad = await run(KWNN, ["info"], { KWNN_LINK: "vsock:2:1" });
		assert.match(bad.stderr, /not tcp:HOST:PORT or unix:PATH/);
	});

	describe("a link in this process", () => {
		const sock = path.join(dir, "link.sock");
		let link: NnLink, server: net.Server;
		const conns = new Set<net.Socket>();
		before(async () => {
			link = new NnLink(fakeNn(), () => {});
			server = net.createServer((s) => {
				conns.add(s);
				const c = link.connect((b) => s.write(b), () => s.end());
				s.on("data", (d) => c.feed(d));
				s.on("close", () => (c.close(), conns.delete(s)));
				s.on("error", () => {});
			});
			await new Promise<void>((r) => server.listen(sock, r));
		});
		after(() => {
			for (const s of conns) s.destroy();
			server.close();
			link.shutdown();
		});

		test("a unix socket; each connection is a file of the device, gone with it", async () => {
			const before = link.host.stats;
			const [a, b] = await Promise.all([run(KWNN, ["test"], { KWNN_LINK: `unix:${sock}` }), run(KWNN, ["bench", "-n", "2", "round", "data"], { KWNN_LINK: `unix:${sock}` })]);
			assert.match(a.stdout, /^kwnn test: 12 passed, 0 skipped, 0 failure\(s\)$/m, a.stdout + a.stderr);
			assert.match(b.stdout, /^data +16 MiB in and out/m, b.stdout + b.stderr);
			assert.equal(a.code, 0);
			assert.equal(b.code, 0);
			const st = link.host.stats;
			assert.ok(st.opened - before.opened >= 2, "a context for each connection");
			assert.equal(st.contexts, 0, "closed with their sockets");
			assert.equal(link.device.inFlight, 0);
		});

		test("the host goes: a program's jobs end, and it says so", async () => {
			// A bench long enough to be cut: every connection is destroyed once it has run for a moment.
			const p = run(KWNN, ["bench", "-n", "100000", "round"], { KWNN_LINK: `unix:${sock}` });
			await new Promise((r) => setTimeout(r, 300));
			for (const s of conns) s.destroy();
			const r = await p;
			assert.notEqual(r.code, 0, r.stdout);
			assert.match(r.stderr, /the accelerator went away/, r.stdout + r.stderr);
		});
	});
});
