#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// kwnn's host on this machine, for programs built here (nn/PROTOCOL.md, The
// socket link): serves the accelerator on a TCP port (and a unix socket
// with --unix), each connection an open file of the device (test/nn/link.ts:
// NnDevice and NnHost of js/core/nn.ts, as under a kernel). WebNN is a
// headless Chrome's navigator.ml, in a page that the connections reach over
// one WebSocket; with --fake it is the SDK's stand-in (js/core/nn-fake.ts)
// in this process, and no browser is started.
//
//   node test/nn/relay.mjs [--fake] [--no-feature] [--port N] [--unix PATH] [--options JSON]
//        [--browser BIN] [--flags "FLAG ..."] [--quiet] [-- CMD ARGS...]
//
// Default port 10220 (0 picks one; the line "relay: listening on
// tcp:127.0.0.1:PORT" names it). With `-- CMD ARGS...` it runs the command
// with KWNN_LINK set once the host has said whether it has an accelerator,
// and exits with the command's status; without, it serves until killed:
//
//   test/nn/native.sh                                    # the library and the tool, for this machine
//   node test/nn/relay.mjs -- vendor/build/nn/native/kwnn info
//   node test/nn/relay.mjs --fake -- vendor/build/nn/native/kwnn test
//
// --options gives programs that send none MLContextOptions
// (nn.contextOptions). --no-feature starts Chrome without
// --enable-features=WebMachineLearningNeuralNetwork: a program is then told
// that there is no accelerator, and why (with --fake: no stand-in, and Node
// has no WebNN). The browser is found and started
// as test/nn/check.mjs does. The host's lines ("[host] nn: ...") and the
// page's errors go to stderr (--quiet: the errors only). Exit 2 when the
// relay could not run.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, unlinkSync } from "node:fs";
import { createServer } from "node:http";
import { stripTypeScriptTypes } from "node:module";
import net from "node:net";
import { homedir, tmpdir } from "node:os";
import { dirname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { acceptWebSocket } from "../ws-server.ts";

process.removeAllListeners("warning"); // stripTypeScriptTypes is experimental: no warning per run

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "../..");
const argv = process.argv.slice(2);
const dash = argv.indexOf("--");
const args = dash >= 0 ? argv.slice(0, dash) : argv;
const cmd = dash >= 0 ? argv.slice(dash + 1) : [];
const has = (name) => args.includes(name);
const opt = (name, dflt) => {
	const i = args.indexOf(name);
	return i >= 0 ? args[i + 1] : dflt;
};
const quiet = has("--quiet");
const port = Number(opt("--port", "10220"));
const unixPath = opt("--unix");
const contextOptions = opt("--options") ? JSON.parse(opt("--options")) : undefined;
const say = (s) => {
	if (!quiet || !/^(\[host\] nn|link): /.test(s)) console.error(s);
};

// What a connection needs of the host: connect(send, end) -> { feed, close }, and what the host is.
let connect, described, cleanupHost = () => {};

if (has("--fake")) {
	const { NnLink } = await import("./link.ts");
	const { fakeNn } = await import("../../js/core/nn-fake.ts");
	// (--no-feature: a host without WebNN, as Node is)
	const link = new NnLink(has("--no-feature") ? {} : { ...fakeNn(), contextOptions }, say);
	connect = (send, end) => link.connect(send, end);
	described = await link.describe();
	cleanupHost = () => link.shutdown();
} else {
	const findChrome = () => {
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
	};
	const browser = findChrome();
	if (!browser) {
		console.error("relay: no Chrome found (--browser BIN or $CHROME); --fake serves the stand-in");
		process.exit(2);
	}
	// The page: one WebSocket, many connections, as [u32 id][u8 kind][payload].
	// Kinds: 0 open, 1 data, 2 close, 3 a log line (page to Node), 4 the host
	// described (JSON: attached, text).
	const PAGE = `<!doctype html><meta charset="utf-8"><title>kwnn relay</title><script type="module">
const ws = new WebSocket("ws://" + location.host + "/ws");
ws.binaryType = "arraybuffer";
const enc = new TextEncoder();
function msg(id, kind, payload) {
	const b = new Uint8Array(5 + payload.length);
	new DataView(b.buffer).setUint32(0, id, true);
	b[4] = kind;
	b.set(payload, 5);
	ws.send(b);
}
const log = (line) => { console.log(line); if (ws.readyState === 1) msg(0, 3, enc.encode(String(line))); };
addEventListener("error", (e) => log("page error: " + (e.error?.stack ?? e.message)));
addEventListener("unhandledrejection", (e) => log("page rejection: " + (e.reason?.stack ?? e.reason)));
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
const { NnLink } = await import("/test/nn/link.ts");
const link = new NnLink({ contextOptions: ${JSON.stringify(contextOptions ?? null)} ?? undefined }, log);
msg(0, 4, enc.encode(JSON.stringify(await link.describe())));
const conns = new Map();
ws.addEventListener("message", (ev) => {
	const b = new Uint8Array(ev.data);
	const id = new DataView(b.buffer).getUint32(0, true), kind = b[4], payload = b.subarray(5);
	try {
		if (kind === 0) conns.set(id, link.connect((bytes) => msg(id, 1, bytes), () => { conns.delete(id); msg(id, 2, new Uint8Array(0)); }));
		else if (kind === 1) conns.get(id)?.feed(payload);
		else if (kind === 2) { conns.get(id)?.close(); conns.delete(id); }
	} catch (e) { log("relay: connection " + id + ": " + (e?.stack ?? e)); }
});
</script>`;
	// Cross-origin isolated: the link's memory is shared (link.ts).
	const isolation = { "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp", "cross-origin-resource-policy": "same-origin" };
	let page = null;
	const toPage = [];
	let resolveReady;
	const ready = new Promise((r) => (resolveReady = r));
	const sockets = new Map();
	let nextId = 1;
	const sendPage = (id, kind, payload) => {
		const b = Buffer.alloc(5 + payload.length);
		b.writeUInt32LE(id, 0);
		b[4] = kind;
		b.set(payload, 5);
		if (page) page.send(b);
		else toPage.push(b);
	};
	const server = createServer((req, res) => {
		const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
		if (p === "/") {
			res.writeHead(200, { "content-type": "text/html", "cache-control": "no-store", ...isolation });
			res.end(PAGE);
			return;
		}
		const rel = normalize(p.slice(1));
		const file = join(root, rel);
		if (!/^(js\/core|test\/nn)\/[\w.-]+\.ts$/.test(rel) || !existsSync(file) || !statSync(file).isFile()) {
			res.writeHead(404, isolation);
			res.end();
			return;
		}
		try {
			const code = stripTypeScriptTypes(readFileSync(file, "utf8"), { mode: "strip", sourceUrl: rel });
			res.writeHead(200, { "content-type": "text/javascript", "cache-control": "no-store", ...isolation });
			res.end(code);
		} catch (e) {
			say(`relay: cannot strip types of ${rel}: ${e.message}`);
			res.writeHead(500, isolation);
			res.end();
		}
	});
	server.on("upgrade", (req, socket, head) => {
		page = acceptWebSocket(req, socket, head, (b) => {
			const id = b.readUInt32LE(0), kind = b[4], payload = b.subarray(5);
			if (kind === 1) sockets.get(id)?.write(payload);
			else if (kind === 2) {
				sockets.get(id)?.end();
				sockets.delete(id);
			} else if (kind === 3) say(payload.toString());
			else if (kind === 4) resolveReady(JSON.parse(payload.toString()));
		}, () => {
			say("relay: the page went away");
			page = null;
		});
		for (const b of toPage.splice(0)) page.send(b);
	});
	await new Promise((r) => server.listen(0, "127.0.0.1", r));
	const profile = mkdtempSync(join(tmpdir(), "kwnn-relay."));
	const flags = [
		"--headless", "--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-swiftshader", "--no-first-run",
		...(has("--no-feature") ? [] : ["--enable-features=WebMachineLearningNeuralNetwork"]),
		...(opt("--flags", "") || "").split(/\s+/).filter(Boolean),
		`--user-data-dir=${profile}`,
	];
	const chrome = spawn(browser, [...flags, `http://127.0.0.1:${server.address().port}/`], { stdio: ["ignore", "ignore", "pipe"] });
	let chromeErr = "";
	chrome.stderr.on("data", (d) => (chromeErr = (chromeErr + d).slice(-20000)));
	chrome.on("error", (e) => {
		console.error(`relay: cannot run ${browser}: ${e.message}`);
		process.exit(2);
	});
	chrome.on("exit", (c) => {
		say(`relay: the browser exited (${c}); its last output:\n${chromeErr.slice(-3000)}`);
		cleanup(2);
	});
	cleanupHost = () => {
		chrome.removeAllListeners("exit");
		try {
			chrome.kill("SIGKILL");
		} catch {}
		rmSync(profile, { recursive: true, force: true });
	};
	connect = (send, end) => {
		const id = nextId++;
		sockets.set(id, { write: send, end });
		sendPage(id, 0, Buffer.alloc(0));
		return {
			feed: (bytes) => sendPage(id, 1, bytes),
			close: () => {
				if (sockets.delete(id)) sendPage(id, 2, Buffer.alloc(0));
			},
		};
	};
	described = await Promise.race([ready, new Promise((r) => setTimeout(() => r(null), 60_000))]);
	if (!described) {
		say(`relay: no answer from the page within 60 s\n${chromeErr.slice(-3000)}`);
		cleanup(2);
	}
}

function cleanup(code) {
	cleanupHost();
	if (unixPath) try {
		unlinkSync(unixPath);
	} catch {}
	process.exit(code);
}
for (const sig of ["SIGTERM", "SIGINT"]) process.on(sig, () => cleanup(0));

say(described.attached ? `relay: ${described.text}` : `relay: no accelerator: ${described.text}`);

function onSocket(sock) {
	sock.setNoDelay?.(true);
	const c = connect((bytes) => sock.write(bytes), () => sock.end());
	sock.on("data", (d) => c.feed(d));
	sock.on("end", () => c.close());
	sock.on("close", () => c.close());
	sock.on("error", () => {});
}
const tcp = net.createServer(onSocket);
try {
	await new Promise((r, j) => tcp.listen(port, "127.0.0.1", r).on("error", j));
} catch (e) {
	console.error(`relay: cannot listen on port ${port}: ${e.message}`);
	cleanup(2);
}
const link = `tcp:127.0.0.1:${tcp.address().port}`;
say(`relay: listening on ${link}`);
if (unixPath) {
	try {
		unlinkSync(unixPath);
	} catch {}
	net.createServer(onSocket).listen(unixPath, () => say(`relay: listening on unix:${unixPath}`));
}
if (cmd.length) {
	const child = spawn(cmd[0], cmd.slice(1), { stdio: "inherit", env: { ...process.env, KWNN_LINK: link } });
	child.on("error", (e) => {
		console.error(`relay: cannot run ${cmd[0]}: ${e.message}`);
		cleanup(2);
	});
	child.on("exit", (code, sig) => cleanup(code ?? (sig ? 128 : 1)));
}
