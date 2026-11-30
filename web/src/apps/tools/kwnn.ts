// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Karan Ganesan <hey@karanganesan.com>
// Neural networks: the guest's accelerator (kwnn, /dev/accel/accel0), which
// is this browser's WebNN (.agents/nn.md), through the tool every image has:
// kwbox nn (guest/src/kwnn.c), whose window (gui) shows a picture beside its
// blur, computed as a WebNN graph, against the same blur in C on the guest's
// CPU. Where the browser has no WebNN the guest has no device: the tool says
// so, and its window blurs in C.
import type { TerminalApp } from "../types.ts";

const README = `Neural networks: the guest's accelerator is this browser's WebNN.

  kwbox nn info      the device (/dev/accel/accel0) and what the browser gave it
  kwbox nn test      small graphs of every kind, checked against C
  kwbox nn bench     a job's round trip, data in and out, a convolution against C
  kwbox nn devices   a blur on each kind of device the browser is asked for
                     (default, cpu, gpu, npu) and what it says it ran on
  kwbox nn gui       a window: a picture and its blur (Left/Right: sigma, Space:
                     drift, C: the same in C on the guest's CPU, D: the next kind
                     of device, 1 2 3: pages, Esc)
  python3 -c 'import kwnn; print(kwnn.ML().createContext().description)'
                     WebNN by its own names from Python (python3 -m kwnn)

"no accelerator" means this browser has no WebNN: in Chromium it is behind
chrome://flags/#web-machine-learning-neural-network; the guest then has no
device, as a machine without an NPU, and the window blurs in C.
The window is in the Display window; this shell stays in its Terminal window.
`;

export default {
	id: "kwnn",
	title: "Neural networks",
	desc: "The guest's accelerator on this browser's WebNN: a picture blurred as a graph, against C on the guest's CPU",
	// A small net: three nodes into two into one.
	icon: { svg: '<g fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M5 5l7 4M5 12h7M5 19l7-4M5 5l7 10M5 19l7-10M12 9l7 3M12 15l7-3"/></g><g fill="currentColor"><circle cx="5" cy="5" r="2"/><circle cx="5" cy="12" r="2"/><circle cx="5" cy="19" r="2"/><circle cx="12" cy="9" r="2"/><circle cx="12" cy="15" r="2"/><circle cx="19" cy="12" r="2.2"/></g>' },
	colors: ["#0ea5e9", "#0c4a6e"],
	needs: { display: true },
	files: { "README": README },
	// (info exits 3 without an accelerator; the window opens all the same)
	commands: ["cat README", "kwbox nn info || true", "kwbox nn gui"],
} satisfies TerminalApp;
