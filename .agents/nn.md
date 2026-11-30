# Guest neural networks on WebNN (kwnn)

Built: the kernel's device, the host, the command stream, the C library,
`kwbox nn` with its window, the Python binding, the socket link for
programs built on this machine and the page's option (Parts), tested on a JavaScript stand-in for WebNN (`pnpm test:nn`, `node
test/nn/gui-check.mjs`) and on Chromium's (`node test/nn/check.mjs`, and
the page: `node test/nn/page-check.mjs`; testing.md). Planned: the
framework plug-ins and a GTK window (Parts planned). `test/nn/probe.mjs`
and `test/nn/blur.mjs` ask a browser's WebNN directly, with no guest.

`createKernel({ nn: true })` in a browser whose `navigator.ml` can make a
context gives the guest a neural network accelerator the way Linux has
one: a compute accelerator device, `/dev/accel/accel0` (driver
`kwnn`), a user-space driver for it, and that driver's plug-ins for the
inference frameworks. Behind the device is the page's WebNN, i.e. the
browser's own LiteRT, Core ML or ONNX Runtime backend on the host's CPU,
GPU or NPU, in place of the frameworks' kernels on the guest's CPU under
kwemu. In a browser without WebNN (most, today: WebNN, below) the guest
has no such device and its programs run as they do now.

```
app -> LiteRT (pip's ai-edge-litert)    -> libkwnn_litert.so   an external delegate, as Mesa's libteflon.so (planned)
app -> ONNX Runtime (pip's onnxruntime) -> libkwnn_ort.so      a plugin execution provider (planned)
app -> kwnn.h, `kwbox nn`, python3 `kwnn`                      all of WebNN, by its own names
    -> libkwnn (nn/lib): the first /dev/accel/accel* whose DRM driver is kwnn
    -> /dev/accel/accel0 (drivers/accel/kwnn.c): a context per open file, jobs
    -> wasm_driver_nn_* imports, IRQ 15
    -> NnDevice, NnHost (js/core/nn.ts, on the kernel's thread in both modes)
    -> navigator.ml: an MLContext per open file, MLGraphBuilder, MLTensor
```

## Rules

Each decides something below; change one only with new facts.

1. **As Linux does it.** An NPU on Linux is a device of the kernel's
   compute accelerator class with a user-space driver that the frameworks
   load (How Linux exposes an NPU). kwnn is that, not a socket only its
   own programs know: the node, its permissions, its lifetime (a context
   per open file, gone with the file) and its discovery are the kernel's.
2. **Only where the browser allows it.** The device exists while the
   host can make a WebNN context, and at no other time: no
   `navigator.ml` (the flag is off, Firefox, Safari, Node), a refused
   `createContext()`, a context lost for good or a snapshot restored
   where there is none all mean no `/dev/accel/accel0`, which is how a
   Linux program learns that a machine has no NPU. Nothing sniffs a
   browser's name or version.
3. **Nothing about WebNN is written down twice.** Which operations
   exist, what each takes, the data types and their sizes, the context
   options and the limits are asked of the browser when a context is
   made and passed on as they are. The kernel driver carries bytes it
   does not read; the host calls the builder's methods by the names the
   guest sends; the library has no operation list. The draft is still
   changing (WebNN, Still moving), and a table would be wrong within
   months.
4. **All of WebNN.** The library, its Python binding and its command
   line expose every interface member (The whole API), so a program can
   do in the guest whatever a page can do with `navigator.ml`. The
   framework plug-ins are built on that, and are not the only way in.
5. **Shown by native programs.** The demonstration is a command and a
   GTK window in the guest, written as Linux programs are (The demo).
   The two scripts under `test/nn/` are bench tests of the host's side.

## How Linux exposes an NPU (read 2026-11-30)

Read in mainline at 7.4-rc5 (`Documentation/accel/introduction.rst`,
`drivers/accel/`, `include/uapi/drm/*_accel.h`), Mesa main at 27.0-devel
(`src/gallium/frontends/teflon/tfl_device.c`,
`auxiliary/pipe-loader/pipe_loader_drm.c`, docs.mesa3d.org/teflon.html)
and systemd main (`rules.d/50-udev-default.rules.in`).

- **The kernel has a class for them.** With `CONFIG_DRM_ACCEL`, a DRM
  driver that sets `DRIVER_COMPUTE_ACCEL` (which excludes `DRIVER_RENDER`
  and `DRIVER_MODESET`) and opens through `accel_open()` gets
  `/dev/accel/accel*` on char major 261, `/sys/class/accel/accel*/` and
  `/sys/kernel/debug/accel/*/`: its own nodes "to prevent the extensive
  user-space graphic software stack from trying to use an accelerator as
  a GPU". Six drivers: habanalabs (Gaudi), ivpu (Intel's NPU), qaic
  (Qualcomm Cloud AI 100), amdxdna (AMD's Ryzen AI NPU), rocket
  (Rockchip RK3588) and ethosu (Arm Ethos-U).
- **The class gives a node, not an inference interface**: each driver
  has its own ioctls. What they share is a shape:

  | Driver | Asks what it can do | Buffers | Work | Done |
  | --- | --- | --- | --- | --- |
  | ivpu | `GET_PARAM` (`PARAM_CAPABILITIES`) | `BO_CREATE`, `BO_INFO`, `BO_CREATE_FROM_USERPTR` | `SUBMIT`, `CMDQ_CREATE`, `CMDQ_SUBMIT` | `BO_WAIT` |
  | amdxdna | `GET_INFO`, `GET_ARRAY` | `CREATE_BO`, `GET_BO_INFO`, `SYNC_BO` | `CREATE_HWCTX`, `CONFIG_HWCTX`, `EXEC_CMD` | `WAIT_CMD` |
  | ethosu | `DEV_QUERY` (type, size, pointer) | `BO_CREATE`, `BO_MMAP_OFFSET`, `CMDSTREAM_BO_CREATE` | `SUBMIT` | `BO_WAIT` |
  | rocket | | `CREATE_BO`, `PREP_BO`, `FINI_BO` | `SUBMIT` (jobs of tasks, the buffers read and written) | `PREP_BO` |
  | qaic | `MANAGE` | `CREATE_BO`, `MMAP_BO`, `ATTACH_SLICE_BO` | `EXECUTE_BO`, `PARTIAL_EXECUTE_BO` | `WAIT_BO` |

  A query, buffers the device reads and writes (GEM objects; ivpu and
  amdxdna also take user memory), a submit of a command stream that user
  space compiled for that hardware (the kernel validates ethosu's), and
  a wait. A context is the open file (ivpu, rocket) or an explicit
  object (amdxdna). habanalabs sets `DRIVER_COMPUTE_ACCEL` alone, with
  no GEM.
- **The frameworks are the common layer.** "All these devices typically
  have different runtime user-space software stacks, that are
  tailored-made to their h/w ... Typically, the common layer in
  user-space will be the DL frameworks" (introduction.rst). So a program
  reaches an NPU through a plug-in of the framework it already uses:
  - Mesa's Teflon, the vendor-neutral one: a TFLite external delegate,
    `libteflon.so` (Debian trixie's `mesa-teflon-delegate`, arm64, in
    `/usr/lib/teflon/`). It exports `tflite_plugin_create_delegate()` and
    `tflite_plugin_destroy_delegate()`, opens `/dev/accel/accel0`,
    `accel1`, ... in turn (`pipe_loader_accel_probe()`), takes the one
    whose DRM driver name it knows (rocket, ethosu, qaic; else an etnaviv
    render node), and returns NULL with "Couldn't open kernel device"
    when there is none. The program names the file:
    `load_delegate("/usr/lib/teflon/libteflon.so")`. Its tested models
    are all quantized (uint8).
  - The vendors': each is a library the framework is told to load (an
    ONNX Runtime execution provider, a LiteRT delegate, an OpenVINO
    device plug-in) over that vendor's node.
- **Permissions**: udev's default rule is `SUBSYSTEM=="accel",
  GROUP="render", MODE="{{GROUP_RENDER_MODE}}"`, the render nodes' group
  and mode (0666 unless a distribution builds systemd otherwise).
- **What Linux does not have**: an inference interface across vendors
  (nothing like Android's NNAPI), and a registry of framework plug-ins.
  ONNX Runtime and LiteRT load an accelerator's library when the program
  names it and not otherwise (Guest interfaces), on every vendor's
  hardware. kwnn inherits both; it does not invent a third way.

## WebNN (2026-11-30)

Read: the draft (www.w3.org/TR/webnn/), the working group's repository
(github.com/webmachinelearning/webnn) and minutes (2026-10-26), Chromium
at 159.0.8154.34 and on main, blink-dev's "Intent to Experiment: WebNN"
thread, chromiumdash.appspot.com, chromestatus.com, webnn.io.

- **Specification**: a W3C Candidate Recommendation Draft, republished
  with each change (2026-11-20; the last snapshot is of 2026-01-22). The
  working group's charter runs to 2027-04-30 and names "Q1 2027:
  Recommendation for WebNN"; a Proposed Recommendation needs "at least
  two independent, interoperable implementations of every feature".
- **The interfaces**, all `[SecureContext, Exposed=(Window, Worker)]`,
  behind the Permissions Policy feature `webnn` (default allowlist
  `self`):
  - `navigator.ml.createContext(options)`, or `(GPUDevice)`;
  - `new MLGraphBuilder(context)`: `input()`, `constant()` (from a
    buffer, a number or a constant tensor), 95 operations, `build()`,
    once per builder;
  - `MLContext`: `createTensor()`, `createConstantTensor()`,
    `writeTensor()`, `dispatch()`, `readTensor()`, `opSupportLimits()`,
    `destroy()`, `lost`, `accelerated`, and for WebGPU
    `createExportableTensor()` and `exportToGPU()`;
  - `MLGraph.destroy()`, `MLTensor.destroy()`.

  `constant()` and `writeTensor()` copy the bytes at the call.
  `dispatch()` returns at once and reports nothing: a result is awaited
  through `readTensor()`, and an execution error has no channel yet
  (issue 716). Buffers are `AllowSharedBufferSource`: "Using Uint8Array
  regardless of the descriptor's dataType is supported as a generic way
  of representing a slice of an ArrayBuffer, for example part of a
  WebAssembly.Memory instance".
- **What a context can do is asked, never known.** `opSupportLimits()`
  lists, per operation and operand, the data types and ranks this
  context takes. "Implementations MAY support fewer data types for
  operands than specified, but MUST support at least the specified
  required data types", and the required ones are only float32, float16,
  int32, int8 and uint8: never int64, which ONNX models use for shapes
  and indices. Device choice is a hint: "the concrete device selection
  is left to the implementation ... no device enumeration mechanism is
  defined".
- **Still moving**:
  - Context options: `deviceType` was removed in 2025 (PR 809),
    `accelerated` added (PR 895), and an approved, unmerged PR (923)
    replaces both with `computePolicy`; "MLContextOptions is under
    active development, and the design is expected to change".
    Chromium 158 has no `MLContext.accelerated` (Measured).
  - Data types: `bfloat16` and `float8e4m3` were added on 2026-10-21 (PR
    956); Chromium 158 lists `int4`, which the draft does not.
  - Operations: 17 were added in 2025 (quantizeLinear, dequantizeLinear,
    the gathers and scatters, cumulativeSum, tile, reverse, sign,
    roundEven, isNaN, isInfinite, four logical ones); `topK` is drafted;
    a rename dropping "2d" (`conv2d` to `conv`, the pools, `resample2d`)
    is called resolved but has not landed (issue 904); removing `lstm`
    and `gru` is under review (issue 689).
  - `createConstantTensor()` may go (issue 940): the one Chromium
    backend that had it was removed (Measured: refused).
- **Not in it**: dynamic shapes (every dimension is a positive number;
  an explainer of 2026-10-15, implemented "only on the ORT backend", and
  no specification text); saving a compiled graph (an explainer:
  `saveGraph()`, `loadGraph()`); custom operations; constants given as a
  stream (issue 901: more than 3 times a 4 GB model's size in memory
  while its graph is built).
- **Where it runs.** Chromium only (Chrome, Edge), behind a flag in
  every stable version (159 on Windows, macOS and Android, 158 on Linux,
  2026-11-24): `chrome://flags/#web-machine-learning-neural-network`,
  the feature `WebMachineLearningNeuralNetwork` (`default_state = false`,
  on main too: `services/webnn/public/mojom/features.mojom`;
  `--enable-experimental-web-platform-features` does not turn it on). An
  origin trial was approved for 145-147, slipped twice, left Android out
  and was disabled on 2026-03-27 over "release blocking issues"
  (blink-dev); the working group's minutes of 2026-10-26 say
  "tentatively targeted for version 160, pending fixes from Windows
  platform and hardware-vendor backend teams" (160 is stable on
  2027-01-05), and no new intent has been posted. Mozilla's position is
  positive, with nothing in Firefox's tree (bug 2005145, an experimental
  component on the Rust implementation rustnn, is NEW); WebKit has given
  no position, and Safari has nothing. Node, Deno and Bun have none; the
  JavaScript polyfill was archived in 2024 with the old `compute()`.
- **What is behind it**, by the host (Chromium 159's `services/webnn`;
  the DirectML backend left in 149):

  | Host | Backend | Runs on |
  | --- | --- | --- |
  | Windows 11 24H2 and later | ONNX Runtime through Windows ML, the OpenVINO and WebGPU execution providers enabled, graphs compiled in a process of their own | CPU, GPU, Intel's NPU |
  | macOS 14.4 and later on Apple silicon, not in a private window | Core ML | CPU; "all compute units" (GPU, Neural Engine) when asked |
  | Linux, ChromeOS, Android, and every other case | LiteRT | CPU: XNNPACK in the page's process, min(4, (cores + 1) / 2) threads. GPU: LiteRT's WebGPU accelerator, only in Google's own Chrome builds up to 159, in every desktop build from 160 on |

  Every context is made through the GPU process, which must have GL
  (software GL counts): a headless shell from 159 on needs
  `--enable-unsafe-swiftshader` (read, not run). Chromium still chooses
  by the removed `deviceType` (default "cpu") and has no `accelerated`;
  it exposes the interfaces to windows and dedicated workers only; it
  dropped `createContext(GPUDevice)` in 146, and `exportToGPU()` works on
  the ONNX Runtime and Core ML backends, not on LiteRT.
- **Backends differ**: Core ML takes no int64 anywhere, ranks up to 5,
  and prefers nchw; LiteRT is in Measured; the ONNX Runtime backend
  takes every type up to rank 8. LiteRT keeps a graph's constants in a
  weights file (4 GiB a graph, 8 GiB an origin, and only while the
  temporary volume keeps 10% free); without one (a private window, or
  refused) a constant is at most 128 MiB and a model 1.5 GiB.
- **What it buys, by others' numbers**: Google (2026-07-09, a MacBook
  Pro M4, LiteRT.js; wasm on the CPU, WebGPU, WebNN on Core ML):
  EfficientNet 23.9, 4.0 and 3.1 ms; YOLO11n 129, 22 and 12 ms; Whisper
  Base 3331, 114 and 50 ms. Intel (2024, Linux, one core): WebNN on
  XNNPACK at about 93% of native and 1.8-4.5 times wasm with SIMD.
- So today a guest would get the device where the user turned the flag
  on, and later on origins in an origin trial. On a Linux host that
  means the host's CPU at native speed, and its GPU from Chrome 160
  (Open questions, The gain); on macOS and Windows a GPU or an NPU.

## Measured (2026-11-30)

`node test/nn/probe.mjs` (a page that asks `navigator.ml`; no guest, no
SDK) in Playwright's Chromium 158 (chromium-1243), headless, on 4 vCPUs
of a 2.1 GHz Xeon without a GPU; ranges over 3 runs.

- Without `--enable-features=WebMachineLearningNeuralNetwork` there is
  no `navigator.ml` (`--no-feature`). With it there is, on the page and
  in a dedicated worker; 158 needs no GPU flag for it (the script passes
  `--enable-unsafe-swiftshader` for later versions). With
  `--disable-software-rasterizer` `createContext()` rejects ("WebNN is
  disabled due to some unresolvable issues"): it needs the GPU process
  even to compute on the CPU.
- Every context runs on the CPU whatever `powerPreference` or
  `deviceType` asks: `MLGraph.devices` is `["cpu"]`,
  `preferredInputLayout` "nhwc". This build has no GPU accelerator
  (WebNN, What is behind it); adding `WebNNLiteRTGpuInRenderer` with
  SwiftShader's WebGPU changed nothing. By Chromium's rule XNNPACK has
  2 threads on this host.
- `opSupportLimits()`: 95 operations, which are exactly the builder's
  methods other than `input`, `constant` and `build`; per operand its
  data types and rank range (conv2d: float32 and float16, rank 4; add:
  float32, float16, int32, int64, rank 0-6; gather's indices: int32,
  uint32, int64). Inputs, constants and outputs: float32, float16, int32,
  uint32, int64, uint64, int8, uint8, int4, rank 0-8;
  `maxTensorByteLength` 2^31 - 1. 23 KB as JSON. float32 and float16 are
  taken by 91 operations, int32 by 46, int64 by 37, uint8 by 33.
- **A host needs no table.** A data type's size is what a tensor of 16
  elements reads back (float16 16 bits, int64 64, int4 4, ...). A
  20-line function that decodes JSON and calls `builder[name](...)`
  ran conv2d with a bias operand inside its options, clamp to Infinity,
  split (two results), concat of a list, a number constant and mul, with
  the right numbers, and refused `constructor`.
- Refused at the builder's call, by a TypeError that starts with the
  operation's `label`: a dimension that is 0 or null, rank 9, a data
  type the operation does not list, an operand of another builder. A
  builder builds once. An option the dictionary does not have is
  ignored, so a misspelt one is silent.
- `constant()` copies at the call, 0.8-1.1 ms a MiB on the calling
  thread; `build()` then takes 1.1-1.9 ms a MiB of constants (128 MiB:
  142-222 ms; 1 GiB as 64 constants: 0.7-0.9 s after 0.9 s of
  `constant()` calls). 4000 `add` calls take 4-5 ms and their build
  40-74 ms.
- In an Incognito window (`--flags --incognito`; Playwright's isolated
  contexts too) one constant over 128 MiB (134217728 bytes) fails
  `build()`: "NotSupportedError: Buffer size is over inline limit" (no
  weights file there: WebNN, Backends differ). In a normal window
  512 MiB builds.
- A round trip (`writeTensor()` of 4 floats, `dispatch()`,
  `readTensor()`): 110-120 us. With a 1 MiB tensor in and out (through
  relu) 1.9-2.4 ms, with 16 MiB 28-34 ms.
- Dispatches run in the order called (16 chained through two tensors,
  one read). One graph's output tensor is another's input with no read
  between. One tensor cannot be input and output of a dispatch.
- 16 convolutions (3x3, 64 channels, 112x112: 7.4 G multiply-adds)
  take 104-118 ms a run: 63-71 G multiply-adds a second.
- `writeTensor()`, `readTensor()` into a buffer and `constant()` take
  views on shared memory (a shared `WebAssembly.Memory`), as the SMP
  kernel's is.
- `destroy()` resolves `lost` ("destroy() called on MLContext."), and
  every later call throws InvalidStateError. A destroyed graph's
  dispatch throws.

Not measured: the guest's CPU on the same work (Open questions, The
gain), any GPU or NPU backend, macOS, Windows, a phone.

## Measured through the guest (2026-11-30)

`node test/nn/check.mjs --direct` (the base shell in the same headless
Chromium 158 on the same machine, the guest's `kwbox nn` on the
browser's WebNN, CPU backend; inline unless said). One run each, with
ranges where several were made: this host's timings vary by 10 to 20%
from run to run, so differences of a few percent mean nothing.

- `kwbox nn test` passes all 12 checks on Chromium's 95 operations,
  inline, in worker mode (the kernel worker's `navigator.ml`) and on 2
  CPUs. Without the feature the guest has no node, `dmesg` says `kwnn: no
  accelerator: Error: no navigator.ml on this thread`, and `kwbox nn
  info` exits 3.
- **The gain.** The guest's CPU computes floats in software (kwemu.md,
  softfloat): the benchmark's 3x3 convolution of 32 channels on 128x128
  (151 M multiply-adds) takes 3.4 to 3.8 s in C in the guest, 0.04 G
  multiply-adds a second. On the accelerator it takes 6.4 to 9.7 ms:
  350 to 570 times as fast. The blur, bytes in and out, built the way
  the tool's tuning picks here (folded+split in 2 or 3 bands: The demo),
  in ms:

  | picture | C on the guest's CPU | accelerator | the same graphs on the page's own WebNN | the same way in one band | the plain graph |
  | --- | --- | --- | --- | --- | --- |
  | 640x480, sigma 4 (25 taps) | 422-450 | 5.5-7.0 | 5.8-6.3 | 7.3-9.5 | 26.6 |
  | 640x480, sigma 8 (49 taps) | 607-630 | 8.8-9.6 | 10.1 | 13.5-14.5 | 115.8 |
  | 1920x1080, sigma 4 | 2417-2642 | 33.8-37.4 | 38.8 | 53.5-61.8 | 194 |
  | 1920x1080, sigma 8 | 4285 | 60.6 | 55.8 | 103-115 | 817 |
  | 604x400, sigma 4 | 358-367 | 4.4-4.9 | 4.7 | 6.1-6.4 | 25.4 |

  The results equal C's to within 1 of 255 (byte for byte where the
  kernel is not cut), in any number of bands.
- **Where a blur's time went** (the plain graph, 640x480, sigma 4, 26.5
  ms, each part measured by a graph without it, `--direct`'s way): the
  data in and out 2.2 ms, the two casts 2.7, clamp and roundEven 1.4,
  pad's reflection 8.5 (LiteRT's MIRROR_PAD), the two depthwise
  convolutions 10.6. Reflection by slices costs 0.7, quantizeLinear in
  place of clamp, roundEven and cast 0.3, and the two convolutions with
  the pixels across as channels 3.6. A depthwise kernel longer than 25
  taps falls off XNNPACK's single pass: 49 taps took 4 times 25's time,
  and two convolutions of 25 and 24 taps, summed, take twice.
- **Graphs beside each other.** Chromium computes each graph of a
  context on a thread of its own, and a graph's operations in turn (on
  2 threads). Two 604x400 blurs dispatched at once on two graphs took
  4.0 ms each, 7.6 one after the other (4 vCPUs). So the picture cut
  into bands of rows, a graph each, all dispatched before any is waited
  for, is done sooner, with the same bytes (`test/nn/check.mjs --direct`
  builds the same on the page; 604x400 at sigma 4 on the page, ms):

  | bands | one blur at a time | one alone, 0.2 s after the last | two in flight, each |
  | --- | --- | --- | --- |
  | 1 | 6.5 | 9.0 | 5.4 |
  | 2 | 5.2 | 6.3 | 4.2 |
  | 3 | 4.7 | 6.0 | 3.7 |
  | 4 | 5.1 | 6.5 | 3.9 |

  At 1920x1080 it was 64.7, 46.2, 38.6 and 38.5 ms for 1 to 4 bands; at
  256x256 2.5, 1.5 and 1.7 for 1 to 3. The count that is fastest
  depends on the picture, the kernel and the cores, so the tool finds
  it by trying (The demo). A context's `powerPreference` or
  `deviceType` made no difference to any of it here.
- **What the guest's path costs.** Nothing that this host can show on a
  blur waited for (the differences above are inside its noise), and
  nothing on blurs in a row: the window, with two in flight, makes 258
  to 266 a second of a 604x400 picture (3.8 ms each, at best 302),
  which is the graphs' own time on the page (The demo).
  Data through an `identity` graph and back, in ms (`kwbox nn bench
  data`, best median of two passes):

  | each way | the device's memory | the program's memory | the page: `readTensor(t, buffer)` | the page: `readTensor(t)` and a copy |
  | --- | --- | --- | --- | --- |
  | 1 MiB | 2.1-2.4 | 2.3-2.7 | 1.9 | 2.5 |
  | 4 MiB | 7.5 | 7.9-8.7 | 6.9 | 9.3 |
  | 16 MiB | 32.5 | 35-37 | 32.1 | 43.4 |

  The browser's own copies are the cost: `writeTensor()` 0.6 ms a MiB,
  a read 1.3 ms a MiB into the caller's buffer and 1.9 into a new one.
  Before buffer objects and direct reads the guest's 16 MiB took 53 ms.
- **A job's round trip** (16 bytes in and out): 110 to 115 us (medians
  of 600 in one boot; 115 to 155 for the tool's 50 in other boots),
  against 127 to 145 us on the page's own (`probe.mjs`, three runs;
  both move by 20 us and more from run to run). The waiting task gives the
  browser the CPU itself and takes the interrupt where it stands (the
  driver's `wait_us`, kernel/devices.md). When it slept instead, the
  round trip was 125 to 140 us (four pairs run in turn in one boot,
  each pair 15 to 25 us apart): of it 54 to 58 us inside the
  submit call, nearly all of them the browser's three calls
  (`writeTensor()`, `dispatch()`, `readTensor()`: 35 to 55 us when the
  page makes them), then 97 to 114 us until the read resolved, and 5 us
  until the kernel had reaped; on the way to sleep 9 us from the submit
  call's return to the idle call, and 15 to 18 us in that call before
  the thread was the browser's (`poll_oneoff` in `js/core/wasi.ts`,
  which read the kernel's two subscriptions through objects and BigInts
  and now reads them as numbers). The browser's own round trip is
  longer the longer the page waits between two (125 us one after the
  other, 170 with 100 us between, 290 with 300), so what the guest's
  path adds to a job's period it pays for twice: the switch to the idle
  task and back was such an addition, and the wait in the host, which
  a job that is waited for cannot do without, is what is left.
  On Node with the stand-in, where the browser's part is next to
  nothing, the same round trip is 11 to 13 us (15 to 18 with the sleep,
  28 before what follows)
  and a job that does nothing 5.5 us from the guest's ioctl to its
  return. The host's part of a compute job is 1.0 to 1.2 us (submit,
  completion and reap, timed without a kernel on a WebNN that does
  nothing: 1.9 to 2.3 before a job of `compute` messages that came
  before ran without the general loop and its chains of promises, 4.2
  before the host kept its views of the memory and a command's parsed
  messages), and the library's 3 us (the command 1.2 to 1.7, the reply
  1.2 before it knew an inference's reply by its bytes);
  pinning costs 34 ns a page (105 on the SMP kernel; `nntest cost`).
- **From another CPU than 0** a job goes to CPU 0 by its interrupt, and
  to sleep and be woken there cost more than a short job: 46 to 68 us
  for one that does nothing, from CPU 1 of 2. The waiter now looks for
  its job before it sleeps while its file's jobs are short (the
  driver's `look_us`, kernel/devices.md): 9 to 13 us, a round trip on
  the stand-in 63 to 65 us (92 to 113 without, 15 to 16 on CPU 0), and on
  Chromium's WebNN 175 to 195 us (190 to 290 without, 120 to 125 on CPU
  0; `kwbox nn bench -c 1 round`).
- **The library on the guest's CPU.** Looking into the context's reply
  (23 KB of limits) took 8.6 ms at `kwnn_open()` and 0.6 ms for each
  limit asked, because skipping a JSON value walked it token by token;
  counting brackets in one pass made the open 2 ms shorter than the
  browser's own 6 and a limit 0.05 ms, and the tool asks its nine once
  for a context. New pages cost the guest dearly (5 ms to write a 256
  KB filter into freshly mapped memory, 0.5 ms into memory written
  before), so the tool keeps one room for its filters; and software
  floats do (20 ms for a 256x256 picture made with `sqrt` and `fmod`),
  so the tuning's picture is made with integers. And `printf()` does: 6
  to 16 us for one number, where a builder call made eleven of them, 80
  to 128 us a call; the library writes its numbers itself and copies
  what lies between them in runs, 23 to 26 us a call, and the tool
  fills a filter by doubling. A 640x480 blur's graph is built in 20
  ms, 14 to 17 of them the browser's `build()`, and its two bands' in
  20 to 23 with 16 to 20 (one graph took 25 to 28 ms before the library
  wrote its numbers, 40 to 54 before the kept room).
- A buffer of the program's own memory was 2 to 26 runs of pages for 16
  MiB, one of the device's 1 (kernel/devices.md, kwnn).
- **Beside a busy guest.** WebNN's promises resolve on the kernel's
  thread, which yields to the host only every 20 ms while user code runs
  (kernel.md, IRQs and time): with a shell loop spinning beside it, the
  round trip was 20.3 ms and the 640x480 blur 40.9 ms, in every mode.
  With the driver's `kw_host_work_begin()` (the CPU yields after an
  eighth of a job's age, from 250 us on) they are 0.8 ms and 26.2 ms.

## Guest interfaces (read 2026-11-30)

What stock builds let an out-of-tree accelerator plug into, on aarch64
Linux. Read: onnxruntime.ai's plugin execution provider pages and the
headers of the 1.32.0 packages, LiteRT at v2.4.1, PyPI's file lists,
sources.debian.org, pkgs.alpinelinux.org.

| Interface | Stock builds that load it | How a program asks for it | Plan |
| --- | --- | --- | --- |
| LiteRT external delegate (`tflite_plugin_create_delegate()`, `tflite_plugin_destroy_delegate()`) | pip's `ai-edge-litert` 2.4.1 (manylinux_2_27_aarch64, Python 3.10-3.14), `benchmark_model` | `load_delegate("lib.so")` into `Interpreter(..., experimental_delegates=[d])`; `--external_delegate_path` | package 1 |
| LiteRT backend (`LiteRtDispatchQueryInterface`, `LiteRtCompilerPluginQueryInterface`; ABI 1.0.0 since v2.4.0 of 2026-11-20) | the same wheel's `CompiledModel` | `hardware_accel=HardwareAccelerator.NPU`; found in a directory the environment names | later |
| ONNX Runtime plugin execution provider (`CreateEpFactories`, `ReleaseEpFactory`; since 1.23 of 2025-09-25) | pip's `onnxruntime` 1.32.0 (manylinux_2_28_aarch64, Python 3.11-3.14), forky's 1.23.2; not trixie's 1.21.0 | `register_execution_provider_library(name, path)`, then `get_ep_devices()` and `add_provider_for_devices()`, or `set_provider_selection_policy(PREFER_NPU)` | package 2 |
| ggml backend (`GGML_BACKEND_PATH`) | llama.cpp and whisper.cpp built with `GGML_BACKEND_DL` (sid's are; trixie has neither) | an environment variable, the only one of these that needs no code | no: the interface is ggml's private one, and kwvk runs llama.cpp |
| wasi-nn | Wasmtime, WasmEdge, WAMR | `load()` of model bytes (ONNX, TFLite, GGML, ...) | no: it takes model files, not graphs |

- Neither pip package has a musllinux wheel, and `tflite-runtime` ended
  at 2.14.0 in 2023 (Python 3.11 at most): Debian first. Alpine's own
  `py3-onnxruntime` (1.24.4 in 3.24) is new enough for the provider
  interface; `onnxruntime-node` (1.31.1) runs on Linux, and whether its
  binding registers a library was not checked.
- Nothing registers a library by itself: "Users are expected to call
  OrtApi::RegisterExecutionProviderLibrary()" (ONNX Runtime's packaging
  guide, which also names such packages `onnxruntime-ep-NAME` with a
  `get_library_path()`), and LiteRT's delegate is a path the program
  passes. A program that takes no such option cannot use any vendor's
  accelerator, kwnn's included.
- An execution provider is told only the hardware ONNX Runtime found
  itself (`GetSupportedDevices`), and on Linux that is the CPU and the
  GPUs of `/sys/class/drm/card*` with PCI ids: "get NPU devices: TODO
  figure out how to discover these" (`core/platform/linux/
  device_discovery.cc` in 1.27.1; 1.32's was not read). So a provider
  for an NPU makes its own device (`CreateHardwareDevice`, which needs
  a registration name ending in `.virtual`), and kwnn's does that, of
  type NPU, only while the node is there: `PREFER_NPU` then picks it.
- ONNX Runtime's own WebGPU provider is such a package
  (`onnxruntime-ep-webgpu` 0.6.0, with an aarch64 wheel: Dawn on
  Vulkan), so it may already run in the guest on kwvk: untried, and the
  bar for package 2 (Work packages, 0).
- `pywebnn` (0.5.12, the rustnn project's) is WebNN in Python on a local
  ONNX Runtime; it has no aarch64 wheel. The binding below takes the
  W3C names instead of its snake_case ones, so that the specification is
  its manual.

## Parts

- **Kernel** (`drivers/accel/kwnn.c`, one patch, `wasm: kwnn, a compute
  accelerator on the JavaScript host's WebNN`; uAPI
  `include/uapi/drm/kwnn_accel.h`, of which `nn/lib/kwnn_accel.h` is the
  library's copy): a DRM driver with `DRIVER_COMPUTE_ACCEL` on the
  platform device `kwnn`, so `/dev/accel/accel0` (261:0) and
  `/sys/class/accel/accel0`; its name in `DRM_IOCTL_VERSION` is `kwnn`,
  which is what user space matches, as Teflon matches `rocket`. It knows
  nothing of WebNN, as kwbt knows nothing of what is behind its packets
  (kernel/devices.md).
  - Imports (`wasm_driver_nn_*`), none of which suspends: `init` (<= 0:
    no device, nothing registered or allocated); `status` (attached or
    not, and events the read clears: jobs done, attached or detached);
    `info(buf, max)` (`struct kwnn_hinfo`: the interface version, the
    limits of a job, and the host's description, or why it has no
    accelerator; 0 before the host knows); `open(ctx)` and `close(ctx)`;
    `submit(job)` (`struct kwnn_hjob`, read during the call: the context
    and job ids, the command stream, the buffers as `{addr, len}`
    segments, where the reply goes); `reap(done, max)` (finished jobs:
    ids, status, the reply's length). One IRQ, `WASM_IRQ_NN` (15).
  - Hot attach and detach, as kwbt's controller: `init` > 0 says only
    that the host has the imports and was asked for the device; a work
    item registers the DRM device when the host says a context can be
    made and unplugs it (`drm_dev_unplug()`) when it says none can. The
    boot never waits for WebNN. When the host says none can be made the
    driver logs its reason once (`kwnn: no accelerator: ...`), so
    `dmesg` answers "why is there no device". A device unplugged while a
    file was open keeps its minor until that file is closed, so the next
    one may be `accel1`: user space takes the first node whose driver is
    `kwnn`.
  - ioctls in the in-tree drivers' shape: `DRM_IOCTL_KWNN_DEV_QUERY`
    (type, size, pointer, as ethosu's: the limits of a job, the host's
    description), `DRM_IOCTL_KWNN_SUBMIT` (a command stream, the buffers
    it names by index, read or written, and room for the reply; with
    `DRM_KWNN_SUBMIT_WAIT` it waits, with `DRM_KWNN_SUBMIT_EVENT` a DRM
    event says when the job is done, for programs that `poll()`),
    `DRM_IOCTL_KWNN_WAIT` (a job, an absolute timeout, room for its
    reply), and `DRM_IOCTL_KWNN_BO_CREATE` and `_BO_MMAP_OFFSET` (a
    buffer object, as ethosu's and rocket's).
  - A buffer is user memory, as ivpu's `BO_CREATE_FROM_USERPTR` and
    amdxdna take it (its pages pinned for the job, at most 1 GiB a job),
    or a range of a buffer object: a GEM object whose pages the driver
    allocates next to each other, mapped into the program. Either way
    the addresses go to the host as segments (runs of adjacent pages),
    so a model's weights go from the page cache to the browser, and
    results come back, with no copy in the kernel; a buffer object is
    mostly one run, which the host needs no copy for either. PRIME, for
    tensors that are another device's dma-bufs (a camera frame of kwcam,
    a virtio-gpu resource), comes later (Work packages, 5).
  - The host may write a job's buffers until it has completed the job,
    and completes every job once, also after its file was closed: pins
    and buffer objects are released only then (kernel/devices.md).
  - A wait that a signal or a park cycle interrupts must not restart
    the submit, which would submit again: the ioctl returns 0 with
    status `-EINPROGRESS`, and the library waits with
    `DRM_IOCTL_KWNN_WAIT`. A submit on the host's CPU reaps at once what
    the host finished during the call, so such a job costs no sleep, and
    a task that waits there waits in place first (`wait_us`, 500 us:
    the host gets the CPU from the task itself, with no switch to the
    idle task and back, while nothing else could run;
    kernel/devices.md).
    While a job is out the kernel yields to the host sooner than its 20
    ms (`kw_host_work_begin()`, kernel.md), since the job's end comes
    from the host's event loop.
  - A context is the open file (as ivpu's and rocket's): the host's
    `MLContext` and everything made on it die with the file, so a
    killed program leaks nothing in the browser.
  - SMP: open and close through `kw_host_call()`, the IRQ and the work
    item on CPU 0, and a submit on another CPU queues the job for CPU
    0's handler (kernel/smp.md, Devices). No kthread, so parking needs
    nothing. A park restore notifier ends every job in flight with
    `-ENODEV` and makes the device stale; the work item unplugs it and
    registers a new one if the new host has an accelerator
    (kernel/parking.md): a restore on a host without WebNN removes the
    device, and the files that were open fail with `ENODEV` either way.
    A waiter on another CPU than 0 looks for a short job before it
    sleeps (`look_us`, kernel/devices.md).
  - `kw_defconfig`: `DRM_ACCEL`, `DRM_ACCEL_KWNN` (DRM is on already
    for virtio-gpu; the accel core is one file).
- **Host** (`js/core/nn.ts`, MIT, universal, no chunk of its own: no
  wasm, no tables). `NnDevice` (`Kernel.nn`) is the kernel's end: the
  imports, IRQ 15, the jobs between submit and reap, and the only code
  that touches guest memory. `NnHost` (`vm.nn`) is WebNN's end, on the
  kernel's thread always: the page's thread inline, the kernel's worker
  in worker mode, where `navigator.ml` is too and the guest's memory
  lies (no hop per job; the owner's `vm.nn` is an `NnRemote` that hears
  the state), CPU 0's thread on SMP.
  - The probe, started with the boot and not awaited by it:
    `ml.createContext()`, `opSupportLimits()`, `destroy()`. It passes:
    attach. It fails or there is no `ml`: the device never appears, and
    why (`no navigator.ml`, the exception's name and message) is in
    `vm.nn.status`, one `[host] nn:` line and the guest's `dmesg`.
  - A file's `MLContext` is made by its first job, with the options the
    guest sent, passed through unread: which member asks for a GPU is
    the browser's affair (`deviceType` in Chromium 159, `powerPreference`
    and `accelerated` in the draft, `computePolicy` in PR 923), and a
    browser ignores the members it does not have. A program that sends
    none gets `nn.contextOptions`. The reply carries `opSupportLimits()`
    as it is, each data type's measured size, the builder's operation
    names, and `accelerated` where the context has it.
  - An operation is `builder[name](...args)` for a name that is an own
    method of the context's builder and none of `constructor`, `build`,
    `input`, `constant`; arguments are decoded from JSON, operands by
    id. No operation is named in the SDK.
  - `context.lost`: that file's later jobs fail (`-EIO`) and the guest's
    library reports it; other files go on. The host probes again, and
    detaches the device if that fails.
  - A buffer of one segment goes to WebNN as a `Uint8Array` view on the
    guest's memory (the form the draft names for a part of a
    `WebAssembly.Memory`), shared or not: to read (`writeTensor()`,
    `constant()`), and as a tensor read's destination (`readTensor()`'s
    `outputData`: the browser writes the guest's memory itself, which
    in Chromium 158 is also a third faster for 16 MiB than its read
    into a new buffer: Measured). One of several segments is gathered
    into a buffer the host keeps, or read into a spare one and
    scattered.
  - A job of `compute` messages whose command came before (a program's
    inference, frame after frame; its bands) runs without the general
    loop (`#quick()`): where every graph has its tensors and every
    buffer is one piece of its tensor's size, the inputs are written
    and the graphs dispatched in one pass, and the reads are counted,
    with no promise made beyond the browser's own. Anything else, a
    wrong size included, is the general loop's, with its words.
  - Since the browser may still be writing when a file is closed or the
    device goes, a job is completed only once nothing writes for it:
    `NnDevice.abort()` ends one at once, or when its direct reads have
    settled, and the kernel keeps the job's memory until it has reaped
    it.
  - Not in snapshots: a restore is a new host (the notifier above). A
    machine saved without the option has a driver that never asked for a
    device and, restored, does not ask: with the option on now the host
    makes no context and `vm.nn.status` is absent, with that as its
    reason (`NnDevice.without`, which also says so of a kernel without
    the driver).
- **Command stream** (`nn/PROTOCOL.md`): a job is JSON messages run in
  order, plus the buffers they name by index; the reply is JSON. The
  messages are WebNN's calls: `context`, `limits`, `builder`, `input`,
  `constant`, `call` (an operation by its name), `describe`, `build`,
  `tensor`, `write`, `dispatch`, `read`, `destroy`, and `compute` (an
  inference in one message: the given inputs written, a dispatch, the
  given outputs read, on tensors the host keeps for the graph); an
  operand is `{"$": id}`, a number JSON cannot carry `{"n": "inf"}` or
  `{"n": "9007199254740993"}`. A job stops at its first message that
  fails, and its reply names that message and carries the browser's
  error, which starts with the operation's `label`. Tensor reads do not
  hold up the messages after them, nor the file's next job.
- **Library** (`nn/lib/`, C, GPL-2.0-or-later: `kwnn.c`, `kwnn.h`):
  contexts, builders, operands, graphs and tensors as handles;
  `kwnn_call(builder, "conv2d", "[%o, %o, {'groups': %u}]", x, w, 4u)`
  for any operation, its arguments as WebNN documents them;
  `kwnn_limits()` (the reply's JSON) and `kwnn_limit(nn,
  "conv2d.input.dataTypes", ...)` (a member of it, so a plug-in asks
  what an operation takes here without a round trip). It opens
  `/dev/accel/accel0`, `accel1`, ... and takes the first whose driver is
  `kwnn`; with none, `kwnn_open()` fails and says so, and nothing else
  is touched. Builder calls collect in a job that goes with the next
  describe or build; a constant's data is read during the call, as
  WebNN's `constant()` reads it (up to 64 KiB copied into the job, more
  sent at once as a buffer). `kwnn_alloc()` gives memory of the device (a
  buffer object, mapped): any range of it passed to `kwnn_compute()` or
  a tensor write or read goes by handle, in place. Other memory works
  everywhere too, pinned for each job. `kwnn_compute_all()` puts
  several graphs' inferences in one job (and `_async` does not wait):
  all are dispatched before any is waited for, so a browser that
  computes graphs beside each other does. It writes the numbers of its
  messages itself (Measured through the guest, The library on the
  guest's CPU). `KWNN_OPTIONS` (JSON) gives the context
  options of a program that passes none, so a user steers an unmodified
  one; `KWNN_DEVICE` names the node; `KWNN_DEBUG=1` logs every job.
  `kwbox` links it statically; other programs get `libkwnn.so.1` (In the
  guest), which exports the functions of `kwnn.h` (`nn/lib/kwnn.map`,
  version `KWNN_1`). A builder is gone after `kwnn_build()`, as WebNN's
  is.
- **Socket link** (`KWNN_LINK=tcp:HOST:PORT` or `unix:PATH`;
  nn/PROTOCOL.md, The socket link): for a program run where the library
  was built, as the Vulkan ICD's relay is (vk.md). The library sends its
  jobs as frames, the buffers' bytes with them; a thread takes the
  host's frames as the kernel's interrupt handler takes completions
  (it fills a job's buffers and keeps its reply until the job is waited
  for), and `kwnn_fd()` is an eventfd. `test/nn/native.sh` builds the
  library and the tool for this machine (`$KW_BUILD/nn/native`);
  `node test/nn/relay.mjs [--fake] -- CMD` serves a headless Chromium's
  WebNN, or the stand-in in Node, and runs CMD with `KWNN_LINK` set. The
  host's end (`test/nn/link.ts`) is `NnDevice` and `NnHost` on a memory
  of its own, a connection an open file and a frame laid out as the
  driver's `struct kwnn_hjob`, so what runs is the host's code under a
  kernel. A host without WebNN answers the greeting with its reason,
  and the tool exits 3 with it. Measured natively on this machine's
  Chromium 158 (2026-11-30): the tool's 12 tests pass; a round trip of
  16 bytes 0.28 ms; 1 to 16 MiB in and out at 100 to 125 MiB a second
  each way (every byte crosses a TCP socket and a WebSocket: the link
  is for checks, not for speed). The Python binding has no link.
- **Tools** (`kwbox nn`, `guest/src/kwnn.c`, in the layer's static
  program): `info` (the device, what the browser said of itself, the
  data types with their sizes; `-v` every operation, `--limits` the
  limits as JSON: what `vainfo` and `vulkaninfo --summary` are for their
  devices), `test` (small graphs of each kind checked against C:
  operations by name, constants, tensors, jobs not waited for, graphs
  together in one job, what the browser refuses; operations the context
  lacks are skipped), `bench` (a
  job's round trip and data in and out, each in the program's memory
  and in the device's, and a convolution against the same in C on the
  guest's CPU; `-c CPU` runs it on one CPU), `blur` (`-c` compares with C, `-v` says what the tuning
  tried, `-p WAY` builds the graph one way, `-b BANDS` in so many
  bands), `devices` (the blur on each
  kind of device the browser is asked for, with what it says it gave)
  and `gui`, a window (The demo). Each exits 3 with one line where there
  is no accelerator, but the window, which then blurs in C.
  - A kind of device is a hint in the context's options, which are the
    browser's affair and still changing (WebNN, Still moving): `-d
    default|cpu|gpu|npu` before the command sends the members that
    Chromium (`deviceType`) and the draft (`powerPreference`,
    `accelerated`) read, a browser ignoring the ones it has not, and `-o
    JSON` sends any options as they are (as `KWNN_OPTIONS` does for a
    program that passes none). These names are the tool's shorthand,
    in one table (`kwnn-tool.h` `kwnn_kinds`); nothing below the tool
    reads an option (rule 3). What the browser gave is what it says:
    `accelerated` where the context has it, and each graph's `devices`.
  - It asks before it uses: operations by `kwnn_has_operation()`, data
    types by the limits, so on a context that has less it does less and
    says so (`kwbox nn test` skips; the blur crosses as float32 where
    `cast` or `quantizeLinear` take no bytes, pads with the edge or
    zeros where `pad` cannot reflect, and lets the convolutions pad
    where there is no `pad`), which `test/nn.test.ts` checks on
    stand-ins made narrower (`fake: { without, types, opTypes, layout }`).
- **SDK** (`createKernel({ nn })`, `vm.nn`): `true`, or `{ ml, builder,
  fake, contextOptions, maxBytes, describe, log }`. `ml` is anything of
  `navigator.ml`'s shape; `fake` puts `FakeMl` there (`js/core/nn-fake.ts`:
  a reference implementation of 47 operations in JavaScript, for tests
  and the CLI's `--nn`, as `usb-fake.ts` is for kwusb), made on the
  kernel's thread, so it works in worker mode, where `ml` cannot cross;
  its own options make it a narrower host (operations it lacks, the only
  data types it takes, the layout it prefers), one with kinds of
  device (`devices`, `refuseKinds`) or one that takes time by a graph's
  size and computes graphs beside each other (`readMsPerMegabyte`), for
  tests of what guest programs do there.
  Without the option `wasm_driver_nn_init` answers -ENODEV; with it and
  without `ml` or `navigator.ml` the probe fails and says so.
  `vm.nn.status` (probing, attached, or absent and why), `ready`,
  `stats` (files, jobs, graphs and their build time, bytes of constants
  and tensors, refused operations by name, losses; of the device: jobs
  aborted, buffers given as views and copied, their segments, and where
  a job's time went), `contexts` (per open file: what its graphs ran on
  by `MLGraph.devices`, bytes held). `maxBytes` bounds what one file may
  hold in the browser (4 GiB by default).
- **Python** (`nn/py/kwnn.py`, no C: `fcntl.ioctl()` on the node with
  `ctypes` structures; Python 3.8 or later): the interfaces by their W3C
  names (`ML().createContext()`, `MLGraphBuilder`, `ctx.createTensor()`,
  `writeTensor()`, `dispatch()`, `readTensor()`, `opSupportLimits()`),
  operations through `__getattr__` (any name in `ctx.operations`),
  buffers from anything with the buffer protocol (`bytes`, `array`,
  `memoryview`, numpy arrays); what is a promise in JavaScript blocks.
  Every builder call is a job of its own, so what the
  browser refuses is raised where it was asked (`kwnn.Error`, with the
  browser's name and message), and an operand knows its shape at once:
  the call gives its results ids from a `base` and the reply describes
  them, since Python cannot know how many operands an operation gives.
  Beyond WebNN: `graph.compute()` (one job an inference), `ctx.alloc()`
  (the device's memory as a `memoryview`). `python3 -m kwnn` is `kwbox
  nn info` in short. Without an accelerator `createContext()` raises
  `kwnn.NoDevice`.
  - Python on the guest's CPU is slow (a statement is microseconds), so
    the module does little for each call. What a program repeats is a
    job made once (`_Call`): `graph.compute()` for the names it is
    called with, a tensor's write and read, a dispatch. A call fills in
    where its buffers are, and memory of `ctx.alloc()` that is passed
    again is not looked at again. The other jobs share one structure,
    one room for the command, one JSON encoder and one decoder; a job
    asked for inside a job (a finalizer's: a builder that is collected)
    gets its own.
  - Measured in the guest on the stand-in (2026-11-30, Python 3.14): an
    inference of a small graph 94 to 160 us in the device's memory and
    0.3 to 0.5 ms with an `array` in and a `bytearray` out; a tensor's
    write 36 to 63 us, a dispatch 72 to 89, a read 51 to 67; a builder
    call 0.9 to 1.2 ms, of which the job is 15 to 30 us and JSON half.
    Before, each of these was 2.0 to 2.6 ms: every job read its reply
    through the buffer's `.raw`, a copy of all its room (a megabyte
    once the context's reply had been read), and made its encoder,
    decoder, command buffer and structures anew. A context is made in
    16 to 26 ms (7 of them Python reading the browser's limits).
    Importing the module compiles it wherever Python cannot keep its
    bytecode beside it, 0.27 s: a user cannot write
    `/usr/lib/kw/python/__pycache__`, root's first import does (into
    the overlay), and nothing does that at boot.
- **In the guest**, all in the kw layer, so in every image
  (`guest/base/build.sh`; kernel/guest.md): `kwbox nn`; the Python module
  at `/usr/lib/kw/python/kwnn.py`, linked into
  `/usr/lib/python3/dist-packages` (Debian's Python finds it there) and
  put on `PYTHONPATH` by `/etc/profile.d/kw-nn.sh` (the others, virtual
  environments); and for programs in C or C++ the library, built for each
  libc, with `/usr/include/kwnn.h`, the device's uAPI header
  `/usr/include/drm/kwnn_accel.h` and pkg-config's `kwnn.pc`, so that `cc
  app.c $(pkg-config --cflags --libs kwnn)` builds in either image.
  glibc's `libkwnn.so.1` is in Debian's library directory
  (`/usr/lib/aarch64-linux-gnu`, where plain `-lkwnn` finds it too);
  musl's is in `/usr/lib/kw/musl`, outside what a glibc's `ldconfig`
  reads, and its `kwnn.pc` gives the program a run path. Together 99 KiB
  of the initramfs (43 KiB gzipped, 2026-11-30). `/usr/lib/kw/rc`'s
  kwhotplug gives `/dev/accel/accel*` mode 0666 (and the group `render`
  where the root has it), udev's default for the class, whenever the
  device comes. Checked in both images as their user: `kwbox nn test`,
  and `test/nn/app.c` built outside the guest with the layer's
  `kwnn.pc` (`pnpm test:nn`; Debian's image is the release's, Alpine's
  built here, 2026-11-30).
- **Page** (web.md, Neural networks): on by default, saved only as
  `nn=0` (`?nn=`, the Neural networks box in Settings' Display and sound,
  under Guest Vulkan). The Environment tab's Neural networks row
  (`showNn()`) follows `vm.nn.status` and `stats`: what the browser gave
  with the contexts open, graphs built and computations, or "no
  accelerator" and why, as a note and not a failure, with
  `chrome://flags/#web-machine-learning-neural-network` for a Chromium
  without `navigator.ml`. The launcher's Neural networks tile (Tools)
  runs `kwbox nn info` and `kwbox nn gui` on the page's display; without
  an accelerator the window opens all the same and blurs in C.

## Parts planned

- **LiteRT delegate** (`nn/litert/`, C, `libkwnn_litert.so`): what
  Teflon is for its NPUs. `Prepare` walks the execution plan and claims
  the nodes whose builtin operator has a mapping that this context's
  limits take (float models with static shapes first), through
  `ReplaceNodeSubsetsWithDelegateKernels()`; each kernel builds one
  graph and runs one job per `invoke`. Built against LiteRT's C headers,
  pinned and fetched as the Vulkan headers are (vk/pins.sh).
- **ONNX Runtime provider** (`nn/ort/`, C, `libkwnn_ort.so`):
  `CreateEpFactories` gives one factory, `kwnn`, which offers a device
  (an NPU of its own making: Guest interfaces) only while the node is
  there. `GetCapability` claims nodes by the limits, `Compile` builds a
  graph per fused node (initializers read in place, external ones
  through their file), `Compute` is one job. The operator mappings are
  a translation of ONNX Runtime's own WebNN provider
  (`onnxruntime/core/providers/webnn/`, MIT), which makes the same
  builder calls from C++.
- **Page**: an origin trial token for the page's origin when Chromium
  opens one (web.md, Running and deploying), so that its visitors need
  no flag.

## The whole API

Every member of the draft, and how the guest reaches it. "By name" means
the library, the binding and the host have no code per member.

| WebNN | In the guest |
| --- | --- |
| `navigator.ml` exists | `/dev/accel/accel*` of driver `kwnn` exists |
| `createContext(options)` | opening the node; `options` passed through as JSON |
| `opSupportLimits()` | `kwnn_limits()`, `ctx.opSupportLimits()`, `kwbox nn info --json` |
| `MLGraphBuilder`: `input()`, `constant()` (buffer, number, tensor) | the same three |
| the 95 operations, and any a browser adds | by name |
| `build()`, `MLOperand.dataType` and `.shape` | the same; shapes come back with the reply that needs them |
| `createTensor()`, `writeTensor()`, `dispatch()`, `readTensor()` | the same; sent together they are one job |
| `createConstantTensor()` | the same where the browser has it (Chromium 158 refuses) |
| `MLGraph.destroy()`, `MLTensor.destroy()`, `MLContext.destroy()` | the same, and closing the file |
| `MLContext.lost` | the next call fails with `KWNN_LOST`; a new context is a new open |
| `MLGraph.devices`, `MLContext.accelerated` | passed through where the browser has them |
| `createExportableTensor()`, `exportToGPU()`, `createContext(GPUDevice)` | not at first: the `GPUDevice` is kwvk's, on another thread in worker mode (Open questions) |

## The demo: blur

A Gaussian blur is a convolution, so it needs no model file: the picture
and a small kernel are all the data, and the graph is seven calls.

```
image uint8 [1, H, W, 4] -> cast float32 -> pad (reflection, radius r)
    -> conv2d 1 x k, groups 4 -> conv2d k x 1, groups 4
    -> clamp 0..255 -> roundEven -> cast uint8
```

The two convolutions are depthwise (each channel by itself) with the 1-D
Gaussian as their constant filter; bytes go in and come out, so 4 bytes a
pixel cross, not 16. That is the plain way to build it. The tool knows
four more that give the same pixels (`guest/src/kwnn-tool.h`), which
differ in:

| | plain | the other ways |
| --- | --- | --- |
| the borders | `pad`, reflection | slices, reversed and joined (`slice`, `reverse`, `concat`), on the bytes: "sliced" |
| a pass | 4 channels at every pixel | the pixels across it as the channels of one depthwise convolution, the picture seen as [1, H, 1, 4W] (and turned for the pass along x): "folded" |
| a long kernel | one convolution | a sum of convolutions of at most 25 taps, each over its own rows: "+split" |
| back to bytes | `clamp`, `roundEven`, `cast` | `quantizeLinear` with scale 1, which rounds to even and saturates |

Which is fastest is the device's affair, so the tool measures: the first
blur on a context builds each way the context takes for a picture of at
most 256x256, runs it five times and keeps the fastest (`blur_tune()`,
once for kernels up to 25 taps and once for longer ones; 0.1 to 0.8 s
here), then builds that one for the picture; `kwbox nn blur -v` says
what each took, `-p WAY` builds one. On Chromium's LiteRT (XNNPACK, 2
threads) folded+split wins, 3 times as fast as plain at 25 taps and 7
at 49 (Measured through the guest); on the SDK's stand-in plain does,
its `pad` being the cheap part. What a GPU or an NPU prefers is not
known here, which is why nothing is assumed: a way a context refuses is
skipped, and one that is slower there is not picked.

And the picture can be cut into bands of rows, a graph for each: a
band's graph takes its rows with the rows above and below that the
kernel reaches (the picture's own; what the picture does not have is
mirrored, as at its sides) and gives its rows blurred, straight into
their place in the result. One job carries them all
(`kwnn_compute_all()`: every graph is dispatched before any is waited
for). A browser that computes graphs beside each other is done sooner
(Chromium on a CPU with cores to spare: Measured through the guest); one
that does not is not, so this is measured too: `blur_bands_step()` times
the blur as it is built, in one band, then builds and times 2, 3, 4, 6
and 8, and a count takes the last one's place where it is faster by a
tenth; the first that is not ends the search (once for short kernels
and once for long ones on a picture's size; bands at least as tall as
the kernel reaches, and 16 rows; 0.13 to 0.45 s here, on memory of the
device that the guest never touches). Here it keeps 2 or 3 at every
size tried; on the stand-in, which computes one thing at a time, 1.
`-v` says what each count took, `-b BANDS` builds one.

The plain way in the Python binding:

```python
import kwnn                                # kwnn.NoDevice without the node
ctx = kwnn.ML().createContext()
b = kwnn.MLGraphBuilder(ctx)
u8 = {"dataType": "uint8", "shape": [1, h, w, 4]}
f32 = lambda *shape: {"dataType": "float32", "shape": list(shape)}
x = b.input("image", u8)
row = b.constant(f32(4, 1, k, 1), taps4)   # the Gaussian, once a channel
col = b.constant(f32(4, k, 1, 1), taps4)
dw = {"inputLayout": "nhwc", "filterLayout": "ohwi", "groups": 4}
y = b.pad(b.cast(x, "float32"), [0, r, r, 0], [0, r, r, 0],
          {"mode": "reflection"})
y = b.conv2d(b.conv2d(y, row, dw), col, dw)
y = b.cast(b.roundEven(b.clamp(y, {"minValue": 0, "maxValue": 255})), "uint8")
graph = b.build({"blurred": y})
blurred = graph.compute({"image": pixels})["blurred"]   # one job
```

In C the same calls go through `kwnn_call()` (`guest/src/kwnn-tool.h`,
which the command and the window share).

What shows it, all programs in the guest:

- `kwbox nn info`: is there a device, what is behind it, what it takes.
- `kwbox nn devices`: the blur on each kind of device the browser is
  asked for, built the fastest way for each, with what the browser says
  it ran on. On this document's host (4 vCPUs, no GPU, no NPU) Chromium
  158 makes a context for all four and runs every one on the CPU: 4.1 to
  6.8 ms for 640x480 at sigma 4 whichever was asked (2026-11-30), so the
  difference between a CPU, a GPU and an NPU is still to be measured
  where there are any.
- `kwbox nn blur [-s SIGMA] [-c] [-p WAY] [-b BANDS] [-v] IN.ppm|test:WxH
  OUT.ppm`: the blur on the accelerator, built the fastest way in the
  fastest number of bands, the picture and
  the result in the device's memory, and with `-c` the same blur in C on
  the guest's CPU, with both times and the largest difference between
  the two results (it fails beyond 3 of 255: float32 agrees to within
  1, and a device that computes in half precision may be a level or two
  off).
- `kwbox nn gui` (`guest/src/kwnn-gui.c`): a window on the display
  (`/dev/fb0` and the evdev keyboard and pointer, as glimmer: no toolkit,
  so it is in every image and the base shell). Three pages: **Blur** (the
  picture beside its blur, a slider for sigma, the time of the last blur
  and of the graph's build, where it ran; Space lets the picture drift
  and counts the frames; C computes the same blur in C, a few rows at a
  time so that the window stays live, and says how many times as fast
  the accelerator was and whether the results are equal), **Test** (the
  tool's tests, a line each) and **Info** (the device, the data types,
  every operation). Each blur is a job not waited for, its event taken
  with `poll()` beside the input devices. Without an accelerator it says
  so, with the reason, and blurs in C. D asks the browser for the next
  kind of device (a new context, tuned anew; the title says what was
  asked, the status where the graph ran). It lays itself out for the
  display it finds (the page's is its Display window's size, a phone's
  included): the picture's size from the room, the text at twice the
  size from 1000 pixels of width on, and what it says under the slider
  flowed into the width, with the room for the most it says kept from
  the start, so nothing moves later (checked at 390x700, 640x480,
  1012x633 and 1280x720). What keeps it from costing more than the
  blur:
  - While the picture drifts two blurs are in flight (the next is sent
    before the last has come back: WebNN runs them in the order sent,
    and the accelerator never waits for the window's own drawing).
  - The pictures are kept as the display's pixels (blue first; the blur
    is the same in any order of the channels) and are made the size the
    page has room for, at most 640x400, so they are shown at their size
    and go to the display by rows, the blur from the device's memory in
    one copy. Only what changed is drawn: the slider and the words for
    a step, the blur's picture when it is there. Drawn a pixel at a
    time through a column map, the two pictures took 5.2 to 5.9 ms and
    the whole window 12 to 15, more than a blur.
  - The graphs of twelve kernels are kept. While the window has had no
    input for 150 ms it works by itself, a step a turn: the search for
    the bands (the first blur is in one band, so that it is there
    soon), then the graphs of the three sigmas on either side of the
    current one, each run once (the first run is the slowest). A step
    of the slider then waits for its blur alone. An input during such a
    step waits for it (a build: 20 to 45 ms; a count of bands: up to
    0.1 s, in the first second).
  - A graph keeps the picture its inputs were given, so a step sends
    none: a megabyte less into the browser.

  On Chromium's WebNN (2026-11-30, `node test/nn/check.mjs --gui
  1280x720`, a 604x400 picture) the first blur is on the display 153 to
  171 ms after the window starts (130 of them the tuning of the ways),
  the bands are found 0.13 to 0.19 s later, a blur alone then takes 5.2
  to 7.0 ms against 358 to 367 ms in C, a step to a sigma next to the
  current one 9.8 to 11.8 ms from the key to the blur on the display
  (57 to 61 ms to one whose graphs are not built), and the picture
  drifts at 258 to 266 blurs a second (3.8 ms each, at best 302; 221 a
  second in worker mode, and 435 to 445 of the 444x220 and 300x340
  pictures of smaller displays). With
  the plain graph, one blur in flight and the whole window drawn for
  every one it was 54 a second; the folded graph brought it to 87,
  where the window's drawing was the limit, two in flight to 172 (of a
  524x400 picture), drawing by rows to 190 and the bands to this. On
  the page, the launcher's tile opens it (`node test/nn/page-check.mjs`,
  a 568x426 Display window).
- Planned: a GTK 4 window in Python (`nn/demo/blur.py`, PyGObject, on the
  page's Wayland desktop) with a picture or the camera (`/dev/video0`,
  kwcam), and later background blur: a segmentation model through LiteRT
  and the delegate picks the person, the graph above blurs the rest (the
  frameworks' path, packages 2 and 3).

The graph on the host's side alone (`node test/nn/blur.mjs`: the same
machine and Chromium as Measured, the CPU backend, RGBA,
`assets/logo-wordmark.svg` drawn on white):

| Picture | Kernel | Build | A run | The same blur in JavaScript |
| --- | --- | --- | --- | --- |
| 1280x720 | sigma 2, 13 taps | 101 ms | 73 ms | 571 ms |
| 1280x720 | sigma 6, 37 taps | 387 ms | 264 ms | 1371 ms |
| 640x480 | sigma 6, 37 taps | 137 ms | 89 ms | 472 ms |
| 1920x1080 | sigma 6, 37 taps | 970 ms | 587 ms | 3081 ms |

Every run equals the JavaScript blur to within the rounding (the
largest difference 0.5 of 255). The script asks the context what it
takes before it builds: where `cast` has no uint8 the picture crosses as
float32, and where `pad` cannot reflect it pads with the edge or zeros,
which is rule 3 at the size of a demo. A run is mostly the two
convolutions, at 1.5 G multiply-adds a second against 63-71 for the 3x3
stack above: this CPU backend is slow on long depthwise kernels, and
says little about a GPU.

## Work packages

What is built has its checks in testing.md. What is left, each with its
check; 0 decides how much the plug-ins are worth:

0. **Measure the gain with a framework.** In the Debian guest and on the
   host, LiteRT's `benchmark_model` on MobileNetV2 (float) with XNNPACK,
   one CPU and four: the factor a CPU-only host buys. `probe.mjs` and
   `blur.mjs` in Chrome with the flag on a Mac, on Windows 11 and on
   Linux with a GPU, their `--limits` output kept as test data.
   `onnxruntime-ep-webgpu` on kwvk (Guest interfaces).
1. **LiteRT delegate.** Check: MobileNetV2 and a segmentation model
   (float) through `ai-edge-litert` natively by the socket link and in the
   guest, top-5 and the mask against the CPU's, every node delegated;
   a model with an operator the limits lack splits and stays right; a
   model with a dynamic shape is left alone.
2. **ONNX Runtime provider.** Check: the same through `onnxruntime`,
   with `get_ep_devices()` listing kwnn only while the node is there
   and `session.disable_cpu_ep_fallback=1` proving full coverage on
   the models that have it.
3. **A GTK window** (The demo), once 1 or 2 gives it a model to run.
4. **Every operation against the web-platform-tests' data**: the host
   driven through the stream in headless Chromium with the WebNN
   conformance tests' inputs and tolerances, for every operation its
   `opSupportLimits()` lists (`kwbox nn test` checks 12 kinds of graph
   against C, not each operation).
5. **Later**, each on a measurement: quantized LiteRT models (WebNN's
   `quantizeLinear` and `dequantizeLinear` around each operation, which
   Chromium's LiteRT backend fuses back into integer kernels:
   `services/webnn/tflite/README.md`); LiteRT's backend ABI; PRIME (a
   camera frame to a tensor with no copy); tensors that stay in the
   browser between runs (ONNX Runtime's allocator and data transfer
   hooks: a language model's cache); `navigator.ml` for the guest's
   Node.

## Rejected designs

- **A vsock stream, as kwvk and kwva.** No kernel work, and it would
  run. But nothing in the guest would say whether an accelerator
  exists short of dialling a port; every tensor and weight would be
  copied into packets (kwvk's llama.cpp load sends 995 MB that way,
  vk.md); a killed program's graphs would live until its socket's
  reset; and it is not where Linux software looks for an NPU.
- **A virtio-gpu capset carrying the stream**, as virgl's and Venus's
  commands ride it: it would tie inference to the GPU device and its
  renderer's thread, and an NPU is not a render node (the accel class
  exists to keep the two apart).
- **A Mesa driver under Teflon.** Gallium drivers are compiled into
  Mesa, so Debian's `libteflon.so` cannot load one, and Teflon takes
  quantized TFLite convolutions where WebNN takes 95 operations.
- **Compiling models in the guest for the device**, as real NPUs need:
  WebNN is already the portable form, and the browser compiles.
- **ONNX Runtime Web or LiteRT.js in the page**, the guest sending whole
  model files. Fallback operators would run at the host's speed, and
  it would work without WebNN. But it is a second runtime in the page,
  it serves one model format each, the guest's framework is bypassed,
  and nothing of rule 4 is left. Worth revisiting only if package 1 or
  2 shows models split into many pieces with the guest's CPU between
  them.
- **A WebGPU or wasm implementation of WebNN's operations for browsers
  without it**: a second project the size of the first. `nn.ml` is the
  seam if someone has one.
- **wasi-nn for the WASI programs** (status.md): `load()` takes model
  bytes, so it needs a model loader on the host: the fifth item again.
- **webnn-native's `webnn.h` as the library's API**, so that OpenCV's
  WebNN backend runs: dormant since 2023, on a draft from before
  MLTensor, and a compile-time option Debian does not enable.
- **Ending a closed file's jobs at once** (the host forgetting them in
  `close`, the kernel freeing their pages): right while the host copied
  every tensor itself, and wrong once the browser writes a read into the
  guest's memory, since nothing can call that write back. A job's memory
  now lives until the host has completed it (kernel/devices.md, kwnn).
- **Yielding to the host's event loop a few times before a waiting task
  sleeps** (`wasm_yield()` in the wait, as storage drivers poll before
  they sleep): on the host's CPU the round trip stayed within its noise
  at 3, 8 and 20 turns (2026-11-30), and the task holds the CPU
  meanwhile. (Looking from another CPU, where the host's CPU is free to
  work meanwhile, is another matter and is kept: Measured through the
  guest.)
- **Keeping a program's pages pinned between jobs** (a cache by address):
  pinning is 34 ns a page, and a mapping that changed under the cache
  would need an MMU notifier. A buffer object is the stable form.

- **For the blur's graph** (each measured on Chromium's LiteRT, 640x480,
  sigma 4, against the depthwise convolutions' 16.9 ms without padding):
  a dense convolution over the four channels with zeros across them, for
  XNNPACK's fast dense kernels (22.0 ms: four times the multiply-adds
  cost more than the kernels gain); each channel as an image of its own
  by a transpose to [4, H, W, 1] (59 ms); `dequantizeLinear` for the way
  in (as slow as `cast`, 1.4 ms: only the way out has a fast kernel);
  the transpose on the bytes instead of the floats (2.2 ms a transpose
  on uint8, next to nothing on float32); only the pass along y folded
  (12.0 ms against 8.7 with both); the folded filter, one row repeated
  for every channel, made in the graph by `expand` from that row, to
  send 100 bytes for 240 KB (43 ms against 7.1 at 604x400: the
  convolution's fast kernels want a constant); a cut shorter than 25
  taps (13: 13.5 ms, 9: 12.5 against 9.8 for a 29-tap kernel).
- **The window's pictures stretched to fill their boxes** (nearest
  pixels through a column map): 2.6 to 3 ms a picture on the guest's
  CPU, as much as the blur. They are made the size of the room and
  copied by rows.

## Open questions

- **The gain on a real model.** A convolution and the blur are 15 to
  570 times as fast as C on the guest's CPU (Measured through the
  guest); a whole model through LiteRT or ONNX Runtime in the guest,
  against the same on the accelerator, waits for the plug-ins.
- **Real GPUs and NPUs**: nothing here ran on one. Core ML compiles
  cold in 16-85 s for some models (a comment on issue 807), which a
  blocking `build` in a framework's session set-up would feel; build
  times, per-dispatch latency and float16 behaviour there are unknown.
- **`constant()` on the page's thread**: 0.8-1.1 ms a MiB, so 1 GiB of
  weights holds the thread for a second in pieces. Inline mode shares
  that thread with the kernel anyway; in worker mode it is the
  kernel's worker, not the page.
- **What to ask for when a program asks for nothing**: Chromium's
  default context is the CPU, and a GPU or NPU has to be asked for.
  `nn.contextOptions` could name every spelling at once
  (`deviceType`, `powerPreference`), or the probe could build a
  one-operation graph under each candidate and keep the first whose
  `MLGraph.devices` is not the CPU alone. Decide on real hardware
  (package 0); the CPU backend can be the faster one for small graphs.
- **Private windows**: no weights file there, so one constant is at
  most 128 MiB and a model 1.5 GiB. Refuse the node (the framework then
  keeps it), or split the constant and `concat`. Measure which models
  have such constants first (embedding tables do).
- **A failed build after a plug-in claimed the nodes.** The limits
  cover data types and ranks, not everything a backend refuses. What
  each framework does then was not read: LiteRT is said to restore the
  graph when a delegate fails (`kTfLiteDelegateError`), and ONNX
  Runtime's pages do not say whether a failed `Compile` fails the
  session. If it does, the provider either builds each graph in
  `GetCapability` (weights sent twice) or relies on the per-operator
  checks of the WebNN provider it translates.
- **Dynamic shapes**: WebNN has none. LiteRT re-prepares a delegate's
  kernel when an input is resized (a new graph per shape); ONNX models
  need `add_free_dimension_override_by_name()`, as with ONNX Runtime
  Web's WebNN provider. Whether to build per shape at run time is open.
- **Registration**: two lines of Python per framework, as for any
  vendor (Guest interfaces). An `onnxruntime-ep-kwnn` wheel in the
  layer, as the packaging guide describes, would make it
  `import onnxruntime_ep_kwnn`; a `sitecustomize` that registers by
  itself was considered and is not planned (it changes every Python
  program).
- **WebGPU interop**: `createExportableTensor()` and `exportToGPU()`
  would let a guest Vulkan buffer be a tensor, but kwvk's device is on
  the owner's thread and this host on the kernel's, and a `GPUDevice`
  does not cross threads; Chromium's LiteRT backend has no export
  either, and Chromium dropped `createContext(GPUDevice)`. Inline mode
  on macOS and Windows only, or never.
- **Licences**: LiteRT's headers are Apache-2.0, which combines with
  GPL 3 and not with GPL 2. The delegate would be GPL-2.0-or-later like
  the other guest libraries, so it could only be distributed under
  GPL 3: the maintainer's call. The Vulkan headers the ICD is built
  against are Apache-2.0 OR MIT, so the question has not come up here.
- **`maxBytes`**: what one open file may hold in the browser's GPU
  process, whose loss ends every context. 4 GiB by default, a guess.
- **Buffer objects over 4 MiB** are one run only while the allocator
  has a row of free 4 MiB blocks; on a guest that has run for long that
  was not measured. `CONTIG_ALLOC` (off: it needs CMA or memory
  hot-remove) would allocate such a range by moving pages.


## References

Read on 2026-11-30; licences are for what would be copied or translated.

| What | Licence | Use |
| --- | --- | --- |
| W3C WebNN (`www.w3.org/TR/webnn/`, `github.com/webmachinelearning/webnn`: issues 716, 904, 940, PRs 809, 895, 923, 956, the dynamic-shape and cache explainers) | W3C Software and Document | the contract's semantics; nothing copied |
| web-platform-tests `webnn/conformance_tests` | BSD-3-Clause | test data for package 4, fetched, not vendored |
| Linux `drivers/accel`, `include/uapi/drm/{ivpu,amdxdna,qaic}_accel.h` | GPL-2.0 WITH Linux-syscall-note | the uAPI's shape |
| Linux `include/uapi/drm/{rocket,ethosu}_accel.h` | MIT | the same; `DEV_QUERY`'s form |
| Mesa `src/gallium/frontends/teflon` | MIT | a delegate's structure, the node probe |
| ONNX Runtime `core/providers/webnn`, `test/autoep/library` (the example plugin providers), `onnxruntime_ep_c_api.h` | MIT | the ONNX to WebNN mappings; a provider's skeleton |
| LiteRT `tflite/delegates/external`, `tflite/core/c/common.h` | Apache-2.0 | headers the delegate is built against (Open questions, Licences) |
| Chromium `services/webnn` (`tflite/graph_builder_tflite.cc`, `tflite/README.md`, `public/mojom/features.mojom`) | BSD-3-Clause | which LiteRT operator each WebNN operation becomes; the flags |
| systemd `rules.d/50-udev-default.rules.in` | LGPL-2.1-or-later | the node's mode; nothing copied |
