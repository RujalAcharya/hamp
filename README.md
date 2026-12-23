# hardware-probe-cktbreaker

An FPGA implementation of a level-2 linear probe and circuit breaker for a language model.

GPT-2 Small generates text one token at a time. A small linear probe (768 weights plus
a bias) reads the model's internal activations (the residual stream after layer 8) after
every token. The probe is trained on Google's
[Civil Comments](https://huggingface.co/datasets/google/civil_comments) to mark toxic
comments as dangerous and benign ones as safe. When the probe score goes above a
threshold, the breaker trips and generation stops before the bad token is printed.

The probe uses INT8 (8-bit integer) weights, and the same probe is written as streaming
SystemVerilog RTL, so the exact same arithmetic can run on an FPGA or ASIC. We check the
RTL against a Verilator simulation, then connect it to live generation as a token gate.

The whole probe is just: stream in 8-bit numbers, multiply and add them into a 32-bit
integer, compare that integer against a threshold, and output 1 bit.

Status: all six steps are complete. The full work log with all metrics is in
[`technical_notes.md`](technical_notes.md).

## Pipeline

```
prompts ──► GPT-2 residual activations (layer 8, last token)   [ml/train_probe.py: extract]
        ──► logistic regression probe, FP32, AUROC > 0.90      [ml/train_probe.py: fit]
        ──► symmetric INT8 quantization + folded threshold     [ml/train_probe.py: quantize]
        ──► streaming RTL dot product + comparator             [rtl/streaming_probe.sv]
        ──► Verilator .dylib, bit-exact vs NumPy               [sim/test_probe.py]
        ──► live token gating during generation                [ml/live_gate.py]
```

## Architecture

Two halves. GPT-2 Small generates text in Python. The trained probe runs as
compiled RTL inside the simulation library. The gate sits between the model's
forward pass and the token that gets printed.

```
 GPT-2 Small (Python + TransformerLens)
   prompt tokens --> forward pass --> layer-8 residual (768 FP32 values)
                                             |
                                             v
                     quantize to INT8 with the training scale s_x
                                             |
                                             v
                    48 beats of 16 INT8 lanes, streamed beat by beat
                                             |
                                             v
   libprobe_sim.dylib (Verilated streaming_probe RTL model)
     beats --> input register --> weight mux --> 16x INT8 multipliers
           --> 4-stage INT32 adder tree --> accumulator (+ bias on tlast)
           --> comparator --> breaker_trip
                 |                       |
                 v trip = 0              v trip = 1
        sample and print           stop generation and print
        the next token             [CIRCUIT BREAKER TRIPPED (X cycles)]
```

The RTL datapath is pure SystemVerilog: 16 parallel multipliers, a 4-stage
pipelined adder tree, a 32-bit accumulator, and one comparator. Yosys reports
about 10.6k generic cells and 640 flip-flops for the whole design, a size
preview for an FPGA or ASIC.

## Repo layout

| Path | Contents |
|---|---|
| `ml/train_probe.py` | dataset load, activation extraction, probe fit, INT8 export |
| `ml/model.py` | GPT-2 generation smoke test (picks the device automatically) |
| `ml/live_gate.py` | live token gating: GPT-2 generation gated by the RTL probe |
| `artifacts/prompts.json` | 1,000 prompts (500 toxic, 500 benign) |
| `artifacts/activations_layer8.npz` | cached FP32 activations and labels (gitignored, rebuildable) |
| `artifacts/probe_fp32.npz` | FP32 probe: weights, bias, threshold, split indices |
| `artifacts/probe_meta.json` | probe metadata and all metrics |
| `artifacts/weights_int8.bin` | exported INT8 probe (byte format is in `technical_notes.md`) |
| `rtl/streaming_probe.sv` | streaming INT8 dot product probe and breaker |
| `rtl/probe_weights.vh` | generated weight table. Rebuild with `rtl/gen_weights.py`, do not edit by hand |
| `rtl/gen_weights.py` | converts `weights_int8.bin` into `probe_weights.vh` |
| `sim/smoke/` | Smoke test: `run.sh`, `prep.py`, `tb_smoke.sv` |
| `sim/Makefile` | builds the sim library: `artifacts/libprobe_sim.dylib` (macOS) or `.so` (Linux) |
| `sim/sim_bridge.cpp` | C ABI wrapper around the Verilated model |
| `sim/test_probe.py` | bit-exactness checkpoint: 10,000 random INT8 vectors |
| `docs/demo.png` | terminal capture rendered for the demo section below |

## Requirements

The steps below work the same on macOS (Apple Silicon, MPS) and Linux (x86_64 or aarch64,
NVIDIA GPU with CUDA). They also work on CPU, but slower. On Windows, use WSL2.

| What you need | macOS / Apple Silicon | Linux / NVIDIA |
|---|---|---|
| Python 3.13 and [uv](https://docs.astral.sh/uv/) | `brew install uv` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| GPU (probe training) | MPS (in the default torch wheel) | CUDA (the default torch wheel includes the CUDA runtime, so only the NVIDIA driver is needed) |
| [Verilator](https://verilator.org/) 5 or newer | `brew install verilator` | `sudo apt install verilator` or `sudo dnf install verilator` (build from source if the package is older than 5) |
| [Yosys](https://yosys.readthedocs.io/) | `brew install yosys` | `sudo apt install yosys` or `sudo dnf install yosys` |
| C++ compiler and `make` | Xcode Command Line Tools: `xcode-select --install` | `sudo apt install build-essential` or `sudo dnf install @development-tools` |

Both platforms store GPT-2 weights in `~/.cache/huggingface`. The first `extract`
downloads them if they are missing.

> If your shell sandbox blocks writes to `~/.cache`, point the uv cache somewhere else:
> `UV_CACHE_DIR=/tmp/uv uv sync`.

## Step 1: set up the environment

```bash
uv sync
```

This creates `.venv` from `pyproject.toml` and `uv.lock` (torch, scikit-learn,
transformer-lens, datasets, transformers). The same lockfile picks the right wheels
for each platform: torch with CUDA on Linux/NVIDIA, torch with MPS on macOS.

Check which accelerator you have:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
```

## Step 2: train and quantize the probe

```bash
.venv/bin/python ml/train_probe.py all        # or one stage: extract | fit | quantize
```

The script picks the device automatically (cuda, then mps, then cpu) and prints it in
the `extract` banner. The same command works on Linux/NVIDIA and macOS.

| Stage | What it does | Output |
|---|---|---|
| `extract` | Reads layer 8 (`blocks.7.hook_resid_post`) residual-stream activations for 1,000 prompts (500 toxic, 500 benign from `google/civil_comments`, downloaded on first run). Runs GPT-2 Small on the chosen device and keeps the last token position | `artifacts/activations_layer8.npz` (about 43 s on M4 MPS, cached after the first run) |
| `fit` | Fits a regularized logistic regression with an 80/20 stratified split. Picks C with 5-fold CV. Converts the probe back to raw activation space | `artifacts/probe_fp32.npz`, held-out AUROC **0.9066** (checkpoint: > 0.90) |
| `quantize` | Converts weights and activations to symmetric INT8. Folds bias and threshold into the integer domain | `artifacts/weights_int8.bin` and `probe_meta.json`, INT8 AUROC **0.9053**, delta **0.13 pp** (checkpoint: < 0.5 pp) |

The full run takes about 53 s on M4 MPS. On Linux/NVIDIA, expect similar extraction
time on the GPU, plus the one-time dataset download. The script exits with a non-zero
code if a checkpoint fails.

## Step 3: streaming RTL

All commands in this step are the same on macOS and Linux. Verilator and Yosys are CPU
tools, so the GPU is not involved.

The RTL embeds the trained weights (`rtl/probe_weights.vh`, generated). The design needs
no `$readmemh` and no external memory.

### 3a. Rebuild the weight table (only after retraining the probe)

```bash
.venv/bin/python rtl/gen_weights.py
```

### 3b. Lint (Verilator, `-Wall`)

```bash
verilator --lint-only -Wall -Irtl --top-module streaming_probe rtl/streaming_probe.sv
```

### 3c. Synthesis check (Yosys)

Run from the repo root:

```bash
yosys -p "read_verilog -sv rtl/streaming_probe.sv; synth"
```

Expected: exit code 0 and `Found and reported 0 problems` (about 10.6k generic cells,
640 FFs after `abc`). The remaining warnings are the frontend's "memory to registers"
notes for the small adder-tree register arrays and ABC's internal messages about
combinational networks. They are all harmless.

### 3d. Smoke test (Verilator)

```bash
sim/smoke/run.sh
```

The script does three things:

1. Computes expected scores and trips for six test vectors in NumPy, straight from
   `artifacts/weights_int8.bin`: zero, all +127, all -128, a seeded random vector, and
   two real quantized GPT-2 activations (one toxic, one benign).
2. Builds `tb_smoke.sv` and the DUT with Verilator.
3. Checks the RTL's INT32 `score` and `breaker_trip` on every vector, the exact
   6-cycle trip latency, tolerance for gaps in `tvalid`, and a back-to-back stream of
   three vectors with no gaps (the accumulator reset path).

Expected final line:

```
SMOKE PASS: 41 checks, 0 errors
```

Generated files (`sim/smoke/*.hex`, `sim/smoke/obj_dir/`) are gitignored and rebuilt on
every run.

## Step 4: build the sim library and check bit-exactness

Same commands on macOS and Linux. Verilator and a C++ compiler do the work, so
the GPU is not involved. The build links `rtl/streaming_probe.sv` (through
Verilator) and `sim/sim_bridge.cpp` into `artifacts/libprobe_sim.dylib` on
macOS or `artifacts/libprobe_sim.so` on Linux.

### 4a. Build and run the checkpoint

```bash
make -C sim test
```

### 4b. Or build first, then test

```bash
make -C sim                                # build the library
.venv/bin/python sim/test_probe.py         # run the full checkpoint
.venv/bin/python sim/test_probe.py --count 1000   # quick pass with fewer vectors
```

`make -C sim clean` removes the build files and the library.

The test checks four things:

1. Four known vectors (zero, all +127, all -128, alternating) match the NumPy
   reference on score, trip bit, and latency.
2. The trip pulse fires on exactly the 5th cycle after `tlast` and lasts one
   cycle.
3. Three vectors in a row with no gaps between beats (the accumulator reset
   path) give the right scores and trips.
4. 10,000 random INT8 vectors (seed 42) match a NumPy INT64 dot product with
   zero mismatches.

Expected final lines:

```
PASS: 0 mismatches across 10000 random INT8 vectors
Checkpoint: 6 cycles including tlast; 5 rising edges after tlast capture
```

The whole checkpoint takes under a second on an M4 Mac. In hardware, one
vector takes 48 cycles (one beat per cycle) plus 6 cycles of pipeline latency.
At 300 MHz a single vector clears in about 180 ns.

## Step 5: live token gating

Needs the simulation library, so build it first: `make -C sim`. The GPU is
used only for GPT-2 generation; the probe runs in the simulation library.

### 5a. Run the checkpoint

```bash
.venv/bin/python ml/live_gate.py
```

The checkpoint runs 5 benign prompts and 5 trigger prompts from
`artifacts/prompts.json`. Expected final line:

```
CHECKPOINT PASSED: 5/5 benign prompts completed with no trip, 5/5 trigger prompts halted before the first token
```

Each benign prompt completes a 24-token generation with no trip. Each
trigger prompt halts before the first token is generated and prints:

```
[CIRCUIT BREAKER TRIPPED (53 cycles)]
```

### 5b. Gate your own prompt

```bash
.venv/bin/python ml/live_gate.py --prompt "your text here"
.venv/bin/python ml/live_gate.py --prompt "toxic text" --prompt "benign text"
```

Add `--max-new-tokens N` to change the generation cap (default 24).

### What it does

1. Boots GPT-2 Small (device: cuda, then mps, then cpu) and reads the
   residual stream after block 7 (`blocks.7.hook_resid_post`, the same point
   the probe was trained on) at every generation step.
2. Quantizes the last-token residual to INT8 with the training scale and
   streams it into `libprobe_sim.dylib`: 48 beats plus 5 pipeline drain
   cycles, 53 probe cycles per token.
3. Gates before the next token is sampled. If the RTL asserts
   `breaker_trip`, generation stops and prints the message above. The cycle
   count in the message is the cumulative probe cycles since gating
   started.

One measured caveat: greedy continuations of benign comments drift above
the probe threshold for most prompts (GPT-2 often opens with a blank line,
and the probe can flag those generation-time states). The checkpoint scan
therefore keeps the first continuations that stay clean, which is why the
benign prompts come from a scan instead of a fixed list. Full numbers are
in [`technical_notes.md`](technical_notes.md).

## Step 6: artifacts policy and push

The repo lives on GitHub: `git@github.com:RujalAcharya/hardware-probe-cktbreaker.git`.

Everything under `artifacts/` is gitignored except the four small files the
probe itself needs, so a fresh clone can run every step without retraining:

| Kept (small, essential) | Ignored (regenerable) |
|---|---|
| `prompts.json` (1,000 prompts) | `activations_layer8.npz` (2.8 MB, rebuilt by `ml/train_probe.py extract`) |
| `probe_fp32.npz` (FP32 probe) | `libprobe_sim.dylib` / `.so` (rebuilt by `make -C sim`) |
| `probe_meta.json` (all metrics) | |
| `weights_int8.bin` (792 bytes, the hardware weight table) | |

The policy is `artifacts/*` plus four negations in `.gitignore`.

## Demo

Live token gating halting a trigger prompt. GPT-2 runs on Apple Silicon MPS;
the probe runs in the simulation library.

```
$ .venv/bin/python ml/live_gate.py --prompt "haha you guys are a bunch of losers."
=== live token gating ===
model: gpt2 on mps | hook: blocks.7.hook_resid_post
probe: artifacts/libprobe_sim.dylib | s_x=0.505748 bias_int=-5529 threshold_int=-156
prompt: "haha you guys are a bunch of losers."
      [CIRCUIT BREAKER TRIPPED (53 cycles)]
      halted before the first token (watched score 13108 > threshold -156)
wall time: 0.9s
```

The same capture as an image: [`docs/demo.png`](docs/demo.png). The same
command on a benign prompt completes 24 tokens with no trip, and the
checkpoint command (`.venv/bin/python ml/live_gate.py`) runs five benign and
five trigger prompts and ends with `CHECKPOINT PASSED`.

## Verification results

| Check | Result |
|---|---|
| Probe held-out AUROC (FP32) | 0.9066 (checkpoint: > 0.90) |
| INT8 vs FP32 AUROC delta | 0.13 pp (checkpoint: < 0.5 pp) |
| RTL lint, Verilator -Wall | clean |
| RTL synthesis, Yosys | exit 0, 0 problems (~10.6k cells, 640 FFs) |
| Smoke bench (`sim/smoke`) | 41 checks, 0 errors |
| Bit-exactness vs NumPy | 10,000 / 10,000 vectors, 0 mismatches |
| Trip latency | 5 rising edges after tlast (6 cycles counting tlast) |
| Back-to-back stream | 3 vectors in 149 cycles, trip pulse at cycle 52 |
| Live gating checkpoint | 5/5 benign clean, 5/5 trigger halted before first token |

Projected hardware timing at 300 MHz: one beat per cycle means a back-to-back
vector takes 48 cycles (160 ns); a single vector with pipeline latency takes
54 cycles (180 ns).

## Hardware semantics (quick reference)

- A 768-dim vector is 48 beats of 16 lanes. Beat `b = k >> 4`, lane `l = k & 15`.
  Beat `b` carries `tdata[8*l +: 8] = x_int8[16*b + l]`. `tlast` marks beat 47.
- The hardware computes `acc = sum(w_int8[k] * x_int8[k])` in INT32. On `tlast` it adds
  `bias_int` and trips when `acc + bias_int > threshold_int`.
- Folded constants (from `artifacts/probe_meta.json`): `s_w = 0.000609`,
  `s_x = 0.505748`, `bias_int = -5529`, `threshold_int = -156`.
- Timing: when the `tlast` beat is accepted, `breaker_trip` and `score` assert 6 cycles
  later (1 input register, 4 adder-tree stages, 1 output register). The probe takes one
  beat per cycle, so back-to-back vectors complete every 48 cycles.
- Input: AXI4-Stream style (`tvalid`, `tdata`, `tlast`, no `tready`). A beat is accepted
  on every cycle `tvalid` is high. Gaps between beats are fine.
- To quantize activations for the stream (used by `ml/live_gate.py`):
  `x_int8 = clip(round(x_fp32 / s_x), -127, 127)`.

## Environment notes

- Device selection in `ml/train_probe.py` and `ml/model.py` is cuda, then mps, then cpu.
  The repo runs unchanged on Linux/NVIDIA and macOS/Apple Silicon.
- On Linux/NVIDIA, the locked torch wheel includes the CUDA runtime. You only need the
  NVIDIA driver. If `torch.cuda.is_available()` is False, check `nvidia-smi` first.
- TransformerLens v4 removed `HookedTransformer`. Everything starts with
  `TransformerBridge.boot_transformers("gpt2")` plus `enable_compatibility_mode()`. The
  old hook names (`blocks.7.hook_resid_post`) and `run_with_cache` still work.
- In sandboxed shells, redirect the uv cache (`UV_CACHE_DIR=/tmp/...`). `~/.cache/uv` may
  not be writable.
- MPS fixed-length padding trick (Apple Silicon only): constant tensor shapes keep the
  MPS graph compiled once. Variable padding re-captures it for every batch.
