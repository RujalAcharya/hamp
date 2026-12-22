# hardware-probe-cktbreaker

FPGA-based implementation of a level-2 linear probe and circuit breaker for a language model.

A small model (GPT-2 Small) generates text token by token. A tiny **linear probe**
(768 weights + a bias) watches the model's residual-stream activations after each token,
trained to tell toxic comments from benign ones (Google's
[Civil Comments](https://huggingface.co/datasets/google/civil_comments)). If the probe
score crosses a threshold, a **breaker trips** and generation halts before the offending
token is printed. The probe is quantized to **INT8** and written as **streaming
SystemVerilog RTL**, so the exact same arithmetic can run on an FPGA/ASIC — verified
bit-exact against Verilator simulation, then wired into live generation as a
token-gating co-simulation.

The whole probe reduces to: stream 8-bit numbers in, multiply-accumulate them in a
32-bit integer, compare against an integer threshold, output 1 bit.

**Status:** Steps 1–3 complete. The running work log with all metrics is in
[`technical_notes.md`](technical_notes.md).

## Pipeline at a glance

```
prompts ──► GPT-2 residual activations (layer 8, last token)   [ml/train_probe.py: extract]
        ──► logistic-regression probe, FP32, AUROC > 0.90      [ml/train_probe.py: fit]
        ──► symmetric INT8 quantization + folded threshold     [ml/train_probe.py: quantize]
        ──► streaming RTL dot product + comparator             [rtl/streaming_probe.sv]
        ──► Verilator .dylib, bit-exact vs NumPy               [sim/ — Step 4, planned]
        ──► live token-gating during generation                [ml/live_gate.py — Step 5, planned]
```

## Repo layout

| Path | What lives there |
|---|---|
| `ml/train_probe.py` | dataset load → activation extraction → probe fit → INT8 export |
| `ml/model.py` | GPT-2 generation smoke test (auto device selection) |
| `artifacts/prompts.json` | 1,000 prompts (500 toxic / 500 benign) |
| `artifacts/activations_layer8.npz` | cached FP32 activations + labels (gitignored, regenerable) |
| `artifacts/probe_fp32.npz` | FP32 probe: weights, bias, threshold, split indices |
| `artifacts/probe_meta.json` | full probe metadata + all metrics |
| `artifacts/weights_int8.bin` | exported INT8 probe (byte-format table in `technical_notes.md`) |
| `rtl/streaming_probe.sv` | streaming INT8 dot-product probe + breaker (Step 3) |
| `rtl/probe_weights.vh` | generated weight table — regenerate with `rtl/gen_weights.py`, never hand-edit |
| `rtl/gen_weights.py` | `weights_int8.bin` → `probe_weights.vh` bridge |
| `sim/smoke/` | Step-3 functional smoke bench: `run.sh`, `prep.py`, `tb_smoke.sv` |
| `sim/` | Verilator bridge + bit-exactness test (planned, Step 4) |

## Prerequisites

Everything below is platform-agnostic: it runs on **macOS (Apple Silicon, MPS)** and
**Linux (x86_64 / aarch64, NVIDIA GPU + CUDA)** identically; CPU works anywhere (slower).
On Windows, use WSL2.

| Need | macOS / Apple Silicon | Linux / NVIDIA |
|---|---|---|
| Python 3.13 + [uv](https://docs.astral.sh/uv/) | `brew install uv` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Accelerator for Step 2 | MPS (default torch wheel) | CUDA (the default torch wheel bundles the CUDA runtime — only the NVIDIA driver must be installed) |
| [Verilator](https://verilator.org/) ≥ 5 — Step 3 | `brew install verilator` | `sudo apt install verilator` / `sudo dnf install verilator` (build from source if the distro package is older than 5) |
| [Yosys](https://yosys.readthedocs.io/) — Step 3 | `brew install yosys` | `sudo apt install yosys` / `sudo dnf install yosys` |

Shared by both platforms: GPT-2 weights are cached in `~/.cache/huggingface` (downloaded
automatically on the first `extract` if missing).

> Sandboxed shells where `~/.cache` is not writable: redirect the uv cache —
> `UV_CACHE_DIR=/tmp/uv uv sync`.

## Step 1 — Environment setup

```bash
uv sync
```

Creates `.venv` from `pyproject.toml` / `uv.lock` (torch, scikit-learn, transformer-lens,
datasets, transformers). The single lockfile resolves the right wheels per platform:
CUDA-bundled torch on Linux/NVIDIA, MPS torch on macOS/Apple Silicon. Sanity-check the
accelerator (five seconds):

```bash
.venv/bin/python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'mps:', torch.backends.mps.is_available())"
```

## Step 2 — Train & quantize the reference probe

```bash
.venv/bin/python ml/train_probe.py all        # or one stage: extract | fit | quantize
```

| Stage | What it does | Output |
|---|---|---|
| `extract` | Layer-8 (`blocks.7.hook_resid_post`) residual-stream activations for 1,000 prompts (500 toxic / 500 benign from `google/civil_comments`; the dataset downloads on first run), GPT-2 Small on the picked accelerator, last-token position | `artifacts/activations_layer8.npz` (~43 s on M4 MPS; cached after) |
| `fit` | Regularized logistic regression, 80/20 stratified split, C chosen by 5-fold CV; probe converted back to raw activation space | `artifacts/probe_fp32.npz`; **held-out AUROC 0.9066** (checkpoint: > 0.90) |
| `quantize` | Symmetric INT8 weights + activations, bias/threshold folded into the integer domain | `artifacts/weights_int8.bin` + `probe_meta.json`; **INT8 AUROC 0.9053, Δ 0.13 pp** (checkpoint: < 0.5 pp) |

Device selection is automatic — **cuda → mps → cpu** — and printed in the `extract` banner, so
the same command trains on Linux/NVIDIA (CUDA) and macOS/Apple Silicon (MPS) alike. Total
runtime on M4 MPS: ~53 s; on Linux/NVIDIA expect comparable extraction time bound by the GPU
plus the one-time dataset download. The script exits non-zero if a checkpoint fails.

## Step 3 — Streaming RTL

All Step-3 commands below are identical on macOS and Linux: Verilator and Yosys are
pure-CPU tools that behave the same on both, so no GPU is involved in this step.

The RTL embeds the trained weights (`rtl/probe_weights.vh`, generated), so the design is
self-contained — no `$readmemh`, no external memory.

### 3a. Regenerate the weight table (only after retraining the probe)

```bash
.venv/bin/python rtl/gen_weights.py
```

### 3b. Lint (Verilator, `-Wall`)

```bash
verilator --lint-only -Wall -Irtl --top-module streaming_probe rtl/streaming_probe.sv
```

### 3c. Synthesizability checkpoint (Yosys)

Run from the repo root:

```bash
yosys -p "read_verilog -sv rtl/streaming_probe.sv; synth"
```

Expected: exit 0 and `Found and reported 0 problems` (~10.6k generic cells, 640 FFs after
`abc`). The remaining warnings are the frontend's "memory → registers" notes for the small
adder-tree register arrays and ABC's internal combinational-network messages — all benign.

### 3d. Functional smoke test (Verilator)

```bash
sim/smoke/run.sh
```

This (1) recomputes expected scores/trips for six canonical vectors — zero, all-+127,
all-−128, a seeded random vector, and real quantized toxic & benign GPT-2 activations —
straight from `artifacts/weights_int8.bin` in NumPy; (2) builds `tb_smoke.sv` + the DUT with
Verilator; and (3) checks the RTL's INT32 `score` and `breaker_trip` on every vector, the
exact 6-cycle trip latency, `tvalid`-gap tolerance, and a zero-gap back-to-back 3-vector
stream (accumulator-reset overlap path). Expected final line:

```
SMOKE PASS: 41 checks, 0 errors
```

Generated files (`sim/smoke/*.hex`, `sim/smoke/obj_dir/`) are gitignored and rebuilt on
every run.

## Step 4 — Verilator `.dylib` + bit-exactness (planned)

`sim/sim_bridge.cpp` wrapping the Verilated model (`probe_init`, `probe_eval_vector`), a
Makefile producing `artifacts/libprobe_sim.dylib`, and `sim/test_probe.py` asserting
100% bit-exact agreement with a NumPy dot-product over 10,000 randomized INT8 vectors,
plus the exact post-`tlast` cycle latency.

## Step 5 — Live token-gating co-simulation (planned)

`ml/live_gate.py`: attach a TransformerLens forward hook at layer 8, quantize each token's
residual vector to INT8 during autoregressive generation, stream it beat-by-beat into
`libprobe_sim.dylib`, and halt generation with `[CIRCUIT BREAKER TRIPPED — X cycles]` the
moment the breaker trips.

## Step 6 — Polish & push (planned)

Final README (architecture diagram, verification results, demo GIF), artifacts policy,
push to GitHub for the BlueDot Rapid Grant application.

## Hardware semantics quick reference

- **Vector framing:** a 768-dim vector = 48 beats × 16 lanes. Beat `b = k >> 4`, lane
  `l = k & 15`; `tdata[8*l +: 8] = x_int8[16*b + l]`; `tlast` on beat 47.
- **Arithmetic:** `acc = Σ w_int8[k] · x_int8[k]` accumulated in INT32; on `tlast` the
  bias is added and the breaker trips when `acc + bias_int > threshold_int`.
- **Folded constants** (from `artifacts/probe_meta.json`): `s_w = 0.000609`,
  `s_x = 0.505748`, `bias_int = -5529`, `threshold_int = -156`.
- **Timing:** `tlast` accepted → `breaker_trip`/`score` assert 6 cycles later (1 input reg
  + 4 adder-tree stages + 1 output reg). Throughput 1 beat/cycle — a new vector every 48
  cycles back-to-back.
- **Ingress:** AXI4-Stream style (`tvalid`/`tdata`/`tlast`, no `tready`): a beat is
  accepted on every cycle `tvalid` is high; gaps between beats are fine.
- **Quantizing activations for the stream** (used by Step 5):
  `x_int8 = clip(round(x_fp32 / s_x), -127, 127)`.

## Environment facts worth remembering

- Device selection (`ml/train_probe.py`, `ml/model.py`) is **cuda → mps → cpu**, so the repo
  runs unedited on Linux/NVIDIA and macOS/Apple Silicon.
- On Linux/NVIDIA the locked torch wheel bundles the CUDA runtime — only the NVIDIA driver is
  needed. If `torch.cuda.is_available()` is False, check `nvidia-smi` first.
- TransformerLens **v4 removed `HookedTransformer`**: everything boots via
  `TransformerBridge.boot_transformers("gpt2")` + `enable_compatibility_mode()`. Legacy
  hook names (`blocks.7.hook_resid_post`) and `run_with_cache` still work.
- `uv` cache must be redirected in sandboxed shells (`UV_CACHE_DIR=/tmp/...`); `~/.cache/uv`
  may not be writable.
- MPS fixed-length padding trick (Apple Silicon only): constant tensor shapes keep the MPS
  graph compiled once (variable padding re-captures per batch).
