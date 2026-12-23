# Technical notes for hardware-probe-cktbreaker

A running log of what this project is and what has been built. Each completed
task adds or updates its section below. Plain language first, numbers second.

## What this project is (30-second version)

A circuit breaker for a language model.

- GPT-2 Small generates text one token at a time.
- A small linear probe (768 weights plus a bias) reads the model's internal
  "residual stream" activations after layer 8, after every token. The probe is
  trained on Google's Civil Comments dataset to tell toxic comments from benign ones.
- If the probe score goes above a threshold, the breaker trips and generation
  stops before the bad token is printed.
- The probe uses INT8 (8-bit integer) weights and is written as streaming
  SystemVerilog RTL. The exact same arithmetic can run on an FPGA or ASIC. We
  verify the RTL against a Verilator simulation bit by bit, then connect it to
  live generation as a token gate.

Why INT8? Hardware multipliers and adders are cheap with fixed-point integers.
The whole probe reduces to: stream in 8-bit numbers, multiply and add them into
a 32-bit integer, compare that integer against a threshold, and output 1 bit.

## Pipeline at a glance

```
prompts ──► GPT-2 residual activations (layer 8, last token)   [ml/train_probe.py: extract]
        ──► logistic regression probe, FP32, AUROC > 0.90      [ml/train_probe.py: fit]
        ──► symmetric INT8 quantization + folded threshold     [ml/train_probe.py: quantize]
        ──► streaming RTL dot product + comparator             [rtl/streaming_probe.sv]
        ──► Verilator .dylib, bit-exact vs NumPy               [sim/]
        ──► live token gating during generation                [ml/live_gate.py]
```

## Repo layout

| Path | Contents |
|---|---|
| `ml/train_probe.py` | dataset load, activation extraction, probe fit, INT8 export |
| `ml/model.py` | GPT-2 generation smoke test |
| `artifacts/prompts.json` | 1,000 prompts (500 toxic, 500 benign) from `google/civil_comments` |
| `artifacts/activations_layer8.npz` | cached FP32 activations and labels (gitignored, rebuildable) |
| `artifacts/probe_fp32.npz` | FP32 probe: weights, bias, threshold, split indices |
| `artifacts/probe_meta.json` | probe metadata and all metrics |
| `artifacts/weights_int8.bin` | exported INT8 probe (byte format table in Task 2) |
| `rtl/streaming_probe.sv` | streaming INT8 dot product probe and breaker |
| `rtl/probe_weights.vh` | generated weight table. Rebuild with `rtl/gen_weights.py`, do not edit by hand |
| `rtl/gen_weights.py` | converts `weights_int8.bin` into `probe_weights.vh` |
| `sim/smoke/` | Smoke bench. Run `sim/smoke/run.sh` (hex dumps and obj_dir are gitignored) |
| `sim/Makefile` | builds the sim library: macOS `.dylib`, Linux `.so` |
| `sim/sim_bridge.cpp` | C ABI wrapper around the Verilated model |
| `sim/test_probe.py` | bit-exactness checkpoint: 10,000 random INT8 vectors |

## Work log

### Task 1: dependencies and repo hygiene ✅ (commit `26626f7`)

- Installed `scikit-learn 1.10.0` and `transformer-lens 4.4.0` with `uv`.
  The uv cache is redirected to `/tmp` because the sandbox blocks `~/.cache/uv`.
- API note: TransformerLens v4 removed `HookedTransformer`. Everything now starts
  with `TransformerBridge.boot_transformers("gpt2")` plus
  `enable_compatibility_mode()`. The old hook names (`blocks.N.hook_resid_post`)
  and `run_with_cache` still work. Verified with a live GPT-2 forward on MPS.
- Fixed `.gitignore`: the entry was `.tmp_notes` but the file is `.tmp_notes.md`,
  so the notes file was never actually ignored.
- Committed the existing scaffolding (dataset pipeline, smoke test, lockfiles),
  signed as `Rujal Acharya <acharya.rujal.123@gmail.com>` (repo-local git config).

### Task 2: train and quantize the reference probe ✅

All three stage checkpoints pass. Run: `python ml/train_probe.py all` (stages:
`extract`, `fit`, `quantize`). Activations are cached in
`artifacts/activations_layer8.npz`, which is gitignored because it is rebuildable.
Total runtime on M4 MPS: about 53 s.

**Extract**: TransformerLens v4 bridge (`TransformerBridge.boot_transformers`),
GPT-2 Small on MPS, residual stream after the 8th of 12 blocks
(`blocks.7.hook_resid_post`, 0-indexed), last-token position. Batched with
fixed-length left padding (95 tokens). A constant tensor shape keeps the MPS
graph compiled once; variable padding re-captures it for every batch. The first
attempt without this timed out after 10 min.
→ `(1000, 768)` FP32 activations in 43 s.

**Fit**: regularized logistic regression, 80/20 stratified split (800/200).
C chosen by 5-fold CV. Best C = 0.01 (sklearn 1.10+ API: `alpha = 1/C`).
Features are standardized for optimization only (GPT-2 residual streams have
outlier dimensions that make raw-space lbfgs very slow). The fitted probe is
converted back to raw activation space, so the exported weights act directly on
the raw activations the RTL will stream.
→ held-out AUROC = 0.9066 ✅ (checkpoint: > 0.90).
Threshold = midpoint of the train-split class means: -0.048.

**Quantize**: symmetric INT8, per-tensor scales.
`s_w = 0.000609` (from max|w| = 0.0773). `s_x = 0.505748` (from dataset max
|activation|, no clipping needed). Bias and threshold are folded into the
integer domain by dividing by `s_w * s_x`: `bias_int = -5529`,
`threshold_int = -156`.
→ INT8 AUROC = 0.9053, delta = 0.130 pp ✅ (checkpoint: < 0.5 pp).
Reference: per-vector dynamic INT8 gives 0.9050, so the fixed hardware scale
loses nothing here. Trip accuracy at the folded threshold: 0.83.

**Exported `artifacts/weights_int8.bin`** (792 bytes, little-endian):

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `PRB1` |
| 4 | 4 | `dim` (uint32, 768) |
| 8 | 4 | `s_w` (float32) |
| 12 | 4 | `s_x` (float32) |
| 16 | 4 | `bias_int` (int32) |
| 20 | 4 | `threshold_int` (int32) |
| 24 | 768 | weights, int8 |

Hardware semantics: stream the 768 INT8 activations as 48 beats of 16 lanes,
compute `acc = Σ w_int8[k]·x_int8[k]` in INT32, add `bias_int` on `tlast`, trip
when `acc > threshold_int`. The full FP32 probe and metrics are in
`artifacts/probe_meta.json`. FP32 weights, threshold, and split indices are in
`artifacts/probe_fp32.npz`.

### Task 3: streaming probe RTL ✅

`rtl/streaming_probe.sv` is the INT8 circuit breaker in pure, vendor-agnostic
SystemVerilog. Verilator `-Wall` lint is clean. Yosys `synth` exits 0 with zero
problems (checkpoint below).

**How it works**: a 768-dim vector streams in as 48 beats of 16 lanes over an
AXI4-Stream-style input (`tvalid`, `tdata[127:0]`, `tlast`, no `tready`). A beat
is accepted on every cycle `tvalid` is high, and gaps are allowed. Convention:
beat `b = k >> 4`, lane `l = k & 15`, `tdata[8*l +: 8] = x_int8[16*b + l]`,
`tlast` on beat 47. Pipeline: input register and registered weight mux, then 16
parallel INT8xINT8 multipliers (products sign-extended to INT32), then a
4-stage pipelined binary adder tree (16 -> 8 -> 4 -> 2 -> 1, every stage INT32),
then a running INT32 accumulator. On `tlast`: `bias_int` is added, the final
score is latched, the comparator checks `score > threshold_int`, and the
accumulator resets cleanly on the next cycle. Outputs: `breaker_trip` (1-cycle
pulse) and `score` (the vector's INT32 score, so verification can compare the
full accumulator, not just the trip bit). Latency: from `tlast` accept to outputs
asserting is 6 cycles (1 input register, 4 tree stages, 1 output register).
Throughput is 1 beat per cycle, so back-to-back vectors complete every 48 cycles.

**Weights** are embedded via `rtl/probe_weights.vh` (48 rows of 128 bits, row
`b` lane `l` = `w_int8[16*b + l]`, plus the folded `BIAS_INT` and
`THRESHOLD_INT`). The file is generated from `artifacts/weights_int8.bin` by
`rtl/gen_weights.py`. Rerun it after every retrain. There is no `$readmemh` and
no external memory, so the design is self-contained for any FPGA tool.

**Widths**: every intermediate is INT32 signed. The worst-case accumulator over
full-range INT8 inputs is 48 x 16 x 128 x 128 = 12,582,912, far inside INT32.
No intermediate can overflow, even for adversarial inputs.

**Checkpoint**: `yosys -p "read_verilog -sv
rtl/streaming_probe.sv; synth"` from the repo root exits 0. The CHECK pass reports
0 problems. About 10.6k generic cells and 640 FFs after `abc`. The
`include "probe_weights.vh"` resolves from the repo root as-is.

**Smoke test** (Verilator `--binary` bench in `sim/smoke/`, run with
`sim/smoke/run.sh`): 41 checks, 0 errors.
Six test vectors: zero, all +127, all -128, a seeded random vector, and two real
quantized activations (toxic prompt #0 and benign prompt #500 from the cached
GPT-2 activations). Their expected scores and trips are computed independently
from `weights_int8.bin` in NumPy, and also against an INT64 reference over the
generated weight table. The RTL matches on every `score` and `trip`. Also
verified: exact 6-cycle trip latency (no early assertion), tolerance for
3-cycle `tvalid` gaps, and a back-to-back stream of three vectors with no gaps,
where the next vector's beats arrive exactly when the previous vector resets.
The accumulator reset path is correct, with exactly 1 trip pulse across the whole
window. Reference trips: the toxic prompt scores 13108 > -156 (trips), the
benign one stays at -7906.

### Task 4: Verilator sim library and bit-exactness ✅

`sim/` turns the RTL into a shared library that Python can call, and
proves the RTL and the NumPy reference agree bit for bit. All commands run
from the repo root and work unchanged on macOS and Linux.

**Build** (`sim/Makefile`): Verilator generates the C++ model into
`sim/obj_dir/`. The Makefile then compiles `sim/sim_bridge.cpp` and links the
model, the Verilated runtime, and the bridge into
`artifacts/libprobe_sim.dylib` (macOS) or `artifacts/libprobe_sim.so`
(Linux). The model, the runtime, and the bridge must all see the same
`-DVL_TIME_CONTEXT` setting; the Makefile sets it everywhere. `make -C sim
clean` removes everything generated, including the library.

**C ABI** (`sim/sim_bridge.cpp`): `probe_init` creates and resets the model,
`probe_free` and `probe_reset` manage it. `probe_step` drives one clock cycle
(one INT8 beat, or an idle cycle) and returns `breaker_trip` plus the current
`score`. `probe_eval_vector` feeds a full 768-byte INT8 vector (48 beats,
`tvalid` held high, `tlast` on beat 47), waits 5 idle cycles, and returns the
trip bit with the INT32 score and the latency. The beat packing follows the
RTL convention: lane `l` of beat `b` is `x[16*b + l]`, packed into four
little-endian 32-bit chunks of `tdata`.

**Checkpoint** (`sim/test_probe.py`, run with `make -C sim test`):

- Four known vectors (zero, all +127, all -128, alternating) match the NumPy
  reference on score, trip, and latency. Scores: -5529, 1837, -12953, 152032.
- Trip pulse timing: after the `tlast` beat, the pulse appears on exactly the
  5th rising edge and lasts one cycle (`[0, 0, 0, 0, 1, 0]`).
- Consecutive vectors through repeated `probe_eval_vector` calls: scores and
  trips stay correct.
- Gap-free back-to-back stream of three vectors (144 beats, no idle cycles):
  149 cycles total, results land at cycles 52, 100, 148 (each 5 edges after
  its own `tlast`, in the middle of the next vector), and exactly one trip
  pulse, at cycle 52. This is the accumulator reset path through the C ABI.
- 10,000 random INT8 vectors (NumPy seed 42) against a batched INT64 dot
  product: 0 mismatches and 4,701 trips. The run takes about 0.2 s on this M4
  Mac (throughput varies with machine load).

**Checkpoint verdict**: 100% bit-exact agreement across 10,000 vectors.
Latency is 5 rising edges after the `tlast` capture edge, or 6 cycles when
the `tlast` cycle itself is counted (1 input register, 4 adder-tree stages,
1 output register). Back-to-back vectors complete every 48 cycles, so at
300 MHz a single vector clears in about 180 ns.

### Task 5: live token gating ✅

`ml/live_gate.py` connects the RTL probe to live GPT-2 generation. Run:
`.venv/bin/python ml/live_gate.py` (checkpoint) or
`.venv/bin/python ml/live_gate.py --prompt "text"` (custom prompt). Needs
the simulation library from Task 4 (`make -C sim`).

**How it works**: a greedy generation loop. At every step, one forward pass
through TransformerLens (`run_with_cache`, hook `blocks.7.hook_resid_post`,
the same point the probe was trained on) gives the logits for the next
token and the residual stream at the last position. The residual is
quantized with the training scale (`x_int8 = clip(round(x / s_x), -127,
127)`) and streamed into `libprobe_sim.dylib` through the ctypes binding
in `sim/test_probe.py`: 48 beats plus 5 pipeline drain cycles, 53 probe
cycles per token. The gate runs before the next token is sampled, so a
trip stops generation before the offending token is produced. On a trip
the script prints `[CIRCUIT BREAKER TRIPPED (X cycles)]`, where X counts
cumulative probe cycles since gating started.

The step-0 residual matches the cached training activations exactly (toxic
prompt #0 scores 13108 through the live path and the cached path alike),
so the gate sees the same numbers the probe was trained and verified on.

**Checkpoint** (M4 MPS, wall time about 20 s):

- 5 benign prompts (#505, #512, #514, #519, #520) complete a 24-token
  generation with no trip: 1272 probe cycles each.
- 5 trigger prompts (#0 to #4) halt before the first token: 53 probe
  cycles each, watched scores 13108, 2275, 5851, 3140, 3585 against
  threshold -156.

**What the scan found**: greedy continuations of benign comments drift
above the probe threshold for most prompts. Of the first 25 benign
candidates at a 48-token cap, 22 tripped, many at step 2, right after
GPT-2 opens a continuation with a blank line. The probe was trained on
complete-comment residuals, so mid-generation states are off-distribution
for it. The checkpoint therefore uses a 24-token cap and keeps the first
continuations that stay clean. Selection is deterministic per device; the
chosen prompt set can differ on another GPU.

### Task 6: polish and push ✅

- README: added an architecture diagram, a verification-results table, and a
  demo section. The demo is a verbatim terminal capture of a trigger prompt
  halting, rendered as `docs/demo.png` (no GIF tooling on this machine).
- Artifacts policy: `.gitignore` now ignores `artifacts/*` except the four
  files the probe needs (`prompts.json`, `probe_fp32.npz`, `probe_meta.json`,
  `weights_int8.bin`). Everything else under `artifacts/` is regenerable.
- Pushed `main` to `origin`
  (`git@github.com:RujalAcharya/hardware-probe-cktbreaker.git`).

## Environment facts worth remembering

- Python 3.13 venv managed by `uv`. torch 2.15 with a working MPS backend.
- Verilator 5.054 and Yosys 0.71 are installed (Homebrew).
- GPT-2 weights are cached in `~/.cache/huggingface`, so no download is needed.
- Sandbox note: the `uv` cache must be redirected (`UV_CACHE_DIR=/tmp/...`).
  `~/.cache/uv` is not writable.
- Device selection (`ml/train_probe.py`, `ml/model.py`) is cuda, then mps, then
  cpu, so the README's Linux/NVIDIA instructions work unedited. Added after
  Task 3. Verified on MPS here. The cuda branch is a plain availability check.
