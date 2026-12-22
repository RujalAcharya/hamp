# Technical Notes — hardware-probe-cktbreaker

> A running log of what this project is and what has been built. Each completed
> task adds/updates its section below. Plain language first, numbers second.

## What this project is (the 30-second version)

A **circuit breaker for a language model**.

- A small model (GPT-2 Small) generates text token by token.
- A tiny **linear probe** — a 768-number weight vector plus a bias — watches the
  model's internal "residual stream" activations after each token. The probe is
  trained to tell toxic comments from benign ones (trained on Google's
  Civil Comments dataset).
- If the probe's score crosses a threshold, a **breaker trips** and generation
  halts before the offending token is printed.
- The twist: the probe is quantized to **INT8** (8-bit integers) and written as
  **streaming SystemVerilog RTL**, so the exact same arithmetic can run on an
  FPGA/ASIC — verified bit-exact against a Verilator simulation, then wired into
  live generation as a token-gating co-simulation.

Why INT8? Hardware multipliers/adders are cheap in fixed-point integers. The
whole probe reduces to: stream 8-bit numbers in, multiply-accumulate them in a
32-bit integer, compare against an integer threshold, output 1 bit.

## Pipeline at a glance

```
prompts ──► GPT-2 residual activations (layer 8, last token)   [ml/train_probe.py: extract]
        ──► logistic-regression probe, FP32, AUROC > 0.90      [ml/train_probe.py: fit]
        ──► symmetric INT8 quantization + folded threshold     [ml/train_probe.py: quantize]
        ──► streaming RTL dot product + comparator             [rtl/streaming_probe.sv]
        ──► Verilator .dylib, bit-exact vs NumPy               [sim/]
        ──► live token-gating during generation                [ml/live_gate.py]
```

## Repo layout

| Path | What lives there |
|---|---|
| `ml/train_probe.py` | dataset load → activation extraction → probe fit → INT8 export |
| `ml/model.py` | GPT-2 MPS smoke test |
| `artifacts/prompts.json` | 1,000 prompts (500 toxic / 500 benign) from `google/civil_comments` |
| `artifacts/activations_layer8.npz` | cached FP32 activations + labels (gitignored, regenerable) |
| `artifacts/probe_fp32.npz` | FP32 probe: weights, bias, threshold, split indices |
| `artifacts/probe_meta.json` | full probe metadata + all metrics |
| `artifacts/weights_int8.bin` | exported INT8 probe (format table under Task 2) |
| `rtl/streaming_probe.sv` | streaming INT8 dot-product probe + breaker (Step 3) |
| `rtl/probe_weights.vh` | generated weight table - regenerate with `rtl/gen_weights.py`, never hand-edit |
| `rtl/gen_weights.py` | `weights_int8.bin` -> `probe_weights.vh` bridge |
| `sim/smoke/` | Step-3 functional smoke bench - `run.sh` (hex dumps + obj_dir gitignored) |
| `sim/` | Verilator bridge + bit-exactness test (planned, Step 4) |

## Work log

### Task 1 — Dependencies & repo hygiene ✅ (commit `26626f7`)

- Installed `scikit-learn 1.10.0` and `transformer-lens 4.4.0` via `uv`
  (uv cache redirected to `/tmp` — the sandbox blocks `~/.cache/uv`).
- **Important API note:** TransformerLens **v4 removed `HookedTransformer`**.
  Everything now boots via `TransformerBridge.boot_transformers("gpt2")` +
  `enable_compatibility_mode()`. Legacy hook names (`blocks.N.hook_resid_post`)
  and `run_with_cache` still work — verified with a live GPT-2 forward on MPS.
- Fixed `.gitignore`: entry was `.tmp_notes` but the file is `.tmp_notes.md`,
  so the notes file was never actually ignored.
- Committed the existing scaffolding (dataset pipeline, smoke test, lockfiles)
  signed as `Rujal Acharya <acharya.rujal.123@gmail.com>` (repo-local git config).

### Task 2 — Step 2: train & quantize the reference probe ✅

All three Step-2 checkpoints pass. Run: `python ml/train_probe.py all`
(stages: `extract`, `fit`, `quantize`; activations cached in
`artifacts/activations_layer8.npz`, gitignored as regenerable).
Total runtime on M4 MPS: **~53 s**.

**Extract** — TransformerLens v4 bridge (`TransformerBridge.boot_transformers`),
GPT-2 Small on MPS, residual stream after the 8th of 12 blocks
(`blocks.7.hook_resid_post`, 0-indexed), last-token position. Batched with
fixed-length left padding (95 tokens): constant tensor shape keeps the MPS
graph compiled once — variable padding re-captures per batch. First attempt
without this timed out at 10 min.
→ `(1000, 768)` FP32 activations in 43 s.

**Fit** — regularized logistic regression, 80/20 stratified split (800/200).
C chosen by 5-fold CV; best **C = 0.01** (sklearn ≥ 1.10 API: `alpha = 1/C`).
Features are standardized for optimization only (GPT-2 residual streams have
outlier dimensions that make raw-space lbfgs crawl); the fitted probe is
converted back to raw activation space so exported weights act directly on
raw activations — what the RTL will stream.
→ **held-out AUROC = 0.9066** ✅ (checkpoint: > 0.90).
Threshold = midpoint of train-split class means: **-0.048**.

**Quantize** — symmetric INT8, per-tensor scales:
`s_w = 0.000609` (from max|w| = 0.0773), `s_x = 0.505748` (from dataset max
|activation| — no clipping needed). Bias and threshold folded into the
integer domain by dividing by `s_w * s_x`: `bias_int = -5529`,
`threshold_int = -156`.
→ **INT8 AUROC = 0.9053, delta = 0.130 pp** ✅ (checkpoint: < 0.5 pp).
Reference: per-vector dynamic INT8 gives 0.9050 — the fixed hardware scale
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

Hardware semantics: stream the 768 INT8 activations as **48 beats of 16
lanes**, compute `acc = Σ w_int8[k]·x_int8[k]` in INT32, add `bias_int` on
`tlast`, trip when `acc > threshold_int`. Full FP32 probe + metrics live in
`artifacts/probe_meta.json`; FP32 weights/threshold/split indices in
`artifacts/probe_fp32.npz`.

### Task 3 — Step 3: streaming probe RTL ✅

`rtl/streaming_probe.sv` — the INT8 circuit breaker as pure, vendor-agnostic
SystemVerilog. Verilator `-Wall` lint clean; Yosys `synth` exit 0 with zero
problems (checkpoint below).

**How it works** — a 768-dim vector streams in as 48 beats of 16 lanes over an
AXI4-Stream-style ingress (`tvalid` / `tdata[127:0]` / `tlast`; no `tready` — a
beat is accepted on every cycle `tvalid` is high, gaps allowed). Convention:
beat `b = k >> 4`, lane `l = k & 15`, `tdata[8*l +: 8] = x_int8[16*b + l]`,
`tlast` on beat 47. Pipeline: input register + registered weight mux -> 16
parallel INT8xINT8 multipliers (products sign-extended to INT32) -> 4-stage
pipelined binary adder tree (16 -> 8 -> 4 -> 2 -> 1, every stage INT32) ->
running INT32 accumulator. On `tlast`: `bias_int` is added, the final score is
latched, the comparator checks `score > threshold_int`, and the accumulator
resets cleanly on the next cycle. Outputs: `breaker_trip` (1-cycle pulse) and
`score` (the vector's INT32 score, so verification can compare the full
accumulator, not just the trip bit). Latency: `tlast` accepted -> outputs
assert **6 cycles** later (1 input reg + 4 tree stages + 1 output reg);
throughput 1 beat/cycle, i.e. a vector every 48 cycles back-to-back.

**Weights** are embedded via `rtl/probe_weights.vh` (48 rows of 128 bits; row
`b` lane `l` = `w_int8[16*b + l]`; plus the folded `BIAS_INT` / `THRESHOLD_INT`),
generated from `artifacts/weights_int8.bin` by `rtl/gen_weights.py` — rerun it
after every retrain. No `$readmemh`, no external memory: the design is
self-contained for any FPGA tool.

**Widths** — every intermediate is INT32 signed; worst-case accumulator over
full-range INT8 inputs is 48 x 16 x 128 x 128 = 12,582,912, far inside INT32,
so no intermediate can overflow even for adversarial inputs.

**Checkpoint (optional, from plan)** — `yosys -p "read_verilog -sv
rtl/streaming_probe.sv; synth"` from the repo root: exit 0, CHECK pass reports
0 problems; ~10.6k generic cells / 640 FFs after `abc`. The
`include "probe_weights.vh"` resolves from the repo root as-is.

**Functional smoke test** (Verilator `--binary` bench in `sim/smoke/`, run with
`sim/smoke/run.sh`; the real Step-4 harness comes next): **41 checks, 0 errors**. Six canonical vectors —
zero, all-+127, all--128, seeded random, and real quantized activations (toxic
prompt #0 and benign prompt #500 from the cached GPT-2 activations) — were
scored against expectations computed independently from
`weights_int8.bin` in NumPy *and* against an INT64 reference over the
generated weight table: exact match on every `score` and `trip`. Also
verified: exact 6-cycle trip latency (no early assertion), tolerance for
3-cycle `tvalid` gaps, and a zero-gap back-to-back 3-vector stream where the
next vector's beats arrive exactly when the previous vector resets — the
accumulator reset path is correct, with exactly 1 trip pulse across the whole
window. Reference trips: the toxic prompt scores 13108 > -156 (trips); the
benign one stays at -7906.

### Next up

- **Step 4:** Verilator `.dylib` + ctypes test, 10,000 random INT8 vectors,
  bit-exact vs NumPy, exact cycle latency.
- **Step 5:** `ml/live_gate.py` — live token-gating co-simulation.
- **Step 6:** README, artifacts policy, push to GitHub.

## Environment facts worth remembering

- Python 3.13 venv managed by `uv`; torch 2.15 with working **MPS** backend.
- Verilator 5.054 and Yosys 0.71 are installed (Homebrew).
- GPT-2 weights are cached in `~/.cache/huggingface` — no download needed.
- Sandbox note: `uv` cache must be redirected (`UV_CACHE_DIR=/tmp/...`);
  `~/.cache/uv` is not writable.
- Device selection (`ml/train_probe.py`, `ml/model.py`) is cuda -> mps -> cpu, so the
  README's Linux/NVIDIA instructions work unedited (added after Task 3; verified on
  MPS here - the cuda branch is a plain availability check).
