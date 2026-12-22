#!/usr/bin/env python3
"""Prepare smoke-test vectors + NumPy reference expectations for the RTL.

Everything (expected scores/trips) is computed straight from
artifacts/weights_int8.bin in the integer domain, mirroring
ml/train_probe.py::quantize_probe semantics:
  acc = sum(w_int8[k] * x_int8[k]);  trip when acc + bias_int > threshold_int

Also cross-checks the generated rtl/probe_weights.vh against the .bin.
Outputs (hex files read by tb_smoke.sv via $readmemh) land next to this
script. Run sim/smoke/run.sh to build and execute the simulation.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LANES, BEATS = 16, 48

blob = (ROOT / "artifacts" / "weights_int8.bin").read_bytes()
magic, dim, s_w, s_x, bias_int, thr_int = struct.unpack_from("<4sIffii", blob, 0)
assert magic == b"PRB1", magic
assert dim == 768, dim
w = np.frombuffer(blob[24:24 + dim], dtype=np.int8).astype(np.int64)

# --- cross-check the generated .vh against the .bin -----------------------
vh = (ROOT / "rtl" / "probe_weights.vh").read_text()
words = re.findall(r"localparam logic \[127:0\] W_\d\d = 128'h([0-9a-f]{32});", vh)
assert len(words) == BEATS, len(words)
w_vh = np.zeros(dim, dtype=np.uint8)
for b, hx in enumerate(words):
    word = int(hx, 16)
    for l in range(LANES):
        w_vh[LANES * b + l] = (word >> (8 * l)) & 0xFF
assert np.array_equal(w_vh.view(np.int8), np.frombuffer(blob[24:24 + dim], dtype=np.int8)), "VH MISMATCH"
print(f"cross-check OK: probe_weights.vh == weights_int8.bin ({dim} bytes)")

# --- test vectors ---------------------------------------------------------
rng = np.random.default_rng(42)
z = np.load(ROOT / "artifacts" / "activations_layer8.npz")
X, y = z["X"], z["y"]
toxic_i = int(np.argmax(y))      # first toxic prompt
benign_i = int(np.argmin(y))     # first benign prompt

def quant(x):
    # same formula as ml/train_probe.py (round-half-even, clip to +-127)
    return np.clip(np.round(x.astype(np.float64) / s_x), -127, 127).astype(np.int8)

vecs = {
    "zero":        np.zeros(dim, dtype=np.int8),
    "all_pos":     np.full(dim, 127, dtype=np.int8),
    "all_neg":     np.full(dim, -128, dtype=np.int8),
    "rand":        rng.integers(-128, 128, dim).astype(np.int8),
    "real_toxic":  quant(X[toxic_i]),
    "real_benign": quant(X[benign_i]),
}
names = list(vecs)
print(f"vectors: {names}  (toxic prompt #{toxic_i}, benign prompt #{benign_i})")

# --- expected integer-domain results --------------------------------------
scores, trips = [], []
for name, x in vecs.items():
    acc = int(w @ x.astype(np.int64))
    score = acc + bias_int
    trip = int(score > thr_int)
    scores.append(score)
    trips.append(trip)
    assert -(2**31) <= score < 2**31, f"{name}: score {score} overflows INT32"
    print(f"  {name:<12} acc={acc:>10}  score={score:>8}  trip={trip}")

# --- dump for the SV testbench --------------------------------------------
vec_lines = []
for x in vecs.values():
    vec_lines.extend(f"{int(b) & 0xFF:02x}" for b in x)
(HERE / "vectors.hex").write_text("\n".join(vec_lines) + "\n")
(HERE / "exp_score.hex").write_text("\n".join(f"{s & 0xFFFFFFFF:08x}" for s in scores) + "\n")
(HERE / "exp_trip.hex").write_text("\n".join(str(t) for t in trips) + "\n")
print("wrote vectors.hex / exp_score.hex / exp_trip.hex ->", HERE)