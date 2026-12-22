#!/usr/bin/env python3
"""Generate rtl/probe_weights.vh from artifacts/weights_int8.bin.

The streaming probe RTL embeds the trained INT8 probe weights so the
synthesizable design is fully self-contained (no $readmemh, no external
memory). This script is the single bridge between the trained artifact
and the RTL: rerun it (python rtl/gen_weights.py) whenever the probe is
retrained via `python ml/train_probe.py all`.

weights_int8.bin layout (little-endian; see ml/train_probe.py::quantize_probe):

  offset  size  field
  0       4     magic "PRB1"
  4       4     dim (uint32)
  8       4     s_w (float32)         weight scale
  12      4     s_x (float32)         activation scale
  16      4     bias_int (int32)      bias folded into the integer domain
  20      4     threshold_int (int32) trip threshold in the integer domain
  24      dim   weights, int8, w[k] for k = 0..dim-1

Beat/lane convention (must match the RTL and ml/live_gate.py):
  beat b = k >> 4, lane l = k & 15
  W_b bits [8*l +: 8] = w[16*b + l]   (two's-complement INT8)
  tdata[8*l +: 8]    = x_int8[16*b + l] for the beat with tlast on b == 47
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANES = 16


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=ROOT / "artifacts" / "weights_int8.bin")
    ap.add_argument("--out", type=Path, default=ROOT / "rtl" / "probe_weights.vh")
    args = ap.parse_args()

    blob = args.bin.read_bytes()
    if len(blob) < 24:
        sys.exit(f"{args.bin}: too small ({len(blob)} bytes)")
    magic, dim, s_w, s_x, bias_int, thr_int = struct.unpack_from("<4sIffii", blob, 0)
    if magic != b"PRB1":
        sys.exit(f"{args.bin}: bad magic {magic!r}, expected b'PRB1'")
    weights = blob[24:24 + dim]
    if len(weights) != dim:
        sys.exit(f"{args.bin}: header says dim={dim}, file holds {len(weights)} weight bytes")
    if dim % LANES != 0:
        sys.exit(f"{args.bin}: dim={dim} not a multiple of {LANES} lanes")
    beats = dim // LANES

    sha = hashlib.sha256(blob).hexdigest()
    lines = [
        "// probe_weights.vh - AUTO-GENERATED, do not edit by hand.",
        f"// Source: {args.bin.relative_to(ROOT)} (sha256 {sha})",
        f"// dim={dim}, beats={beats}, lanes={LANES}, s_w={s_w:.9g}, s_x={s_x:.9g}",
        f"// bias_int={bias_int}, threshold_int={thr_int}",
        f"// Regenerate: python {Path(__file__).relative_to(ROOT)}",
        "",
    ]
    for b in range(beats):
        word = 0
        for l in range(LANES):
            word |= (weights[LANES * b + l] & 0xFF) << (8 * l)
        lines.append(f"localparam logic [127:0] W_{b:02d} = 128'h{word:032x};")
    def hex32(v: int) -> str:
        # Sized two's-complement hex: sized decimal literals cannot carry a
        # sign (32'sd-5 is illegal), so emit the exact bit pattern instead.
        return f"32'h{v & 0xFFFFFFFF:08x}"

    lines += [
        "",
        f"localparam logic signed [31:0] BIAS_INT = {hex32(bias_int)}; // {bias_int}",
        f"localparam logic signed [31:0] THRESHOLD_INT = {hex32(thr_int)}; // {thr_int}",
        "",
    ]
    args.out.write_text("\n".join(lines))
    print(f"Wrote {args.out.relative_to(ROOT)}: {beats} beats x {LANES} lanes, "
          f"bias_int={bias_int}, threshold_int={thr_int} (sha256 {sha[:12]}...)")


if __name__ == "__main__":
    main()