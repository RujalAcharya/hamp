#!/usr/bin/env bash
# Step-3 functional smoke test for rtl/streaming_probe.sv:
#   1. prep.py  - NumPy expectations from artifacts/weights_int8.bin + hex dumps
#   2. verilator --binary build of tb_smoke.sv + the DUT
#   3. run the sim. Exits non-zero on any check failure.
#
# The -Wno flags silence intentional TB patterns: blocking assignments in a
# negedge counter (BLKSEQ/PROCASSINIT) and deliberate signed widening in the
# reference comparisons (WIDTHEXPAND). The DUT itself lints clean with -Wall.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY=python3

"$PY" "$HERE/prep.py"

verilator --binary -Wall \
  -Wno-BLKSEQ -Wno-PROCASSINIT -Wno-WIDTHEXPAND \
  -I"$ROOT/rtl" --top-module tb_smoke -o simv --Mdir "$HERE/obj_dir" \
  "$HERE/tb_smoke.sv" "$ROOT/rtl/streaming_probe.sv"

cd "$HERE" && ./obj_dir/simv
