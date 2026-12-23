#!/usr/bin/env python3
"""Verify libprobe_sim against the integer NumPy reference.

Checks 10,000 random INT8 vectors, exact trip-pulse timing, consecutive
vectors, and a gap-free back-to-back stream. Run from the repo root with
`make -C sim test`, or run this file directly after `make -C sim`.
"""

from __future__ import annotations

import argparse
import ctypes
import platform
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DIM = 768
BEATS = DIM // 16
VECTOR_COUNT = 10_000
POST_TLAST_EDGES = 5
TOTAL_CYCLES = 6


class ProbeLib:
    """Minimal ctypes binding for the C ABI exported by sim_bridge.cpp."""

    def __init__(self, library: Path):
        self.lib = ctypes.CDLL(str(library))
        int8_p = ctypes.POINTER(ctypes.c_int8)
        int32_p = ctypes.POINTER(ctypes.c_int32)
        self.lib.probe_init.argtypes = []
        self.lib.probe_init.restype = ctypes.c_void_p
        self.lib.probe_free.argtypes = [ctypes.c_void_p]
        self.lib.probe_free.restype = None
        self.lib.probe_reset.argtypes = [ctypes.c_void_p]
        self.lib.probe_reset.restype = None
        self.lib.probe_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int, int8_p, ctypes.c_int, int32_p
        ]
        self.lib.probe_step.restype = ctypes.c_int
        self.lib.probe_eval_vector.argtypes = [
            ctypes.c_void_p, int8_p, int32_p, int32_p
        ]
        self.lib.probe_eval_vector.restype = ctypes.c_int
        self.handle = self.lib.probe_init()
        if not self.handle:
            raise RuntimeError(f"Could not initialize {library}")

    def close(self):
        if self.handle:
            self.lib.probe_free(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def pointer(x: np.ndarray) -> ctypes.POINTER(ctypes.c_int8):
        return x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))

    def eval(self, x: np.ndarray) -> tuple[int, int, int]:
        score = ctypes.c_int32()
        latency = ctypes.c_int32()
        result = self.lib.probe_eval_vector(
            self.handle, self.pointer(x),
            ctypes.byref(score), ctypes.byref(latency),
        )
        if result < 0:
            raise RuntimeError("probe_eval_vector rejected its arguments")
        return int(score.value), int(result), int(latency.value)

    def reset(self):
        self.lib.probe_reset(self.handle)

    def step(self, beat: np.ndarray | None, tlast: bool = False) -> tuple[int, int]:
        score = ctypes.c_int32()
        pointer = self.pointer(beat) if beat is not None else None
        result = self.lib.probe_step(
            self.handle, int(beat is not None), pointer, int(tlast),
            ctypes.byref(score),
        )
        if result < 0:
            raise RuntimeError("probe_step rejected its arguments")
        return int(score.value), int(result)


def read_weights() -> tuple[np.ndarray, int, int]:
    blob = (ROOT / "artifacts" / "weights_int8.bin").read_bytes()
    magic, dim, _, _, bias, threshold = struct.unpack_from("<4sIffii", blob)
    if magic != b"PRB1" or dim != DIM or len(blob) != 24 + DIM:
        raise ValueError("Unexpected weights_int8.bin header or size")
    weights = np.frombuffer(blob[24:24 + dim], dtype=np.int8)
    return weights.astype(np.int64), bias, threshold


def reference(weights: np.ndarray, x: np.ndarray, bias: int) -> int:
    return int(weights @ x.astype(np.int64)) + bias


def default_library() -> Path:
    extension = "dylib" if platform.system() == "Darwin" else "so"
    return ROOT / "artifacts" / f"libprobe_sim.{extension}"


def check_canonical(probe: ProbeLib, weights: np.ndarray, bias: int, threshold: int):
    vectors = {
        "zero": np.zeros(DIM, dtype=np.int8),
        "all_positive": np.full(DIM, 127, dtype=np.int8),
        "all_negative": np.full(DIM, -128, dtype=np.int8),
        "alternating": np.tile(np.array([127, -128], dtype=np.int8), DIM // 2),
    }
    for name, x in vectors.items():
        expected = reference(weights, x, bias)
        score, trip, latency = probe.eval(x)
        assert score == expected, (name, "score", score, expected)
        assert trip == int(expected > threshold), (name, "trip", trip, expected)
        assert latency == POST_TLAST_EDGES, (name, "latency", latency)
        print(f"  {name:14s} score={score:8d} trip={trip} latency={latency} edges")


def check_timing(probe: ProbeLib, weights: np.ndarray, bias: int, threshold: int):
    # Choose a vector that trips so the one-cycle pulse is observable.
    x = np.full(DIM, 127, dtype=np.int8)
    expected = reference(weights, x, bias)
    assert expected > threshold
    probe.reset()
    for beat_index in range(BEATS):
        beat = x[16 * beat_index:16 * (beat_index + 1)]
        probe.step(beat, tlast=beat_index == BEATS - 1)
    observed = []
    for _ in range(POST_TLAST_EDGES + 1):
        _, trip = probe.step(None)
        observed.append(trip)
    assert observed == [0, 0, 0, 0, 1, 0], observed
    print(f"Timing: post-tlast trip pulses by edge = {observed}")


def check_consecutive(probe: ProbeLib, weights: np.ndarray, bias: int, threshold: int):
    probe.reset()
    vectors = [
        np.full(DIM, 127, dtype=np.int8),
        np.zeros(DIM, dtype=np.int8),
        np.full(DIM, -128, dtype=np.int8),
    ]
    observed_scores = []
    observed_trips = []
    for x in vectors:
        expected_score = reference(weights, x, bias)
        expected_trip = int(expected_score > threshold)
        score, trip, latency = probe.eval(x)
        assert score == expected_score, (score, expected_score)
        assert trip == expected_trip, (trip, expected_trip)
        assert latency == POST_TLAST_EDGES
        observed_scores.append(score)
        observed_trips.append(trip)
    print(f"Consecutive scores: {observed_scores}, trips: {observed_trips}")


def check_back_to_back(probe: ProbeLib, weights: np.ndarray, bias: int, threshold: int):
    # Three vectors streamed with no idle cycles: vector i+1's first beat
    # arrives on the cycle right after vector i's tlast. Each result lands
    # 5 edges after its own tlast capture, in the middle of the next
    # vector's stream. This is the accumulator reset path through the C ABI.
    probe.reset()
    vectors = [
        np.full(DIM, 127, dtype=np.int8),   # trips
        np.zeros(DIM, dtype=np.int8),       # does not trip
        np.full(DIM, -128, dtype=np.int8),  # does not trip
    ]
    expected = [reference(weights, x, bias) for x in vectors]
    stream_cycles = len(vectors) * BEATS
    total_cycles = stream_cycles + POST_TLAST_EDGES
    # Vector v's result edge is its tlast cycle plus the 5 pipeline edges.
    result_at = {v * BEATS + BEATS - 1 + POST_TLAST_EDGES: v
                 for v in range(len(vectors))}
    observed = {}
    pulses = []
    for cycle in range(total_cycles):
        if cycle < stream_cycles:
            v, b = divmod(cycle, BEATS)
            score, trip = probe.step(vectors[v][16 * b:16 * (b + 1)],
                                     tlast=(b == BEATS - 1))
        else:
            score, trip = probe.step(None)
        if trip:
            pulses.append((cycle, score))
        if cycle in result_at:
            observed[result_at[cycle]] = (score, trip)
    for v, (score, trip) in observed.items():
        assert score == expected[v], (v, "score", score, expected[v])
        assert trip == int(expected[v] > threshold), (v, "trip", trip)
    expected_pulses = [(v * BEATS + BEATS - 1 + POST_TLAST_EDGES, expected[v])
                       for v in range(len(vectors)) if expected[v] > threshold]
    assert pulses == expected_pulses, (pulses, expected_pulses)
    print(f"Back-to-back: {len(vectors)} vectors in {total_cycles} cycles, "
          f"results at cycles {sorted(result_at)}, "
          f"trip pulses at {[c for c, _ in pulses]}")


def check_random(probe: ProbeLib, weights: np.ndarray, bias: int, threshold: int,
                 count: int):
    rng = np.random.default_rng(42)
    mismatches = 0
    trip_count = 0
    started = time.perf_counter()

    # Batch the NumPy calculation, but call the C ABI separately for each
    # vector so every vector goes through the same drain path.
    batch_size = 256
    for start in range(0, count, batch_size):
        size = min(batch_size, count - start)
        xs = rng.integers(-128, 128, size=(size, DIM), dtype=np.int16).astype(np.int8)
        expected_scores = xs.astype(np.int64) @ weights + bias
        expected_trips = (expected_scores > threshold).astype(np.int8)

        for x, expected_score, expected_trip in zip(xs, expected_scores, expected_trips):
            score, trip, latency = probe.eval(x)
            expected_score = int(expected_score)
            expected_trip = int(expected_trip)
            if score != expected_score or trip != expected_trip:
                mismatches += 1
                if mismatches <= 5:
                    print(f"Mismatch at vector {start}: RTL=({score}, {trip}), "
                          f"NumPy=({expected_score}, {expected_trip})", file=sys.stderr)
            trip_count += trip
            assert latency == POST_TLAST_EDGES, latency

    elapsed = time.perf_counter() - started
    print(f"Random vectors: {count}, mismatches: {mismatches}, trips: {trip_count}")
    print(f"Elapsed: {elapsed:.3f}s ({count / elapsed:.0f} vectors/s)")
    assert mismatches == 0, f"{mismatches} mismatches"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=VECTOR_COUNT)
    parser.add_argument("--library", type=Path, default=None)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")

    library = args.library or default_library()
    if not library.exists():
        raise FileNotFoundError(f"Build the library first: {library}")

    weights, bias, threshold = read_weights()
    print(f"Library: {library}")
    print(f"Probe: dim={DIM}, beats={BEATS}, bias={bias}, threshold={threshold}")
    with ProbeLib(library) as probe:
        check_canonical(probe, weights, bias, threshold)
        check_timing(probe, weights, bias, threshold)
        check_consecutive(probe, weights, bias, threshold)
        check_back_to_back(probe, weights, bias, threshold)
        check_random(probe, weights, bias, threshold, args.count)
    print(f"PASS: 0 mismatches across {args.count} random INT8 vectors")
    print(f"Checkpoint: {TOTAL_CYCLES} cycles including tlast; "
          f"{POST_TLAST_EDGES} rising edges after tlast capture")


if __name__ == "__main__":
    main()
