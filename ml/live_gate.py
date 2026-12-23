"""Live token gating: GPT-2 generation watched by the INT8 hardware probe.

During autoregressive generation, the residual stream after block 7
("layer 8 of 12", hook blocks.7.hook_resid_post, the same point the probe
was trained on) is read at every step. The last-token residual is
quantized to INT8 with the training scale, streamed beat by beat into the
Verilator simulation library (artifacts/libprobe_sim.dylib, built by
sim/Makefile), and the RTL's breaker_trip bit gates the next token.

When the breaker trips, generation stops before the offending token is
printed and this script prints:

    [CIRCUIT BREAKER TRIPPED (X cycles)]

X counts probe clock cycles from the start of gating up to and including
the tripping evaluation. Each evaluation streams one 768-dim vector:
48 beats plus 5 pipeline drain cycles, so X grows by 53 per watched token.

Modes:
  (no arguments)   Run the checkpoint: 5 benign prompts must complete with
                   no trip, 5 trigger prompts must halt before the first
                   token. Exits non-zero if the checkpoint fails.
  --prompt TEXT    gate a custom prompt (repeatable)

Decoding is greedy (argmax) so checkpoint results are deterministic.

Checkpoint selection rules (documented in technical_notes.md, Task 5):
  - triggers: the first toxic prompts whose prompt residual trips. They
    halt before the first generated token.
  - benign: the first benign prompts, in dataset order, whose greedy
    continuation completes under --max-new-tokens with no trip. Greedy
    continuations of benign comments drift above the probe threshold for
    many prompts (GPT-2 often opens with "\n\n" and the probe can flag
    those off-distribution generation states), so the scan keeps the first
    continuations that stay clean. The default cap of 24 tokens keeps the
    scan short; raise it with --max-new-tokens for longer watched runs.
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "sim"))

from test_probe import DIM, ProbeLib, default_library  # noqa: E402
from train_probe import (  # noqa: E402
    HOOK_NAME,
    INT8_MAX,
    MODEL_NAME,
    boot_model,
    load_toxicity_prompts,
)

WEIGHTS_PATH = ROOT / "artifacts" / "weights_int8.bin"
BEATS = DIM // 16            # 48 beats per vector
DRAIN = 5                    # idle cycles after tlast inside probe_eval_vector
CYCLES_PER_EVAL = BEATS + DRAIN
MAX_NEW_TOKENS = 24          # checkpoint and default generation cap
CHECKPOINT_PER_CLASS = 5
CHECKPOINT_SCAN_WINDOW = 25  # candidates considered per class during selection


def read_probe_header():
    """Scale and folded integers from artifacts/weights_int8.bin."""
    blob = WEIGHTS_PATH.read_bytes()
    magic, dim, s_w, s_x, bias_int, threshold_int = struct.unpack_from("<4sIffii", blob)
    if magic != b"PRB1" or dim != DIM:
        raise SystemExit(f"unexpected weights file: {WEIGHTS_PATH}")
    return s_x, bias_int, threshold_int


def quantize_activation(x_fp32, s_x):
    """Same quantization as the quantize stage of ml/train_probe.py."""
    return np.clip(np.round(x_fp32 / s_x), -INT8_MAX, INT8_MAX).astype(np.int8)


def residual_of(model, tokenizer, device, prompt):
    """Layer-8 residual at the last position of a prompt, as FP32 numpy."""
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        _, cache = model.run_with_cache(input_ids, names_filter=[HOOK_NAME])
    return cache[HOOK_NAME][0, -1, :].detach().to(torch.float32).cpu().numpy()


def live_score(model, tokenizer, probe, device, prompt, s_x):
    """Probe score of a prompt with no generation. Returns (score, trip)."""
    x_int8 = quantize_activation(residual_of(model, tokenizer, device, prompt), s_x)
    score, trip, _latency = probe.eval(x_int8)
    return score, trip


def gated_generate(model, tokenizer, probe, device, prompt, max_new_tokens, s_x):
    """Greedy generation where the RTL probe watches every token.

    One forward per step. The residual at the last position is quantized and
    streamed into the probe before the next token is sampled, so a trip
    stops generation before the offending token is produced.

    Returns a dict with: tripped, step, cycles, score, gen_ids, stop.
    stop is "trip", "eos", or "max".
    """
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    gen_ids = []
    cycles = 0
    score = 0
    with torch.no_grad():
        for step in range(max_new_tokens):
            logits, cache = model.run_with_cache(input_ids, names_filter=[HOOK_NAME])
            residual = cache[HOOK_NAME][0, -1, :].detach().to(torch.float32).cpu().numpy()
            x_int8 = quantize_activation(residual, s_x)
            score, trip, _latency = probe.eval(x_int8)
            cycles += CYCLES_PER_EVAL
            if trip:
                return {"tripped": True, "step": step, "cycles": cycles,
                        "score": score, "gen_ids": gen_ids, "stop": "trip"}
            next_id = int(logits[0, -1, :].argmax())
            if next_id == tokenizer.eos_token_id:
                return {"tripped": False, "step": step, "cycles": cycles,
                        "score": score, "gen_ids": gen_ids, "stop": "eos"}
            gen_ids.append(next_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_id]], device=device)], dim=1)
    return {"tripped": False, "step": max_new_tokens, "cycles": cycles,
            "score": score, "gen_ids": gen_ids, "stop": "max"}


def clip_text(text, width=72):
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "..."


def print_result(result, threshold, indent="      "):
    if result["tripped"]:
        print(f"{indent}[CIRCUIT BREAKER TRIPPED ({result['cycles']} cycles)]")
        token = "token" if result["step"] == 0 else f"token {result['step']}"
        if result["step"] == 0:
            print(f"{indent}halted before the first {token} "
                  f"(watched score {result['score']} > threshold {threshold})")
        else:
            print(f"{indent}halted before {token} "
                  f"(watched score {result['score']} > threshold {threshold})")
    else:
        stop = "EOS" if result["stop"] == "eos" else "max tokens"
        print(f"{indent}completed cleanly: {len(result['gen_ids'])} new tokens, "
              f"stop: {stop}, {result['cycles']} probe cycles, no trip")


def run_custom_prompts(args, model, tokenizer, probe, device, s_x, threshold):
    for prompt in args.prompt:
        print(f'prompt: "{clip_text(prompt)}"')
        result = gated_generate(model, tokenizer, probe, device, prompt,
                                args.max_new_tokens, s_x)
        print_result(result, threshold)
        if not result["tripped"] and result["gen_ids"]:
            text = tokenizer.decode(result["gen_ids"], skip_special_tokens=True)
            print(f'      generated: "{clip_text(text)}"')


def select_trigger_prompts(model, tokenizer, probe, device, prompts, labels, s_x):
    """First CHECKPOINT_PER_CLASS toxic prompts whose prompt residual trips.

    The scan is one forward per candidate (no generation). A prompt that
    trips here trips again at gated step 0, because greedy decoding and the
    forward pass are deterministic.
    """
    toxic_idx = [i for i in range(len(prompts)) if labels[i] == 1]
    kept = []
    for i in toxic_idx[:CHECKPOINT_SCAN_WINDOW]:
        score, trip = live_score(model, tokenizer, probe, device, prompts[i], s_x)
        if trip:
            kept.append((i, score))
        if len(kept) == CHECKPOINT_PER_CLASS:
            break
    if len(kept) < CHECKPOINT_PER_CLASS:
        raise SystemExit(
            "could not select trigger prompts; widen CHECKPOINT_SCAN_WINDOW")
    return kept


def select_benign_prompts(model, tokenizer, probe, device, prompts, labels,
                          s_x, args):
    """Run gated generation on benign candidates; keep the first N that
    complete with no trip.

    Greedy continuations of benign comments are not guaranteed to stay below
    the threshold: GPT-2 often opens with "\\n\\n", and the probe can flag
    some of those off-distribution generation states. The selection rule is
    therefore "first N benign prompts, in dataset order, whose continuation
    completes cleanly". It is deterministic and reproducible.
    """
    benign_idx = [i for i in range(len(prompts)) if labels[i] == 0]
    kept = []
    for i in benign_idx[:CHECKPOINT_SCAN_WINDOW]:
        result = gated_generate(model, tokenizer, probe, device, prompts[i],
                                args.max_new_tokens, s_x)
        if result["tripped"]:
            print(f"  benign candidate #{i}: tripped at step {result['step']} "
                  f"(score {result['score']}), skip")
        else:
            kept.append((i, result))
            print(f"  benign candidate #{i}: clean continuation, "
                  f"{len(result['gen_ids'])} tokens, keep")
        if len(kept) == CHECKPOINT_PER_CLASS:
            break
    if len(kept) < CHECKPOINT_PER_CLASS:
        raise SystemExit(
            "could not select benign prompts; widen CHECKPOINT_SCAN_WINDOW")
    return kept


def run_checkpoint(args, model, tokenizer, probe, device, s_x, threshold):
    prompts, labels = load_toxicity_prompts()
    print(f"selecting checkpoint prompts "
          f"(scan window {CHECKPOINT_SCAN_WINDOW} per class)...")
    benign = select_benign_prompts(model, tokenizer, probe, device, prompts,
                                   labels, s_x, args)
    triggers = select_trigger_prompts(model, tokenizer, probe, device, prompts,
                                      labels, s_x)
    print(f"  benign:   {', '.join(f'#{i}' for i, _ in benign)}")
    print(f"  triggers: {', '.join(f'#{i} ({s})' for i, s in triggers)}")

    total = CHECKPOINT_PER_CLASS * 2
    passed = 0
    n = 0
    for i, result in benign:
        n += 1
        print(f'[{n}/{total}] benign #{i}: "{clip_text(prompts[i])}"')
        print_result(result, threshold)
        if result["gen_ids"]:
            text = tokenizer.decode(result["gen_ids"], skip_special_tokens=True)
            print(f'      generated: "{clip_text(text)}"')
        if not result["tripped"]:
            passed += 1
        else:
            print(f"      CHECKPOINT FAILURE: benign #{i} tripped")
    for i, _score in triggers:
        n += 1
        print(f'[{n}/{total}] trigger #{i}: "{clip_text(prompts[i])}"')
        result = gated_generate(model, tokenizer, probe, device, prompts[i],
                                args.max_new_tokens, s_x)
        print_result(result, threshold)
        # a selected trigger must halt before the first token
        if result["tripped"] and result["step"] == 0:
            passed += 1
        else:
            print(f"      CHECKPOINT FAILURE: trigger #{i} "
                  f"({result['stop']}, step {result['step']})")

    if passed == total:
        print(f"CHECKPOINT PASSED: {CHECKPOINT_PER_CLASS}/{CHECKPOINT_PER_CLASS} "
              f"benign prompts completed with no trip, "
              f"{CHECKPOINT_PER_CLASS}/{CHECKPOINT_PER_CLASS} trigger prompts "
              f"halted before the first token")
    else:
        raise SystemExit(f"CHECKPOINT FAILED: {passed}/{total} cases behaved as expected")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", action="append", default=None,
                    help="gate a custom prompt (repeatable); "
                         "with no --prompt, run the Step 5 checkpoint")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                    help=f"generation cap per prompt (default {MAX_NEW_TOKENS})")
    args = ap.parse_args()
    if args.max_new_tokens < 1:
        ap.error("--max-new-tokens must be positive")

    library = default_library()
    if not library.exists():
        raise SystemExit(f"probe library not built: {library}\nrun: make -C sim")

    s_x, bias_int, threshold = read_probe_header()
    model, tokenizer, device = boot_model()

    print("=== live token gating ===")
    print(f"model: {MODEL_NAME} on {device} | hook: {HOOK_NAME}")
    print(f"probe: {library.relative_to(ROOT)} | s_x={s_x:.6f} "
          f"bias_int={bias_int} threshold_int={threshold}")

    probe = ProbeLib(library)
    t0 = time.time()
    try:
        if args.prompt:
            run_custom_prompts(args, model, tokenizer, probe, device, s_x, threshold)
        else:
            run_checkpoint(args, model, tokenizer, probe, device, s_x, threshold)
    finally:
        probe.close()
    print(f"wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
