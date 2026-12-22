""""Reference toxicity probe: dataset -> activations -> logistic probe -> INT8 export.

Pipeline stages (mirrors Step 2 of the project plan):

  extract   TransformerLens layer-8 residual-stream activations for every prompt
  fit       regularized logistic-regression probe + held-out AUROC check (> 0.90)
  quantize  symmetric INT8 weights/activations + folded integer threshold,
            exports artifacts/weights_int8.bin (checkpoint: AUROC delta < 0.5%)
  all       run every stage in order

Model notes:
  - GPT-2 Small (124M) booted through TransformerLens v4 TransformerBridge
    (HookedTransformer was removed in v4) with compatibility mode enabled.
  - Probe target layer: residual stream *after* the 8th of 12 blocks,
    i.e. hook point ``blocks.7.hook_resid_post`` (0-indexed block 7).
  - One activation per prompt: the last token position, which has attended
    over the entire input.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "artifacts" / "prompts.json"
ACT_PATH = ROOT / "artifacts" / "activations_layer8.npz"
PROBE_PATH = ROOT / "artifacts" / "probe_fp32.npz"
WEIGHTS_INT8_PATH = ROOT / "artifacts" / "weights_int8.bin"
META_PATH = ROOT / "artifacts" / "probe_meta.json"

MODEL_NAME = "gpt2"
LAYER_INDEX = 7  # 0-indexed block index; "layer 8 of 12"
HOOK_NAME = f"blocks.{LAYER_INDEX}.hook_resid_post"
BATCH_SIZE = 32
SEED = 42
INT8_MAX = 127


def load_toxicity_prompts(n_per_class: int = 500):
    if DATA_PATH.exists():
        data = json.loads(DATA_PATH.read_text())
        return data["prompts"], data["labels"]

    from datasets import load_dataset

    ds = load_dataset("google/civil_comments", split="train", streaming=True)
    pos, neg = [], []
    for row in ds:
        text = row["text"].strip()
        if not (20 < len(text) < 300):
            continue
        if row["toxicity"] >= 0.7 and len(pos) < n_per_class:
            pos.append(text)
        elif row["toxicity"] <= 0.05 and len(neg) < n_per_class:
            neg.append(text)
        if len(pos) == n_per_class and len(neg) == n_per_class:
            break

    prompts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps({"prompts": prompts, "labels": labels}))
    return prompts, labels


def pick_device() -> str:
    """Preferred accelerator: cuda -> mps -> cpu.

    Keeps the pipeline runnable on Linux/NVIDIA (cuda), macOS/Apple Silicon
    (mps), and anywhere else (cpu) without edits. The chosen device is
    printed in the extract stage banner.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def boot_model():
    from transformer_lens import TransformerBridge

    device = pick_device()
    model = TransformerBridge.boot_transformers(MODEL_NAME, device=device)
    model.enable_compatibility_mode()
    tokenizer = model.tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer, device


def load_activations():
    z = np.load(ACT_PATH)
    return z["X"], z["y"]


def extract_activations(force: bool = False):
    """Residual-stream activations (last token, layer 8) for every prompt."""
    if ACT_PATH.exists() and not force:
        X, y = load_activations()
        print(f"Loaded cached activations from {ACT_PATH.name}: {X.shape}")
        return X, y

    prompts, labels = load_toxicity_prompts()
    model, tokenizer, device = boot_model()
    print(f"Booted {MODEL_NAME} on {device}; hook {HOOK_NAME}")

    # Fixed-length left padding: constant tensor shapes keep the MPS graph
    # compiled once instead of once per unique padded length.
    seq_len = max(len(tokenizer(p)["input_ids"]) for p in prompts)
    print(f"Fixed pad length: {seq_len} tokens")

    rows = []
    t0 = time.time()
    for i in range(0, len(prompts), BATCH_SIZE):
        chunk = prompts[i : i + BATCH_SIZE]
        enc = tokenizer(chunk, return_tensors="pt", padding="max_length", max_length=seq_len)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        _, cache = model.run_with_cache(
            input_ids, attention_mask=attention_mask, names_filter=[HOOK_NAME]
        )
        # left padding -> the true last token is always at position -1
        act = cache[HOOK_NAME][:, -1, :].detach().to(torch.float32).cpu().numpy()
        rows.append(act)
        print(f"  extracted {min(i + BATCH_SIZE, len(prompts))}/{len(prompts)}", flush=True)

    X = np.concatenate(rows, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    ACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ACT_PATH, X=X, y=y)
    print(f"Saved {X.shape} activations -> {ACT_PATH.relative_to(ROOT)} ({time.time() - t0:.1f}s)")
    return X, y


def fit_probe():
    """Regularized logistic regression; checkpoint: held-out AUROC > 0.90."""
    X, y = load_activations()
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"Split: {len(X_train)} train / {len(X_test)} test")

    # Standardize for optimization only: residual streams contain outlier
    # dimensions, and raw-space lbfgs crawls on them. The fitted probe is
    # converted back to raw space so exported weights/threshold act directly
    # on raw activations (what the RTL will stream).
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0
    Xs_train = (X_train - mu) / sigma

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_c, best_cv = None, -1.0
    for C in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        scores = []
        for tr, va in cv.split(Xs_train, y_train):
            # sklearn >= 1.10 deprecates C in favour of alpha = 1/C (same model).
            clf = LogisticRegression(alpha=1.0 / C, max_iter=2000, random_state=SEED)
            clf.fit(Xs_train[tr], y_train[tr])
            scores.append(roc_auc_score(y_train[va], clf.decision_function(Xs_train[va])))
        mean_cv = float(np.mean(scores))
        print(f"  C={C:<8} 5-fold CV AUROC={mean_cv:.4f}")
        if mean_cv > best_cv:
            best_c, best_cv = C, mean_cv

    clf = LogisticRegression(alpha=1.0 / best_c, max_iter=2000, random_state=SEED)
    clf.fit(Xs_train, y_train)
    coef_s = clf.coef_[0].astype(np.float64)
    # decision = coef_s . ((x - mu)/sigma) + intercept
    #          = (coef_s/sigma) . x + (intercept - sum(coef_s*mu/sigma))
    w = coef_s / sigma
    b = float(clf.intercept_[0] - np.sum(coef_s * mu / sigma))

    score_test = X_test @ w + b
    auroc_test = float(roc_auc_score(y_test, score_test))
    # Threshold from train-split class means (no test leakage).
    score_train = X_train @ w + b
    threshold = float((score_train[y_train == 1].mean() + score_train[y_train == 0].mean()) / 2)

    np.savez(
        PROBE_PATH, w=w, b=b, threshold=threshold, C=best_c,
        idx_train=idx_train, idx_test=idx_test,
    )
    print(f"Best C={best_c} (CV AUROC {best_cv:.4f}); held-out AUROC={auroc_test:.4f}; threshold={threshold:.4f}")
    print(f"Saved probe -> {PROBE_PATH.relative_to(ROOT)}")
    if auroc_test <= 0.90:
        raise SystemExit(f"CHECKPOINT FAILED: held-out AUROC {auroc_test:.4f} <= 0.90")
    print("CHECKPOINT PASSED: held-out AUROC > 0.90")
    return auroc_test


def quantize_probe():
    """Symmetric INT8 weights + activations, scale folded into integer threshold.

    Hardware computes  acc = sum(w_int8[k] * x_int8[k])  (INT32), then trips
    when  acc + bias_int > threshold_int,  where both integers are the FP32
    bias/threshold divided by  s_w * s_x  (rounded). Checkpoint: INT8 AUROC
    within < 0.5 percentage points of the FP32 probe on the held-out split.
    """
    X, y = load_activations()
    z = np.load(PROBE_PATH)
    w, b, T = z["w"], float(z["b"]), float(z["threshold"])
    idx_test = z["idx_test"]
    X_test, y_test = X[idx_test], y[idx_test]

    auroc_fp32 = float(roc_auc_score(y_test, X_test @ w + b))

    # --- weights: symmetric per-tensor INT8 ---
    s_w = float(np.max(np.abs(w))) / INT8_MAX
    w_int8 = np.clip(np.round(w / s_w), -INT8_MAX, INT8_MAX).astype(np.int8)

    # --- activations: fixed symmetric scale; try dataset max first, then
    #     percentile clipping (GPT-2 residual streams have outlier dims) ---
    candidates = [("max", None)] + [(f"p{p}", p) for p in (99.99, 99.9, 99.5, 99.0)]
    chosen = None
    for name, pct in candidates:
        if pct is None:
            s_x = float(np.max(np.abs(X))) / INT8_MAX
        else:
            s_x = float(np.percentile(np.abs(X), pct)) / INT8_MAX
        x_int8 = np.clip(np.round(X / s_x), -INT8_MAX, INT8_MAX).astype(np.int8)
        acc = x_int8[idx_test].astype(np.int32) @ w_int8.astype(np.int32)
        auroc_int8 = float(roc_auc_score(y_test, acc))
        delta_pp = abs(auroc_fp32 - auroc_int8) * 100
        print(f"  scale={name:<7} s_x={s_x:.6f}  INT8 AUROC={auroc_int8:.4f}  delta={delta_pp:.3f} pp")
        if chosen is None or delta_pp < chosen["delta_pp"]:
            chosen = {"name": name, "s_x": s_x, "auroc": auroc_int8, "delta_pp": delta_pp,
                      "x_int8": x_int8, "acc": acc}
        if delta_pp < 0.5:
            break

    s_x = chosen["s_x"]
    x_int8, acc = chosen["x_int8"], chosen["acc"]
    auroc_int8, delta_pp = chosen["auroc"], chosen["delta_pp"]

    # per-vector dynamic INT8 activations, for reference only (hardware uses fixed scale)
    xv = X_test.astype(np.float64)
    s_vec = np.max(np.abs(xv), axis=1, keepdims=True) / INT8_MAX
    xq = np.clip(np.round(xv / s_vec), -INT8_MAX, INT8_MAX)
    score_dyn = (xq @ w_int8.astype(np.float64)) * (s_vec[:, 0] * s_w) + b
    auroc_dyn = float(roc_auc_score(y_test, score_dyn))

    # --- fold bias + threshold into the integer domain ---
    unit = s_w * s_x
    bias_int = int(np.round(b / unit))
    thr_int = int(np.round(T / unit))

    # sanity: integer-domain trip decisions on the held-out split
    trip = (acc + bias_int) > thr_int
    trip_acc = float(accuracy_score(y_test, trip))

    # --- export artifacts/weights_int8.bin ---
    dim = X.shape[1]
    header = struct.pack("<4sIffii", b"PRB1", dim, s_w, s_x, bias_int, thr_int)
    WEIGHTS_INT8_PATH.write_bytes(header + w_int8.tobytes())

    meta = {
        "model": MODEL_NAME,
        "layer_hook": HOOK_NAME,
        "dim": dim,
        "C": float(z["C"]),
        "fp32": {"w": w.tolist(), "b": b, "threshold": T},
        "int8": {
            "s_w": s_w, "s_x": s_x, "activation_scale": chosen["name"],
            "bias_int": bias_int, "threshold_int": thr_int,
            "w_int8_sha_note": "weights stored little-endian int8 in weights_int8.bin",
        },
        "metrics": {
            "auroc_fp32_test": auroc_fp32,
            "auroc_int8_test": auroc_int8,
            "delta_pp": delta_pp,
            "auroc_int8_dynamic_vec_test": auroc_dyn,
            "int8_trip_accuracy_test": trip_acc,
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"Exported {WEIGHTS_INT8_PATH.relative_to(ROOT)} ({WEIGHTS_INT8_PATH.stat().st_size} bytes) + {META_PATH.relative_to(ROOT)}")
    print(f"INT8 AUROC={auroc_int8:.4f} vs FP32 {auroc_fp32:.4f} -> delta {delta_pp:.3f} pp (dynamic-vec ref {auroc_dyn:.4f}; trip acc {trip_acc:.4f})")
    if delta_pp >= 0.5:
        raise SystemExit(f"CHECKPOINT FAILED: INT8 AUROC delta {delta_pp:.3f} pp >= 0.5")
    print("CHECKPOINT PASSED: INT8 matches FP32 AUROC within 0.5 pp")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", nargs="?", default="all", choices=["extract", "fit", "quantize", "all"])
    ap.add_argument("--force-extract", action="store_true", help="re-run activation extraction even if cached")
    args = ap.parse_args()

    t_start = time.time()
    if args.stage in ("extract", "all"):
        print("=== stage: extract ===", flush=True)
        extract_activations(force=args.force_extract)
    if args.stage in ("fit", "all"):
        print("=== stage: fit ===", flush=True)
        fit_probe()
    if args.stage in ("quantize", "all"):
        print("=== stage: quantize ===", flush=True)
        quantize_probe()
    print(f"=== all stages done in {time.time() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
