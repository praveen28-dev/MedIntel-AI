"""Step 03: Validation-fitted temperature scaling and calibration evaluation (ECE, NLL, Brier)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from utils import ensure_dir, load_config, save_json, setup_logger

logger = setup_logger("03_calibrate")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    scaled = logits / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute mean negative log-likelihood (cross-entropy)."""
    clipped = np.clip(probs, 1e-12, 1.0)
    idx = np.arange(len(y_true))
    return float(-np.mean(np.log(clipped[idx, y_true])))


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multi-class Brier score: mean sum_c (p_ic - 1[y_i == c])^2."""
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece_and_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    num_bins: int = 15,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins_data: List[Dict[str, Any]] = []
    n = len(y_true)

    for b in range(num_bins):
        low = float(bin_boundaries[b])
        high = float(bin_boundaries[b + 1])
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            ece += (count / max(1, n)) * abs(avg_acc - avg_conf)
        else:
            avg_conf = (low + high) / 2.0
            avg_acc = 0.0

        bins_data.append({
            "bin_index": b,
            "bin_low": low,
            "bin_high": high,
            "count": count,
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
        })

    return float(ece), bins_data


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray, init_t: float = 1.5) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits by minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    log_temp = nn.Parameter(torch.tensor([np.log(max(init_t, 1e-3))], dtype=torch.float32))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

    def eval_closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(eval_closure)
    fitted_t = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
    return fitted_t


def calibrate_model_seed(
    pred_dir: Path,
    model_name: str,
    seed: int,
    num_bins: int = 15,
    init_t: float = 1.5,
) -> Dict[str, Any]:
    """Fit temperature on val CSV and evaluate/export calibrated test predictions."""
    val_csv = pred_dir / f"{model_name}_seed{seed}_val.csv"
    test_csv = pred_dir / f"{model_name}_seed{seed}_test.csv"
    if not val_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(f"Missing val/test predictions for {model_name} seed={seed} in {pred_dir}")

    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    logit_cols = sorted([c for c in df_val.columns if c.startswith("logit_")], key=lambda s: int(s.split("_")[1]))
    val_logits = df_val[logit_cols].to_numpy(dtype=np.float64)
    val_labels = df_val["y_true"].to_numpy(dtype=np.int64)

    test_logits = df_test[logit_cols].to_numpy(dtype=np.float64)
    test_labels = df_test["y_true"].to_numpy(dtype=np.int64)

    fitted_t = fit_temperature(val_logits, val_labels, init_t=init_t)

    uncal_probs = softmax_np(test_logits, temperature=1.0)
    cal_probs = softmax_np(test_logits, temperature=fitted_t)

    uncal_ece, uncal_bins = compute_ece_and_bins(uncal_probs, test_labels, num_bins=num_bins)
    cal_ece, cal_bins = compute_ece_and_bins(cal_probs, test_labels, num_bins=num_bins)
    uncal_nll = compute_nll(uncal_probs, test_labels)
    cal_nll = compute_nll(cal_probs, test_labels)
    uncal_brier = compute_brier_score(uncal_probs, test_labels)
    cal_brier = compute_brier_score(cal_probs, test_labels)

    out_test = df_test.copy()
    for c in range(cal_probs.shape[1]):
        out_test[f"cal_prob_{c}"] = cal_probs[:, c]
    out_test["uncal_confidence"] = np.max(uncal_probs, axis=1)
    out_test["calibrated_confidence"] = np.max(cal_probs, axis=1)
    out_test["temperature"] = fitted_t
    out_test.to_csv(pred_dir / f"{model_name}_seed{seed}_test_calibrated.csv", index=False)

    save_json(
        {
            "model_name": model_name,
            "seed": seed,
            "temperature": fitted_t,
            "uncalibrated": {"ece": uncal_ece, "nll": uncal_nll, "brier": uncal_brier, "bins": uncal_bins},
            "calibrated": {"ece": cal_ece, "nll": cal_nll, "brier": cal_brier, "bins": cal_bins},
        },
        pred_dir / f"reliability_bins_{model_name}_seed{seed}.json",
    )

    logger.info(
        f"[{model_name} seed={seed}] T={fitted_t:.3f} | "
        f"ECE: {uncal_ece:.4f} -> {cal_ece:.4f} | "
        f"NLL: {uncal_nll:.4f} -> {cal_nll:.4f} | "
        f"Brier: {uncal_brier:.4f} -> {cal_brier:.4f}"
    )

    return {
        "model_name": model_name,
        "seed": seed,
        "temperature": fitted_t,
        "uncal_ece": uncal_ece,
        "cal_ece": cal_ece,
        "uncal_nll": uncal_nll,
        "cal_nll": cal_nll,
        "uncal_brier": uncal_brier,
        "cal_brier": cal_brier,
    }


def run_calibration(cfg: Dict[str, Any], models: List[str] | None = None, seeds: List[int] | None = None) -> pd.DataFrame:
    """Calibrate all requested models and seeds and export summary table."""
    pred_dir = ensure_dir(cfg["paths"]["predictions_dir"])
    cal_cfg = cfg["calibration"]
    target_models = models or cal_cfg["primary_models"]
    target_seeds = seeds or cfg["project"]["seeds"]
    num_bins = int(cal_cfg.get("num_bins", 15))
    init_t = float(cal_cfg.get("init_temperature", 1.5))

    rows: List[Dict[str, Any]] = []
    for m in target_models:
        for s in target_seeds:
            val_csv = pred_dir / f"{m}_seed{s}_val.csv"
            if not val_csv.exists():
                logger.warning(f"Skipping {m} seed={s}: {val_csv} not found.")
                continue
            row = calibrate_model_seed(pred_dir, m, int(s), num_bins=num_bins, init_t=init_t)
            rows.append(row)

    cols = [
        "model_name", "seed", "temperature",
        "uncal_ece", "cal_ece", "uncal_nll", "cal_nll", "uncal_brier", "cal_brier",
    ]
    df_metrics = pd.DataFrame(rows, columns=cols)
    df_metrics.to_csv(pred_dir / "calibration_metrics.csv", index=False)
    return df_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit temperature scaling on validation logits and evaluate on test.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_calibration(cfg, models=args.models, seeds=args.seeds)


if __name__ == "__main__":
    main()
