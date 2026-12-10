"""Step 04: Grad-CAM heatmaps, intracranial attention overlap (X), deletion/insertion AUC, and 3x3 grid."""

from __future__ import annotations

import argparse
import gc
import importlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from utils import ensure_dir, get_device, load_config, load_rgb_image, save_json, setup_logger

logger = setup_logger("04_gradcam")


def otsu_brain_mask(gray_img: np.ndarray) -> np.ndarray:
    """Compute binary intracranial foreground mask from a [0, 255] grayscale MRI slice."""
    flat = gray_img.astype(np.uint8).ravel()
    hist = np.bincount(flat, minlength=256).astype(np.float64)
    total = flat.size
    if total == 0:
        return np.ones_like(gray_img, dtype=bool)

    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    best_thresh = 0

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            best_thresh = t

    mask = gray_img > max(best_thresh, 5)
    if np.sum(mask) == 0:
        return np.ones_like(gray_img, dtype=bool)
    return mask


def compute_intracranial_overlap(heatmap: np.ndarray, brain_mask: np.ndarray) -> float:
    """Compute fraction of Grad-CAM energy inside the intracranial brain mask (X in [0, 1])."""
    h_pos = np.maximum(heatmap, 0.0)
    total_energy = float(np.sum(h_pos))
    if total_energy <= 1e-12:
        return 0.0
    inside_energy = float(np.sum(h_pos[brain_mask]))
    return float(np.clip(inside_energy / total_energy, 0.0, 1.0))


def compute_3x3_grid_summary(heatmap: np.ndarray) -> Tuple[Dict[str, float], str]:
    """Summarize Grad-CAM energy across a 3x3 positional grid."""
    h_pos = np.maximum(heatmap, 0.0)
    total = float(np.sum(h_pos))
    h_norm = (h_pos / total) if total > 1e-12 else np.zeros_like(h_pos)

    H, W = h_norm.shape
    row_bounds = [0, H // 3, (2 * H) // 3, H]
    col_bounds = [0, W // 3, (2 * W) // 3, W]
    row_names = ["top", "mid", "bottom"]
    col_names = ["left", "center", "right"]

    grid_scores: Dict[str, float] = {}
    for r_idx, r_name in enumerate(row_names):
        for c_idx, c_name in enumerate(col_names):
            region = h_norm[row_bounds[r_idx] : row_bounds[r_idx + 1], col_bounds[c_idx] : col_bounds[c_idx + 1]]
            grid_scores[f"{r_name}-{c_name}"] = float(np.sum(region))

    top_regions = sorted(grid_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
    summary_str = ", ".join(f"{name}: {val:.2f}" for name, val in top_regions)
    return grid_scores, summary_str


class GradCAM:
    """Minimal, hook-based Grad-CAM extractor for PyTorch CNNs."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        # Disable in-place ReLU to avoid PyTorch BackwardHook + inplace view RuntimeError (e.g., VGG16 features[29])
        for mod in model.modules():
            if isinstance(mod, nn.ReLU) and mod.inplace:
                mod.inplace = False
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
        ]

    def _save_activation(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_tensor_grad)

    def _save_tensor_grad(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> Tuple[np.ndarray, int, np.ndarray]:
        """Generate normalized [0, 1] Grad-CAM heatmap matching input HxW."""
        self.model.eval()
        # Ensure gradients flow even if earlier feature layers are frozen (e.g., vgg16_frozen)
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(inp)
        probs = torch.softmax(logits, dim=1)
        if target_class is None:
            target_class = int(torch.argmax(probs, dim=1).item())

        self.model.zero_grad(set_to_none=True)
        score = logits[0, target_class]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        c_min, c_max = float(np.min(cam_np)), float(np.max(cam_np))
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np, target_class, probs[0].detach().cpu().numpy()


def find_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Resolve the final convolutional layer for Grad-CAM."""
    if model_name in ("vgg16_frozen", "vgg16_finetuned", "baseline_cnn"):
        last_conv: Optional[nn.Module] = None
        for m in model.features.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is not None:
            return last_conv
    if model_name == "resnet50":
        return model.layer4[-1].conv3
    raise ValueError(f"Cannot resolve Grad-CAM target layer for {model_name}")


@torch.no_grad()
def compute_faithfulness_aucs(
    model: nn.Module,
    input_tensor: torch.Tensor,
    heatmap: np.ndarray,
    target_class: int,
    steps: int = 10,
) -> Tuple[float, float]:
    """Compute Deletion AUC (lower is better) and Insertion AUC (higher is better)."""
    model.eval()
    device = input_tensor.device
    _, C, H, W = input_tensor.shape
    total_pixels = H * W
    order = np.argsort(-heatmap.ravel())  # descending importance
    fractions = np.linspace(0.0, 1.0, steps + 1)

    baseline = torch.zeros_like(input_tensor)
    del_scores: List[float] = []
    ins_scores: List[float] = []

    for frac in fractions:
        k = int(round(frac * total_pixels))
        mask = np.zeros(total_pixels, dtype=np.float32)
        if k > 0:
            mask[order[:k]] = 1.0
        mask_t = torch.tensor(mask.reshape(1, 1, H, W), device=device)

        # Deletion: mask out top-k important pixels
        del_inp = input_tensor * (1.0 - mask_t) + baseline * mask_t
        del_prob = float(torch.softmax(model(del_inp), dim=1)[0, target_class].item())
        del_scores.append(del_prob)

        # Insertion: reveal top-k important pixels from blank baseline
        ins_inp = baseline * (1.0 - mask_t) + input_tensor * mask_t
        ins_prob = float(torch.softmax(model(ins_inp), dim=1)[0, target_class].item())
        ins_scores.append(ins_prob)

    del_auc = float(np.clip(np.trapezoid(del_scores, fractions) if hasattr(np, "trapezoid") else np.trapz(del_scores, fractions), 0.0, 1.0))
    ins_auc = float(np.clip(np.trapezoid(ins_scores, fractions) if hasattr(np, "trapezoid") else np.trapz(ins_scores, fractions), 0.0, 1.0))
    return del_auc, ins_auc


def save_overlay_image(
    orig_rgb: Image.Image,
    heatmap: np.ndarray,
    out_path: Path,
    title: str = "",
) -> None:
    """Save MRI + Grad-CAM overlay image."""
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=150)
    ax.imshow(orig_rgb)
    ax.imshow(heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=8)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_gradcam_for_model(
    cfg: Dict[str, Any],
    model_name: str,
    seed: int,
) -> Dict[str, Any]:
    """Run Grad-CAM faithfulness and spatial overlap evaluation on test.csv."""
    train_mod = importlib.import_module("02_train_models")
    device = get_device()
    num_classes = len(cfg["data"]["classes"])
    classes = cfg["data"]["classes"]
    image_size = cfg["data"]["image_size"]
    model_cfg = cfg["training"]["model_params"][model_name]

    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / f"{model_name}_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = train_mod.build_model(model_name, num_classes=num_classes, model_cfg=model_cfg, pretrained=False).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    del ckpt
    gc.collect()
    model.eval()

    target_layer = find_target_layer(model, model_name)
    cam_extractor = GradCAM(model, target_layer)
    eval_tfm = train_mod.build_transforms(cfg, is_train=False)

    df_test = pd.read_csv(Path(cfg["paths"]["splits_dir"]) / "test.csv")
    gradcam_dir = ensure_dir(cfg["paths"]["gradcam_dir"])
    vis_dir = ensure_dir(gradcam_dir / f"overlays_{model_name}_seed{seed}")
    steps = int(cfg["gradcam"].get("faithfulness_steps", 10))
    vis_limit = int(cfg["gradcam"].get("sample_vis_count", 8))

    rows: List[Dict[str, Any]] = []
    saved_correct = 0
    saved_wrong = 0

    try:
        for _, row in df_test.iterrows():
            rgb_img = load_rgb_image(row["image_path"], image_size)
            gray_np = np.asarray(rgb_img.convert("L"), dtype=np.uint8)
            brain_mask = otsu_brain_mask(gray_np)

            inp_t = eval_tfm(rgb_img).unsqueeze(0).to(device)
            heatmap, pred_cls, _ = cam_extractor.generate(inp_t)
            overlap_x = compute_intracranial_overlap(heatmap, brain_mask)
            _, grid_str = compute_3x3_grid_summary(heatmap)
            del_auc, ins_auc = compute_faithfulness_aucs(model, inp_t, heatmap, pred_cls, steps=steps)

            y_true = int(row["label_idx"])
            is_correct = int(pred_cls == y_true)

            overlay_path = ""
            if (is_correct and saved_correct < vis_limit // 2) or (not is_correct and saved_wrong < vis_limit // 2):
                tag = "correct" if is_correct else "misclassified"
                out_png = vis_dir / f"{row['case_id']}_{tag}.png"
                title = f"{row['case_id']} | T:{classes[y_true][:8]} P:{classes[pred_cls][:8]} | X={overlap_x:.2f}"
                save_overlay_image(rgb_img, heatmap, out_png, title=title)
                overlay_path = str(out_png.as_posix())
                if is_correct:
                    saved_correct += 1
                else:
                    saved_wrong += 1

            rows.append({
                "case_id": row["case_id"],
                "patient_id": row["patient_id"],
                "y_true": y_true,
                "y_pred": pred_cls,
                "correct": is_correct,
                "intracranial_overlap": overlap_x,
                "deletion_auc": del_auc,
                "insertion_auc": ins_auc,
                "gradcam_grid_summary": grid_str,
                "overlay_path": overlay_path,
            })
    finally:
        cam_extractor.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_out = pd.DataFrame(rows)
    out_csv = gradcam_dir / f"{model_name}_seed{seed}_gradcam.csv"
    df_out.to_csv(out_csv, index=False)

    summary = {
        "model_name": model_name,
        "seed": seed,
        "n_cases": int(len(df_out)),
        "mean_intracranial_overlap": float(df_out["intracranial_overlap"].mean()),
        "std_intracranial_overlap": float(df_out["intracranial_overlap"].std(ddof=1)) if len(df_out) > 1 else 0.0,
        "mean_deletion_auc": float(df_out["deletion_auc"].mean()),
        "mean_insertion_auc": float(df_out["insertion_auc"].mean()),
    }
    logger.info(
        f"[{model_name} seed={seed}] X={summary['mean_intracranial_overlap']:.3f} | "
        f"Del-AUC={summary['mean_deletion_auc']:.3f} | Ins-AUC={summary['mean_insertion_auc']:.3f}"
    )
    return summary


def run_gradcam(cfg: Dict[str, Any], models: Optional[List[str]] = None, seeds: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """Run Grad-CAM across requested models and seeds."""
    target_models = models or cfg["gradcam"]["models"]
    target_seeds = seeds or cfg["project"]["seeds"]
    summaries: List[Dict[str, Any]] = []

    for m in target_models:
        for s in target_seeds:
            ckpt = Path(cfg["paths"]["checkpoints_dir"]) / f"{m}_seed{s}.pt"
            if not ckpt.exists():
                logger.warning(f"Skipping {m} seed={s}: checkpoint missing.")
                continue
            summaries.append(run_gradcam_for_model(cfg, m, int(s)))

    save_json(summaries, Path(cfg["paths"]["gradcam_dir"]) / "gradcam_summary.json")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Grad-CAM spatial overlap and faithfulness AUCs.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_gradcam(cfg, models=args.models, seeds=args.seeds)


if __name__ == "__main__":
    main()
