"""Step 02: Train Baseline CNN, ResNet50, Frozen VGG16, and Fine-Tuned VGG16 across multiple seeds."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from utils import (
    compute_macro_f1,
    ensure_dir,
    get_device,
    load_config,
    load_rgb_image,
    save_json,
    set_seed,
    setup_logger,
)

logger = setup_logger("02_train_models")


class MRIDataset(Dataset):
    """2D MRI slice dataset backed by a locked split CSV."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose, image_size: Sequence[int]):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img = load_rgb_image(row["image_path"], self.image_size)
        tensor = self.transform(img)
        return tensor, int(row["label_idx"]), str(row["case_id"])


class BaselineCNN(nn.Module):
    """Lightweight 4-block CNN baseline for 224x224 MRI classification."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_transforms(cfg: Dict[str, Any], is_train: bool) -> transforms.Compose:
    """Build deterministic or augmented image transforms with ImageNet normalization."""
    mean = cfg["training"]["imagenet_mean"]
    std = cfg["training"]["imagenet_std"]
    aug = cfg["training"].get("augmentation", {})

    tfms: List[Any] = []
    if is_train:
        if aug.get("random_horizontal_flip", False):
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        rot = float(aug.get("random_rotation_deg", 0))
        if rot > 0:
            tfms.append(transforms.RandomRotation(degrees=rot))
        bright = float(aug.get("brightness_jitter", 0.0))
        contrast = float(aug.get("contrast_jitter", 0.0))
        if bright > 0 or contrast > 0:
            tfms.append(transforms.ColorJitter(brightness=bright, contrast=contrast))

    tfms.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(tfms)


def build_model(
    model_name: str,
    num_classes: int,
    model_cfg: Dict[str, Any],
    pretrained: bool = True,
) -> nn.Module:
    """Instantiate one of the 4 vision architectures with exact freezing configuration."""
    if model_name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        # Freeze backbone initially for warmup; finetuning unfreezes unfreeze_layer
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        return model

    if model_name in ("vgg16_frozen", "vgg16_finetuned"):
        hidden_dim = model_cfg.get("classifier_hidden_dim")
        if hidden_dim is not None and not pretrained:
            # Build exact VGG16 convolutional backbone (cfgs['D']) with configurable FC width for low-RAM testing
            features = models.vgg.make_layers(models.vgg.cfgs["D"], batch_norm=False)
            model = models.VGG(features, num_classes=num_classes, init_weights=True)
            model.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, int(hidden_dim)),
                nn.ReLU(True),
                nn.Dropout(0.5),
                nn.Linear(int(hidden_dim), int(hidden_dim)),
                nn.ReLU(True),
                nn.Dropout(0.5),
                nn.Linear(int(hidden_dim), num_classes),
            )
        else:
            weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
            model = models.vgg16(weights=weights)
            in_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(in_features, num_classes)

        if model_name == "vgg16_frozen":
            for p in model.features.parameters():
                p.requires_grad = False
            for p in model.classifier.parameters():
                p.requires_grad = True
        else:
            unfreeze_idx = int(model_cfg.get("unfreeze_from_layer_idx", 24))
            for idx, layer in enumerate(model.features):
                req_grad = idx >= unfreeze_idx
                for p in layer.parameters():
                    p.requires_grad = req_grad
            for p in model.classifier.parameters():
                p.requires_grad = True
        return model

    raise ValueError(f"Unsupported model name: {model_name}")


def unfreeze_resnet_stage(model: nn.Module, unfreeze_layer: str = "layer4") -> None:
    """Unfreeze target ResNet50 stage (e.g., layer4) plus fc head."""
    for name, module in model.named_children():
        if name in (unfreeze_layer, "fc"):
            for p in module.parameters():
                p.requires_grad = True


def compute_class_weights(df_train: pd.DataFrame, num_classes: int, device: torch.device) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights."""
    counts = np.bincount(df_train["label_idx"].to_numpy(), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(df_train) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> Dict[str, Any]:
    """Run inference over a DataLoader and return metrics, logits, probs, and predictions."""
    model.eval()
    total_loss = 0.0
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_case_ids: List[str] = []

    for x, y, case_ids in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())
        all_case_ids.extend(case_ids)

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs_np = torch.softmax(torch.tensor(logits_np), dim=1).numpy()
    preds_np = np.argmax(probs_np, axis=1)

    correct = int(np.sum(preds_np == labels_np))
    total = int(len(labels_np))
    acc = correct / total if total > 0 else 0.0
    macro_f1 = compute_macro_f1(labels_np, preds_np, num_classes)

    return {
        "loss": total_loss / max(1, total),
        "accuracy": acc,
        "correct": correct,
        "total": total,
        "macro_f1": macro_f1,
        "logits": logits_np,
        "probs": probs_np,
        "y_true": labels_np,
        "y_pred": preds_np,
        "case_ids": all_case_ids,
    }


def save_predictions_csv(
    df_split: pd.DataFrame,
    eval_out: Dict[str, Any],
    out_csv: Path,
) -> None:
    """Save split metadata alongside raw logits, softmax probabilities, and predicted classes."""
    ensure_dir(out_csv.parent)
    out_df = pd.DataFrame({
        "case_id": df_split["case_id"].values,
        "patient_id": df_split["patient_id"].values,
        "image_path": df_split["image_path"].values,
        "y_true": eval_out["y_true"],
        "y_pred": eval_out["y_pred"],
    })
    num_classes = eval_out["logits"].shape[1]
    for c in range(num_classes):
        out_df[f"logit_{c}"] = eval_out["logits"][:, c]
    for c in range(num_classes):
        out_df[f"prob_{c}"] = eval_out["probs"][:, c]
    out_df.to_csv(out_csv, index=False)


def train_single_run(
    cfg: Dict[str, Any],
    model_name: str,
    seed: int,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    pretrained: bool = True,
) -> Dict[str, Any]:
    """Train one (model_name, seed) combination and export checkpoints + val/test logits."""
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device = get_device()
    num_classes = len(cfg["data"]["classes"])
    image_size = cfg["data"]["image_size"]
    train_cfg = cfg["training"]
    model_cfg = train_cfg["model_params"][model_name]

    train_ds = MRIDataset(df_train, build_transforms(cfg, is_train=True), image_size)
    val_ds = MRIDataset(df_val, build_transforms(cfg, is_train=False), image_size)
    test_ds = MRIDataset(df_test, build_transforms(cfg, is_train=False), image_size)

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    # Disable pin_memory when num_workers == 0 (avoids page-locked physical RAM exhaustion on 8GB Windows hosts)
    pin_mem = (device.type == "cuda") and (num_workers > 0)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem)

    model = build_model(model_name, num_classes=num_classes, model_cfg=model_cfg, pretrained=pretrained).to(device)
    gc.collect()
    weights = compute_class_weights(df_train, num_classes, device) if train_cfg.get("use_class_weights", True) else None
    criterion = nn.CrossEntropyLoss(weight=weights)

    wd = float(model_cfg.get("weight_decay", 1e-4))
    if model_name == "resnet50":
        lr = float(model_cfg.get("head_lr", 5e-4))
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=wd)
    elif model_name == "vgg16_finetuned" and "head_lr" in model_cfg:
        feat_lr = float(model_cfg.get("lr", 2e-5))
        head_lr = float(model_cfg.get("head_lr", 1e-4))
        param_groups = [
            {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": feat_lr},
            {"params": [p for p in model.classifier.parameters() if p.requires_grad], "lr": head_lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)
    else:
        lr = float(model_cfg.get("lr", 1e-4))
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=wd)

    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    epochs = int(train_cfg["epochs"])
    patience = int(train_cfg.get("patience", 6))
    warmup_epochs = int(model_cfg.get("head_warmup_epochs", 0)) if model_name == "resnet50" else 0
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6
    )

    ckpt_path = ensure_dir(cfg["paths"]["checkpoints_dir"]) / f"{model_name}_seed{seed}.pt"
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        if model_name == "resnet50" and warmup_epochs > 0 and epoch == warmup_epochs + 1:
            unfreeze_resnet_stage(model, model_cfg.get("unfreeze_layer", "layer4"))
            ft_lr = float(model_cfg.get("finetune_lr", 3e-5))
            head_ft_lr = float(model_cfg.get("head_finetune_lr", max(ft_lr * 3.0, 1e-4)))
            unfreeze_name = model_cfg.get("unfreeze_layer", "layer4")
            backbone_params = [
                p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")
            ]
            fc_params = [p for p in model.fc.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                [{"params": backbone_params, "lr": ft_lr}, {"params": fc_params, "lr": head_ft_lr}],
                weight_decay=wd,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6
            )
            logger.info(f"[{model_name} seed={seed}] Epoch {epoch}: Unfroze {unfreeze_name} at lr={ft_lr}, fc at lr={head_ft_lr}")

        model.train()
        running_loss = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"{model_name} s{seed} ep{epoch}/{epochs}", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda", enabled=True):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        if not (model_name == "resnet50" and epoch <= warmup_epochs):
            scheduler.step()
        val_out = evaluate_loader(model, val_loader, criterion, device, num_classes)
        train_loss = running_loss / max(1, len(train_ds))
        logger.info(
            f"[{model_name} seed={seed}] Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_out['loss']:.4f} | "
            f"val_acc={val_out['correct']}/{val_out['total']} ({val_out['accuracy']:.4f}) | "
            f"val_f1={val_out['macro_f1']:.4f}"
        )

        improved = (val_out["macro_f1"] > best_val_f1 + 1e-5) or (
            abs(val_out["macro_f1"] - best_val_f1) <= 1e-5 and val_out["loss"] < best_val_loss
        )
        if improved:
            best_val_f1 = val_out["macro_f1"]
            best_val_loss = val_out["loss"]
            no_improve = 0
            torch.save({
                "model_name": model_name,
                "seed": seed,
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_macro_f1": best_val_f1,
                "val_loss": best_val_loss,
                "classes": cfg["data"]["classes"],
            }, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"[{model_name} seed={seed}] Early stopping at epoch {epoch}.")
                break

    # Free optimizer/scaler states before loading best checkpoint to minimize peak RAM/VRAM
    del optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load best checkpoint for final val/test logit export
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_epoch = int(checkpoint["epoch"])
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    gc.collect()

    final_val = evaluate_loader(model, val_loader, criterion, device, num_classes)
    final_test = evaluate_loader(model, test_loader, criterion, device, num_classes)

    pred_dir = ensure_dir(cfg["paths"]["predictions_dir"])
    save_predictions_csv(df_val, final_val, pred_dir / f"{model_name}_seed{seed}_val.csv")
    save_predictions_csv(df_test, final_test, pred_dir / f"{model_name}_seed{seed}_test.csv")

    summary = {
        "model_name": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_correct": final_val["correct"],
        "val_total": final_val["total"],
        "val_accuracy": final_val["accuracy"],
        "val_macro_f1": final_val["macro_f1"],
        "test_correct": final_test["correct"],
        "test_total": final_test["total"],
        "test_accuracy": final_test["accuracy"],
        "test_macro_f1": final_test["macro_f1"],
    }
    logger.info(
        f"FINAL [{model_name} seed={seed}] Test Acc: {final_test['correct']}/{final_test['total']} "
        f"({final_test['accuracy']*100:.2f}%), Macro-F1: {final_test['macro_f1']:.4f}"
    )
    del model, criterion, train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, final_val, final_test
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def summarize_existing_run(cfg: Dict[str, Any], model_name: str, seed: int) -> Optional[Dict[str, Any]]:
    """Return summary dict from already-saved checkpoint and val/test CSVs, or None if incomplete."""
    pred_dir = Path(cfg["paths"]["predictions_dir"])
    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / f"{model_name}_seed{seed}.pt"
    val_csv = pred_dir / f"{model_name}_seed{seed}_val.csv"
    test_csv = pred_dir / f"{model_name}_seed{seed}_test.csv"
    if not (ckpt_path.exists() and val_csv.exists() and test_csv.exists()):
        return None

    num_classes = len(cfg["data"]["classes"])
    df_v = pd.read_csv(val_csv)
    df_t = pd.read_csv(test_csv)
    yt_v, yp_v = df_v["y_true"].to_numpy(), df_v["y_pred"].to_numpy()
    yt_t, yp_t = df_t["y_true"].to_numpy(), df_t["y_pred"].to_numpy()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    best_epoch = int(ckpt["epoch"])
    del ckpt
    gc.collect()

    return {
        "model_name": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_correct": int(np.sum(yt_v == yp_v)),
        "val_total": int(len(yt_v)),
        "val_accuracy": float(np.mean(yt_v == yp_v)),
        "val_macro_f1": compute_macro_f1(yt_v, yp_v, num_classes),
        "test_correct": int(np.sum(yt_t == yp_t)),
        "test_total": int(len(yt_t)),
        "test_accuracy": float(np.mean(yt_t == yp_t)),
        "test_macro_f1": compute_macro_f1(yt_t, yp_t, num_classes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4 vision models across multiple seeds.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights (e.g. offline tests)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip (model, seed) runs whose checkpoint and val/test CSVs already exist")
    parser.add_argument("--force", action="store_true", help="Force re-training even when --skip-existing is set")
    args = parser.parse_args()

    cfg = load_config(args.config)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    df_train = pd.read_csv(splits_dir / "train.csv")
    df_val = pd.read_csv(splits_dir / "val.csv")
    df_test = pd.read_csv(splits_dir / "test.csv")

    models_to_run = args.models or cfg["training"]["models"]
    seeds_to_run = args.seeds or cfg["project"]["seeds"]

    summaries: List[Dict[str, Any]] = []
    for m in models_to_run:
        for s in seeds_to_run:
            if args.skip_existing and not args.force:
                existing = summarize_existing_run(cfg, m, int(s))
                if existing is not None:
                    logger.info(f"Skipping existing [{m} seed={s}] (val/test CSVs & checkpoint found).")
                    summaries.append(existing)
                    continue
            res = train_single_run(
                cfg,
                model_name=m,
                seed=int(s),
                df_train=df_train,
                df_val=df_val,
                df_test=df_test,
                pretrained=not args.no_pretrained,
            )
            summaries.append(res)

    save_json(summaries, Path(cfg["paths"]["predictions_dir"]) / "training_summary.json")


if __name__ == "__main__":
    main()
