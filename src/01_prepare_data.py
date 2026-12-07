"""Step 01: MRI preprocessing, MD5 + pHash deduplication, and strict patient-level splitting."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from utils import (
    ensure_dir,
    load_config,
    minmax_normalize_uint8,
    resolve_class_label,
    save_json,
    set_seed,
    setup_logger,
)

logger = setup_logger("01_prepare_data")


def compute_md5_bytes(data: bytes) -> str:
    """Return hex MD5 digest of raw byte buffer."""
    return hashlib.md5(data).hexdigest()


def compute_phash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit perceptual hash (using ImageHash if installed, else DCT fallback)."""
    try:
        import imagehash

        h = imagehash.phash(img, hash_size=hash_size)
        return int(str(h), 16)
    except ImportError:
        # Pure-NumPy DCT-II fallback matching standard pHash logic
        small = img.convert("L").resize((hash_size * 4, hash_size * 4), Image.Resampling.LANCZOS)
        pixels = np.asarray(small, dtype=np.float32)
        n = pixels.shape[0]
        k = np.arange(n)[:, None]
        i = np.arange(n)[None, :]
        dct_mat = np.cos(np.pi * (2 * i + 1) * k / (2.0 * n))
        dct_2d = dct_mat @ pixels @ dct_mat.T
        low_freq = dct_2d[:hash_size, :hash_size]
        # Exclude DC term [0, 0] for median calculation
        flat = low_freq.flatten()[1:]
        med = float(np.median(flat))
        bits = (low_freq > med).flatten()
        val = 0
        for bit in bits:
            val = (val << 1) | int(bool(bit))
        return val


def hamming_distance(h1: int, h2: int) -> int:
    """Compute Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def infer_patient_id_from_filename(filepath: Path) -> Tuple[str, bool]:
    """Infer patient ID from standard OASIS/ADNI/Kaggle naming conventions.

    Returns (patient_id, is_true_patient_id).
    """
    stem = filepath.stem
    # OASIS pattern: OAS1_0001_MR1... or OAS2_0001_MR1...
    m_oasis = re.match(r"^(OAS\d+_\d+)", stem, re.IGNORECASE)
    if m_oasis:
        return m_oasis.group(1).upper(), True

    # ADNI pattern: 002_S_0295... or ADNI_002_S_0295...
    m_adni = re.search(r"(\d{3}_S_\d{4})", stem, re.IGNORECASE)
    if m_adni:
        return m_adni.group(1).upper(), True

    # Generic patient prefix: e.g., sub-001_slice_02 or patient12_3
    m_sub = re.match(r"^((?:sub|patient|pat|subj)[-_]?\d+)", stem, re.IGNORECASE)
    if m_sub:
        return m_sub.group(1).lower(), True

    # Generic prefix before _slice / _ax / _mr
    m_slice = re.match(r"^(.+?)_(?:slice|ax|mr\d+)", stem, re.IGNORECASE)
    if m_slice:
        return m_slice.group(1), True

    # Fallback: image-level ID (cannot guarantee patient-level grouping)
    return stem, False


def extract_nifti_slices(
    nifti_path: Path,
    out_dir: Path,
    image_size: Sequence[int],
    num_slices: int = 5,
    slice_step: int = 2,
) -> List[Path]:
    """Extract middle axial slices from a 3D/4D NIfTI MRI volume and save as normalized PNGs."""
    import nibabel as nib

    vol = nib.load(str(nifti_path)).get_fdata()
    if vol.ndim == 4:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume, got shape {vol.shape} for {nifti_path}")

    z_mid = vol.shape[2] // 2
    half = num_slices // 2
    indices = [z_mid + (i - half) * slice_step for i in range(num_slices)]
    indices = [z for z in indices if 0 <= z < vol.shape[2]]

    saved_paths: List[Path] = []
    target_w, target_h = int(image_size[1]), int(image_size[0])
    stem = nifti_path.name.replace(".nii.gz", "").replace(".nii", "")
    for z in indices:
        slc = np.rot90(vol[:, :, z])
        slc_u8 = minmax_normalize_uint8(slc)
        img = Image.fromarray(slc_u8, mode="L").convert("RGB")
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        out_path = out_dir / f"{stem}_slice{z:03d}.png"
        img.save(out_path, format="PNG")
        saved_paths.append(out_path)
    return saved_paths


def collect_raw_records(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """Collect MRI image records from raw directory (2D folders or NIfTI + metadata CSV)."""
    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    processed_dir = ensure_dir(cfg["paths"]["processed_data_dir"])
    classes = cfg["data"]["classes"]
    aliases = cfg["data"].get("label_aliases", {})
    image_size = cfg["data"]["image_size"]
    input_format = cfg["data"].get("input_format", "auto")

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory '{raw_dir}' does not exist. "
            "Place your OASIS/ADNI/2D MRI files under data/raw/ first."
        )

    # Load optional raw metadata / patient mapping CSV if present
    meta_df: Optional[pd.DataFrame] = None
    for candidate in ["metadata.csv", "oasis_cross-sectional.csv", "demographics.csv", "patient_map.csv"]:
        cand_path = raw_dir / candidate
        if cand_path.exists():
            meta_df = pd.read_csv(cand_path)
            logger.info(f"Loaded metadata mapping file: {cand_path} ({len(meta_df)} rows)")
            break

    meta_lookup: Dict[str, Dict[str, Any]] = {}
    if meta_df is not None:
        cols_lower = {c.lower(): c for c in meta_df.columns}
        id_col = cols_lower.get("patient_id") or cols_lower.get("id") or cols_lower.get("subject_id")
        if id_col:
            for _, row in meta_df.iterrows():
                pid = str(row[id_col]).strip()
                row_dict = {c.lower(): row[c] for c in meta_df.columns}
                meta_lookup[pid] = row_dict
                norm_pid, is_true = infer_patient_id_from_filename(Path(pid))
                if is_true and norm_pid not in meta_lookup:
                    meta_lookup[norm_pid] = row_dict

    nifti_files = sorted(list(raw_dir.rglob("*.nii")) + list(raw_dir.rglob("*.nii.gz")))
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    image_files = sorted([p for p in raw_dir.rglob("*") if p.suffix.lower() in img_exts])

    if input_format == "nifti" or (input_format == "auto" and len(nifti_files) > 0 and len(image_files) == 0):
        records: List[Dict[str, Any]] = []
        any_fallback = False
        extract_dir = ensure_dir(processed_dir / "extracted_slices")
        for nf in nifti_files:
            pid, is_true_pid = infer_patient_id_from_filename(nf)
            if not is_true_pid:
                any_fallback = True
            # Determine label from parent folder or metadata CSV
            raw_lbl = None
            if pid in meta_lookup:
                for lbl_key in ("label", "cdr", "diagnosis", "dx"):
                    if lbl_key in meta_lookup[pid] and pd.notna(meta_lookup[pid][lbl_key]):
                        raw_lbl = meta_lookup[pid][lbl_key]
                        break
            if raw_lbl is None:
                raw_lbl = nf.parent.name
            canonical = resolve_class_label(raw_lbl, classes, aliases)
            if canonical is None:
                logger.warning(f"Skipping {nf}: could not resolve class label from '{raw_lbl}'")
                continue
            slices = extract_nifti_slices(
                nf,
                extract_dir,
                image_size=image_size,
                num_slices=int(cfg["data"].get("nifti_num_middle_slices", 5)),
                slice_step=int(cfg["data"].get("nifti_slice_step", 2)),
            )
            for sp in slices:
                records.append({
                    "raw_path": str(sp),
                    "patient_id": pid,
                    "label": canonical,
                    "label_idx": classes.index(canonical),
                })
        return records, any_fallback

    # 2D Folder traversal
    records = []
    any_fallback = False
    for img_path in image_files:
        # Try parent folders up to raw_dir for class name
        canonical = None
        for parent in img_path.parents:
            if parent == raw_dir:
                break
            canonical = resolve_class_label(parent.name, classes, aliases)
            if canonical is not None:
                break

        pid, is_true_pid = infer_patient_id_from_filename(img_path)
        if not is_true_pid:
            any_fallback = True

        # Override from metadata lookup if image filename matches
        stem = img_path.stem
        if stem in meta_lookup:
            pid = str(meta_lookup[stem].get("patient_id", pid))
            is_true_pid = True
        if canonical is None and pid in meta_lookup:
            for lbl_key in ("label", "cdr", "diagnosis", "dx"):
                if lbl_key in meta_lookup[pid] and pd.notna(meta_lookup[pid][lbl_key]):
                    canonical = resolve_class_label(meta_lookup[pid][lbl_key], classes, aliases)
                    break

        if canonical is None:
            logger.warning(f"Skipping {img_path}: unable to map folder/metadata to 4 classes.")
            continue

        records.append({
            "raw_path": str(img_path),
            "patient_id": pid,
            "label": canonical,
            "label_idx": classes.index(canonical),
        })
    return records, any_fallback


def normalize_and_deduplicate(
    records: List[Dict[str, Any]],
    processed_dir: Path,
    image_size: Sequence[int],
    phash_size: int = 8,
    phash_threshold: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Resize/min-max normalize images and remove MD5 exact & pHash near-duplicates."""
    norm_dir = ensure_dir(processed_dir / "images")
    target_w, target_h = int(image_size[1]), int(image_size[0])

    seen_md5: set[str] = set()
    kept_phashes: List[int] = []
    kept_records: List[Dict[str, Any]] = []

    md5_dups = 0
    phash_dups = 0

    for idx, rec in enumerate(records):
        src = Path(rec["raw_path"])
        arr = np.asarray(Image.open(src).convert("L"), dtype=np.float32)
        arr_u8 = minmax_normalize_uint8(arr)
        img = Image.fromarray(arr_u8, mode="L").convert("RGB")
        if img.size != (target_w, target_h):
            img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)

        pixel_bytes = np.asarray(img, dtype=np.uint8).tobytes()
        md5_hex = compute_md5_bytes(pixel_bytes)
        if md5_hex in seen_md5:
            md5_dups += 1
            continue

        ph = compute_phash(img, hash_size=phash_size)
        is_near_dup = any(hamming_distance(ph, prev_ph) <= phash_threshold for prev_ph in kept_phashes)
        if is_near_dup:
            phash_dups += 1
            continue

        seen_md5.add(md5_hex)
        kept_phashes.append(ph)

        case_id = f"case_{len(kept_records):05d}"
        out_path = norm_dir / f"{case_id}.png"
        img.save(out_path, format="PNG")

        kept_records.append({
            "case_id": case_id,
            "patient_id": rec["patient_id"],
            "image_path": str(out_path.as_posix()),
            "label": rec["label"],
            "label_idx": int(rec["label_idx"]),
            "md5": md5_hex,
            "phash": f"{ph:016x}",
        })

    report = {
        "raw_image_count": len(records),
        "md5_duplicates_removed": md5_dups,
        "phash_near_duplicates_removed": phash_dups,
        "deduplicated_image_count": len(kept_records),
        "phash_hamming_threshold": phash_threshold,
    }
    return kept_records, report


def patient_level_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe strictly by patient_id using stratified grouping when possible."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("Split ratios must sum to 1.0")

    groups = df["patient_id"].values
    y = df["label_idx"].values

    try:
        from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

        n_splits_test = max(2, int(round(1.0 / test_ratio)))
        sgkf_test = StratifiedGroupKFold(n_splits=n_splits_test, shuffle=True, random_state=seed)
        trainval_idx, test_idx = next(sgkf_test.split(df, y, groups))
        df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
        df_test = df.iloc[test_idx].reset_index(drop=True)

        val_rel = val_ratio / (train_ratio + val_ratio)
        n_splits_val = max(2, int(round(1.0 / val_rel)))
        sgkf_val = StratifiedGroupKFold(n_splits=n_splits_val, shuffle=True, random_state=seed)
        train_idx, val_idx = next(
            sgkf_val.split(df_trainval, df_trainval["label_idx"].values, df_trainval["patient_id"].values)
        )
        df_train = df_trainval.iloc[train_idx].reset_index(drop=True)
        df_val = df_trainval.iloc[val_idx].reset_index(drop=True)
    except Exception:
        # Pure-NumPy stratified patient-level fallback (handles missing sklearn or tiny classes)
        rng = np.random.default_rng(seed)
        patient_primary = df.groupby("patient_id")["label_idx"].agg(lambda s: int(s.mode().iloc[0]))
        train_pids, val_pids, test_pids = set(), set(), set()

        for cls_idx in sorted(patient_primary.unique()):
            cls_pids = patient_primary[patient_primary == cls_idx].index.to_numpy().copy()
            rng.shuffle(cls_pids)
            n = len(cls_pids)
            if n == 1:
                train_pids.add(cls_pids[0])
            elif n == 2:
                train_pids.add(cls_pids[0])
                test_pids.add(cls_pids[1])
            else:
                n_test = max(1, int(round(n * test_ratio)))
                n_val = max(1, int(round(n * val_ratio)))
                if n_test + n_val >= n:
                    n_test = 1
                    n_val = 1
                test_pids.update(cls_pids[:n_test])
                val_pids.update(cls_pids[n_test : n_test + n_val])
                train_pids.update(cls_pids[n_test + n_val :])

        df_train = df[df["patient_id"].isin(train_pids)].reset_index(drop=True)
        df_val = df[df["patient_id"].isin(val_pids)].reset_index(drop=True)
        df_test = df[df["patient_id"].isin(test_pids)].reset_index(drop=True)

    # Hard leakage assertions
    train_p = set(df_train["patient_id"].unique())
    val_p = set(df_val["patient_id"].unique())
    test_p = set(df_test["patient_id"].unique())

    assert len(train_p & val_p) == 0, "Patient leakage detected between train and val!"
    assert len(train_p & test_p) == 0, "Patient leakage detected between train and test!"
    assert len(val_p & test_p) == 0, "Patient leakage detected between val and test!"

    return df_train, df_val, df_test


def attach_patient_metadata(
    df: pd.DataFrame,
    raw_dir: Path,
    allow_synthetic: bool,
    seed: int,
) -> pd.DataFrame:
    """Join real tabular demographics by patient_id, or optionally generate label-independent synthetic metadata."""
    meta_candidates = [
        raw_dir / "metadata.csv",
        raw_dir / "oasis_cross-sectional.csv",
        raw_dir / "demographics.csv",
    ]
    real_meta: Optional[pd.DataFrame] = None
    for path in meta_candidates:
        if path.exists():
            real_meta = pd.read_csv(path)
            break

    if real_meta is not None:
        cols_lower = {c.lower(): c for c in real_meta.columns}
        id_col = cols_lower.get("patient_id") or cols_lower.get("id") or cols_lower.get("subject_id")
        sex_col = cols_lower.get("sex") or cols_lower.get("m/f") or cols_lower.get("gender")
        if id_col:
            raw_ids = real_meta[id_col].astype(str).str.strip()
            norm_ids = raw_ids.map(lambda s: infer_patient_id_from_filename(Path(s))[0])
            meta_clean = pd.DataFrame({
                "patient_id": norm_ids,
                "age": real_meta[cols_lower["age"]] if "age" in cols_lower else "NA",
                "sex": real_meta[sex_col] if sex_col else "NA",
                "mmse": real_meta[cols_lower["mmse"]] if "mmse" in cols_lower else "NA",
                "metadata_source": "real_cohort_csv",
            }).drop_duplicates(subset=["patient_id"])
            merged = df.merge(meta_clean, on="patient_id", how="left")
            merged["age"] = merged["age"].fillna("NA")
            merged["sex"] = merged["sex"].fillna("NA")
            merged["mmse"] = merged["mmse"].fillna("NA")
            merged["metadata_source"] = merged["metadata_source"].fillna("unavailable")
            return merged

    if allow_synthetic:
        # Strictly independent of ground-truth class label to prevent circularity
        logger.warning(
            "Generating label-independent synthetic metadata because real metadata was not found "
            "and allow_synthetic_metadata=true. Disclose this in Abstract & Limitations."
        )
        rng = np.random.default_rng(seed)
        unique_pids = sorted(df["patient_id"].unique())
        synth_rows = []
        for pid in unique_pids:
            synth_rows.append({
                "patient_id": pid,
                "age": int(np.clip(rng.normal(74, 8), 55, 95)),
                "sex": str(rng.choice(["M", "F"])),
                "mmse": int(np.clip(rng.normal(24, 4), 10, 30)),
                "metadata_source": "synthetic",
            })
        synth_df = pd.DataFrame(synth_rows)
        return df.merge(synth_df, on="patient_id", how="left")

    df = df.copy()
    df["age"] = "NA"
    df["sex"] = "NA"
    df["mmse"] = "NA"
    df["metadata_source"] = "unavailable"
    return df


def run_prepare_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Execute end-to-end data preparation pipeline and return dedup/split summary."""
    seed = int(cfg["project"]["seeds"][0])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))

    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    processed_dir = ensure_dir(cfg["paths"]["processed_data_dir"])
    splits_dir = ensure_dir(cfg["paths"]["splits_dir"])
    metadata_path = Path(cfg["paths"]["metadata_csv"])
    ensure_dir(metadata_path.parent)

    raw_records, used_image_fallback_pid = collect_raw_records(cfg)
    if not raw_records:
        raise RuntimeError("No valid MRI records found under data/raw/.")

    dedup_records, dedup_report = normalize_and_deduplicate(
        raw_records,
        processed_dir=processed_dir,
        image_size=cfg["data"]["image_size"],
        phash_size=int(cfg["data"].get("phash_size", 8)),
        phash_threshold=int(cfg["data"].get("phash_hamming_threshold", 2)),
    )

    df = pd.DataFrame(dedup_records)
    df = attach_patient_metadata(
        df,
        raw_dir=raw_dir,
        allow_synthetic=bool(cfg["data"].get("allow_synthetic_metadata", False)),
        seed=seed,
    )

    ratios = cfg["data"]["split_ratios"]
    df_train, df_val, df_test = patient_level_split(
        df,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
    )

    df_train.to_csv(splits_dir / "train.csv", index=False)
    df_val.to_csv(splits_dir / "val.csv", index=False)
    df_test.to_csv(splits_dir / "test.csv", index=False)

    context_cols = ["case_id", "patient_id", "age", "sex", "mmse", "metadata_source"]
    df[context_cols].to_csv(metadata_path, index=False)

    train_p = set(df_train["patient_id"].unique())
    val_p = set(df_val["patient_id"].unique())
    test_p = set(df_test["patient_id"].unique())

    dedup_report.update({
        "dataset_source": cfg["data"].get("dataset_source", "unknown"),
        "patient_id_fallback_used": used_image_fallback_pid,
        "patient_overlap_train_val": len(train_p & val_p),
        "patient_overlap_train_test": len(train_p & test_p),
        "patient_overlap_val_test": len(val_p & test_p),
        "splits": {
            "train": {
                "images": int(len(df_train)),
                "unique_patients": int(len(train_p)),
                "class_counts": df_train["label"].value_counts().to_dict(),
            },
            "val": {
                "images": int(len(df_val)),
                "unique_patients": int(len(val_p)),
                "class_counts": df_val["label"].value_counts().to_dict(),
            },
            "test": {
                "images": int(len(df_test)),
                "unique_patients": int(len(test_p)),
                "class_counts": df_test["label"].value_counts().to_dict(),
            },
        },
    })

    save_json(dedup_report, splits_dir / "dedup_report.json")
    logger.info(
        f"Data preparation complete: {len(df_train)} train / {len(df_val)} val / {len(df_test)} test images. "
        f"Patient overlaps: train-val={len(train_p & val_p)}, train-test={len(train_p & test_p)}, val-test={len(val_p & test_p)}."
    )
    return dedup_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MRI dataset with dedup & patient-level splits.")
    parser.add_argument("--config", type=str, default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_prepare_data(cfg)


if __name__ == "__main__":
    main()
