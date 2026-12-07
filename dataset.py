import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "pzarzycki/mri-oasis-1-ixi-pre"
OUT_DIR = Path("data/raw/oasis1")   # Or Path("D:/oasis1") if C: is tight
OUT_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi()
all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

# Keep ONLY OASIS-1 files and CSV metadata (skips all IXI files)
oasis_files = [
    f for f in all_files
    if ("oasis" in f.lower() or "oas1" in f.lower() or f.lower().endswith(".csv"))
    and "ixi" not in f.lower()
]

print(f"Filtered {len(oasis_files)} OASIS-1/metadata files out of {len(all_files)} total.")

for idx, rel_path in enumerate(oasis_files, 1):
    # Downloads directly into OUT_DIR without duplicating via shutil.copy2
    hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=rel_path,
        local_dir=str(OUT_DIR),
    )
    if idx % 50 == 0 or idx == len(oasis_files):
        print(f"Downloaded {idx}/{len(oasis_files)} files")