"""Download the Kaggle chest X-ray dataset into data/, then build a
patient-grouped stratified train/val/test split and a resized image cache.

Usage:
    python src/data_download.py                      # download + prepare
    python src/data_download.py --source-dir PATH    # use an already-downloaded copy
"""
import argparse
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, ROOT, load_config, patient_id, rpath  # noqa: E402


def download(cfg):
    raw_dir = rpath(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Make kagglehub store the files inside data/raw instead of ~/.cache
    os.environ["KAGGLEHUB_CACHE"] = str(raw_dir)
    import kagglehub
    print(f"Downloading {cfg['data']['kaggle_handle']} into {raw_dir} ...")
    path = kagglehub.dataset_download(cfg["data"]["kaggle_handle"])
    print("Downloaded to:", path)
    return path


def build_index(source_dir):
    records, seen = [], set()
    for p in glob.glob(os.path.join(source_dir, "**", "*.jpeg"), recursive=True):
        parts = Path(p).parts
        if "__MACOSX" in parts or parts[-2] not in CLASSES:
            continue
        key = (parts[-2], parts[-3], parts[-1])   # archive contains a duplicated nested folder
        if key in seen:
            continue
        seen.add(key)
        records.append(dict(path=p, label_name=parts[-2], label=CLASSES.index(parts[-2]),
                            orig_split=parts[-3], patient=f"{parts[-2]}_{patient_id(parts[-1])}"))
    if not records:
        raise SystemExit(f"No images found under {source_dir}")
    return pd.DataFrame(records).sort_values("path").reset_index(drop=True)


def grouped_split(frame, n_splits, seed):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    a, b = next(sgkf.split(frame, frame.label, groups=frame.patient))
    return frame.iloc[a].reset_index(drop=True), frame.iloc[b].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--source-dir", default=None, help="skip download and use this folder")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dc, seed = cfg["data"], cfg["seed"]

    source = args.source_dir or download(cfg)
    df = build_index(source)
    print(f"Images: {len(df)} | patients: {df.patient.nunique()}")
    print(pd.crosstab(df.orig_split, df.label_name, margins=True))

    # ---- patient-grouped, stratified split
    trainval, test = grouped_split(df, dc["test_fraction_folds"], seed)
    train, val = grouped_split(trainval, dc["val_fraction_folds"], seed)
    for a, b in [(train, val), (train, test), (val, test)]:
        assert not set(a.patient) & set(b.patient), "patient leakage between splits"

    # ---- resized cache (originals are often >1500 px; resizing once speeds up training a lot)
    proc = rpath(dc["processed_dir"])
    proc.mkdir(parents=True, exist_ok=True)

    def cache_one(src):
        sp = Path(src)
        dst = proc / f"{sp.parent.parent.name}_{sp.parent.name}_{sp.name}"
        if not dst.exists():
            im = Image.open(src).convert("L")
            w, h = im.size
            s = dc["cache_size"] / min(w, h)
            im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR).save(dst, quality=95)
        return str(dst.relative_to(ROOT)) if dst.is_relative_to(ROOT) else str(dst)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        cmap = dict(zip(df.path, ex.map(cache_one, df.path)))
    print(f"Resized {len(cmap)} images in {time.time() - t0:.0f}s -> {proc}")

    splits_dir = rpath(dc["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d = d.copy()
        d["cpath"] = d.path.map(cmap)
        d.drop(columns=["path"]).to_csv(splits_dir / f"{name}.csv", index=False)
        vc = d.label_name.value_counts()
        rows.append(dict(split=name, NORMAL=vc.get("NORMAL", 0), PNEUMONIA=vc.get("PNEUMONIA", 0),
                         total=len(d), patients=d.patient.nunique()))
    summary = pd.DataFrame(rows)
    summary["pct_pneumonia"] = (100 * summary.PNEUMONIA / summary.total).round(1)
    summary.to_csv(splits_dir / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Done. Splits saved in", splits_dir)


if __name__ == "__main__":
    main()
