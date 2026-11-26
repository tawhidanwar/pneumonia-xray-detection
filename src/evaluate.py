"""Compare all trained models, pick the best one (by validation ROC-AUC, never test),
export it for the app, and create Grad-CAM figures. Results are logged to MLflow.

Usage:
    python src/evaluate.py --config configs/config.yaml
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (build_transforms, denorm, ece_score, get_device, grad_cam, load_bundle,  # noqa: E402
                    load_config, overlay_cam, rpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    art = rpath(cfg["paths"]["artifacts_dir"])
    mod = rpath(cfg["paths"]["models_dir"])
    device = get_device()

    results = {}
    for f in sorted(art.glob("*_results.json")):
        r = json.load(open(f))
        results[r["model"]] = r
    if not results:
        raise SystemExit("No results found. Run src/train.py first.")

    # ---- comparison table
    rows = []
    for name, r in results.items():
        rows.append(dict(model=name, best_val_auc=r["best_val_auc"], threshold=r["threshold"],
                         temperature=r["temperature"], **r["test"], ece_before=r["test_raw"]["ece"],
                         epochs_run=r["epochs_run"], train_minutes=r["train_minutes"]))
    table = pd.DataFrame(rows).sort_values("best_val_auc", ascending=False).round(4)
    table.to_csv(art / "model_comparison.csv", index=False)
    print("TEST SET COMPARISON (calibrated, validation-tuned threshold)")
    print(table.to_string(index=False))

    best = table.iloc[0].model
    shutil.copy(mod / f"{best}.pt", mod / "best_model.pt")
    print(f"\nBest model by validation ROC-AUC: {best} -> models/best_model.pt")

    # ---- two small test-set images (one per class) as samples for the demo app
    samples = rpath("app/samples"); samples.mkdir(parents=True, exist_ok=True)
    tp = pd.read_csv(art / f"{best}_test_predictions.csv")
    for lab, cls in [(0, "normal"), (1, "pneumonia")]:
        src = tp[tp.y == lab].cpath.iloc[0]
        shutil.copy(rpath(src), samples / f"sample_{cls}.jpeg")

    # ---- ROC + calibration overlay
    preds = {n: pd.read_csv(art / f"{n}_test_predictions.csv") for n in results}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for n, d in preds.items():
        fpr, tpr, _ = roc_curve(d.y, d.p_cal)
        ax[0].plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(d.y, d.p_cal):.3f})")
        fp_, mp_ = calibration_curve(d.y, d.p_cal, n_bins=10, strategy="quantile")
        ax[1].plot(mp_, fp_, marker="o", label=f"{n} (ECE={ece_score(d.y, d.p_cal):.3f})")
    for a, t, xl, yl in [(ax[0], "ROC curves (test)", "False positive rate", "True positive rate"),
                         (ax[1], "Calibration after temperature scaling (test)", "Mean predicted probability",
                          "Fraction positive")]:
        a.plot([0, 1], [0, 1], "k--", lw=1); a.set_title(t); a.set_xlabel(xl); a.set_ylabel(yl)
        a.legend(fontsize=8); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(art / "comparison_roc_calibration.png", dpi=130); plt.close(fig)

    # ---- metric bar chart
    mcols = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    ax = table.set_index("model")[mcols].T.plot.bar(figsize=(11, 4.5), rot=0)
    ax.set_ylim(0, 1.05); ax.set_title("Test metrics by model"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(art / "comparison_metrics.png", dpi=130); plt.close()

    # ---- Grad-CAM: TP / TN / FP / FN for the best model
    _, eval_tf = build_transforms(cfg["train"]["img_size"])
    models = {n: load_bundle(mod / f"{n}.pt", device) for n in results}

    def cam_img(name, path):
        model, meta = models[name]
        x = eval_tf(Image.open(rpath(path)).convert("RGB")).unsqueeze(0).to(device)
        cam, _ = grad_cam(model, name, x)
        rgb = denorm(x[0])
        return rgb, overlay_cam(rgb, cam)

    d, thr = preds[best], results[best]["threshold"]
    pred = (d.p_cal >= thr).astype(int)
    groups = {"True Positive": (d.y == 1) & (pred == 1), "True Negative": (d.y == 0) & (pred == 0),
              "False Positive": (d.y == 0) & (pred == 1), "False Negative": (d.y == 1) & (pred == 0)}
    rng = np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(4, 4, figsize=(14, 15))
    for r, (g, mask) in enumerate(groups.items()):
        idx = np.where(mask)[0]
        pick = rng.choice(idx, size=min(2, len(idx)), replace=False) if len(idx) else []
        for c in range(2):
            a1, a2 = axes[r, 2 * c], axes[r, 2 * c + 1]
            a1.axis("off"); a2.axis("off")
            if c < len(pick):
                i = pick[c]
                rgb, ov = cam_img(best, d.cpath.iloc[i])
                a1.imshow(rgb); a1.set_title(f"{g}\np(pneumonia)={d.p_cal.iloc[i]:.2f}", fontsize=9)
                a2.imshow(ov); a2.set_title("Grad-CAM", fontsize=9)
            elif c == 0:
                a1.text(0.5, 0.5, f"No {g} cases", ha="center", va="center")
    plt.suptitle(f"Grad-CAM on test images ({best})", fontsize=13); plt.tight_layout()
    plt.savefig(art / "gradcam_cases.png", dpi=120); plt.close(fig)

    # ---- Grad-CAM: same pneumonia images across all models
    pos = np.where(d.y == 1)[0]
    sample = rng.choice(pos, size=min(3, len(pos)), replace=False)
    names = list(results)
    fig, axes = plt.subplots(len(sample), 1 + len(names), figsize=(4 * (1 + len(names)), 4 * len(sample)),
                             squeeze=False)
    for r, i in enumerate(sample):
        path = d.cpath.iloc[i]
        for c, n in enumerate(names):
            rgb, ov = cam_img(n, path)
            if c == 0:
                axes[r, 0].imshow(rgb); axes[r, 0].set_title("Input (PNEUMONIA)"); axes[r, 0].axis("off")
            axes[r, c + 1].imshow(ov); axes[r, c + 1].axis("off")
            axes[r, c + 1].set_title(f"{n}\np={preds[n].p_cal.iloc[i]:.2f}", fontsize=9)
    plt.suptitle("Grad-CAM comparison across models"); plt.tight_layout()
    plt.savefig(art / "gradcam_model_comparison.png", dpi=120); plt.close(fig)

    # ---- log to MLflow
    mlflow.set_tracking_uri(rpath(cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="model-comparison"):
        mlflow.set_tag("stage", "evaluation")
        mlflow.log_param("best_model", best)
        mlflow.log_param("selection_rule", "highest validation ROC-AUC")
        b = table.iloc[0]
        mlflow.log_metrics({f"best_test_{k}": float(b[k]) for k in mcols + ["ece"]})
        for f in ["model_comparison.csv", "comparison_roc_calibration.png", "comparison_metrics.png",
                  "gradcam_cases.png", "gradcam_model_comparison.png"]:
            mlflow.log_artifact(str(art / f), "comparison")
    print("Saved comparison tables and figures in", art)


if __name__ == "__main__":
    main()
