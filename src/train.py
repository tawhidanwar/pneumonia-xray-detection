"""Train one or more transfer-learning models and track everything with MLflow.

Usage:
    python src/train.py --config configs/config.yaml            # all runs in the config
    python src/train.py --config configs/config.yaml --model densenet121 --epochs 8
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLASSES, CXRDataset, build_model, build_transforms, compute_metrics,  # noqa: E402
                    ece_score, fit_temperature, get_device, load_config, predict_logits, rpath,
                    save_bundle, seed_everything, write_json, youden_threshold)


def make_loaders(cfg):
    tc = cfg["train"]
    sd = rpath(cfg["data"]["splits_dir"])
    dfs = {s: pd.read_csv(sd / f"{s}.csv") for s in ["train", "val", "test"]}
    train_tf, eval_tf = build_transforms(tc["img_size"])
    device = get_device()
    kw = dict(batch_size=tc["batch_size"], num_workers=tc["num_workers"], pin_memory=device.type == "cuda")
    loaders = dict(
        train=DataLoader(CXRDataset(dfs["train"], train_tf), shuffle=True, drop_last=True, **kw),
        val=DataLoader(CXRDataset(dfs["val"], eval_tf), shuffle=False, **kw),
        test=DataLoader(CXRDataset(dfs["test"], eval_tf), shuffle=False, **kw))
    return dfs, loaders


def plot_curves(hist, name, out):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train"); ax[0].plot(hist.epoch, hist.val_loss, label="val")
    ax[1].plot(hist.epoch, hist.val_auc, marker="o"); ax[2].plot(hist.epoch, hist.val_f1, marker="o")
    for a, t in zip(ax, ["Loss", "Validation ROC-AUC", "Validation F1 @0.5"]):
        a.set_title(f"{name}: {t}"); a.set_xlabel("epoch"); a.grid(alpha=0.3)
    ax[0].legend()
    plt.tight_layout(); plt.savefig(out, dpi=130); plt.close(fig)


def plot_eval(y, p_raw, p_cal, thr, name, out):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    cm = confusion_matrix(y, (p_cal >= thr).astype(int), labels=[0, 1])
    ax[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set_xticks([0, 1], CLASSES); ax[0].set_yticks([0, 1], CLASSES)
    ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("True"); ax[0].set_title(f"Test confusion matrix (thr={thr:.2f})")
    fpr, tpr, _ = roc_curve(y, p_cal)
    ax[1].plot(fpr, tpr, label=f"AUC={roc_auc_score(y, p_cal):.3f}"); ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].set_title("Test ROC"); ax[1].legend()
    for p, lab in [(p_raw, "before"), (p_cal, "after")]:
        fp_, mp_ = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[2].plot(mp_, fp_, marker="o", label=f"{lab} scaling (ECE={ece_score(y, p):.3f})")
    ax[2].plot([0, 1], [0, 1], "k--", lw=1); ax[2].set_title("Test calibration"); ax[2].legend()
    ax[2].set_xlabel("Mean predicted probability"); ax[2].set_ylabel("Fraction positive")
    fig.suptitle(name); plt.tight_layout(); plt.savefig(out, dpi=130); plt.close(fig)


def train_one(cfg, model_name, dfs, loaders):
    tc, device = cfg["train"], get_device()
    seed_everything(cfg["seed"])
    art_dir = rpath(cfg["paths"]["artifacts_dir"]); art_dir.mkdir(parents=True, exist_ok=True)
    mod_dir = rpath(cfg["paths"]["models_dir"]); mod_dir.mkdir(parents=True, exist_ok=True)

    counts = np.bincount(dfs["train"].label, minlength=2)
    cw = torch.tensor(len(dfs["train"]) / (2 * counts), dtype=torch.float32)
    if not tc["class_weighted_loss"]:
        cw = torch.ones(2)

    model, head = build_model(model_name, tc["pretrained"], tc["dropout"])
    model.to(device)
    head_ids = {id(p) for p in head.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": tc["lr_backbone"]},
        {"params": list(head.parameters()), "lr": tc["lr_head"]}], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"] * len(loaders["train"]))
    crit = nn.CrossEntropyLoss(weight=cw.to(device))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    with mlflow.start_run(run_name=model_name):
        mlflow.set_tags({"model": model_name, "task": "binary classification", "device": str(device)})
        mlflow.log_params({"model": model_name, **{k: v for k, v in tc.items()},
                           "train_images": len(dfs["train"]), "val_images": len(dfs["val"]),
                           "test_images": len(dfs["test"]), "class_weight_normal": round(float(cw[0]), 4),
                           "class_weight_pneumonia": round(float(cw[1]), 4),
                           "n_parameters": sum(p.numel() for p in model.parameters())})
        split_csv = rpath(cfg["data"]["splits_dir"]) / "split_summary.csv"
        if split_csv.exists():
            mlflow.log_artifact(str(split_csv), "data")

        hist, best_auc, best_state, bad, t_start = [], -1.0, None, 0, time.time()
        for ep in range(1, tc["epochs"] + 1):
            model.train(); t0 = time.time(); tl, n = 0.0, 0
            for x, y in loaders["train"]:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                tl += loss.item() * len(y); n += len(y)
            vlog, vy = predict_logits(model, loaders["val"], device)
            vprob = vlog.softmax(1)[:, 1].numpy()
            row = dict(epoch=ep, train_loss=tl / n,
                       val_loss=F.cross_entropy(vlog, torch.as_tensor(vy), weight=cw).item(),
                       val_auc=roc_auc_score(vy, vprob),
                       val_f1=compute_metrics(vy, vprob, 0.5)["f1"],
                       val_recall=compute_metrics(vy, vprob, 0.5)["recall"],
                       lr_backbone=opt.param_groups[0]["lr"])
            hist.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=ep)
            print(f"[{model_name}] ep {ep:2d} | train_loss {row['train_loss']:.4f} | val_loss {row['val_loss']:.4f}"
                  f" | val_auc {row['val_auc']:.4f} | val_f1 {row['val_f1']:.4f} | {time.time() - t0:.0f}s", flush=True)
            if row["val_auc"] > best_auc:
                best_auc, bad, best_state = row["val_auc"], 0, copy.deepcopy(model.state_dict())
                best_epoch = ep
            else:
                bad += 1
                if bad >= tc["patience"]:
                    print(f"[{model_name}] early stopping at epoch {ep}")
                    break
        train_minutes = (time.time() - t_start) / 60
        model.load_state_dict(best_state)

        # ---- calibration + threshold on validation, then a single pass on test
        vlog, vy = predict_logits(model, loaders["val"], device)
        tlog, ty = predict_logits(model, loaders["test"], device)
        T = fit_temperature(vlog, vy)
        vp_cal = (vlog / T).softmax(1)[:, 1].numpy()
        thr = youden_threshold(vy, vp_cal)
        tp_raw = tlog.softmax(1)[:, 1].numpy()
        tp_cal = (tlog / T).softmax(1)[:, 1].numpy()
        m_raw = compute_metrics(ty, tp_raw, 0.5)
        m_cal = compute_metrics(ty, tp_cal, thr)
        mlflow.log_metrics({"best_val_auc": best_auc, "best_epoch": best_epoch, "temperature": T,
                            "threshold": thr, "train_minutes": train_minutes})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_cal.items()})
        mlflow.log_metrics({f"test_raw_{k}": v for k, v in m_raw.items()})

        # ---- artifacts: history, plots, predictions, model
        hist_df = pd.DataFrame(hist)
        hist_df.to_csv(art_dir / f"{model_name}_history.csv", index=False)
        plot_curves(hist_df, model_name, art_dir / f"{model_name}_training_curves.png")
        plot_eval(ty, tp_raw, tp_cal, thr, model_name, art_dir / f"{model_name}_evaluation.png")
        pd.DataFrame({"cpath": dfs["test"].cpath, "y": ty, "p_raw": tp_raw, "p_cal": tp_cal}).to_csv(
            art_dir / f"{model_name}_test_predictions.csv", index=False)
        meta = dict(model=model_name, temperature=T, threshold=thr, img_size=tc["img_size"],
                    dropout=tc["dropout"], best_val_auc=best_auc, best_epoch=best_epoch, classes=CLASSES,
                    run_id=mlflow.active_run().info.run_id)
        results = dict(**meta, train_minutes=train_minutes, epochs_run=len(hist),
                       test=m_cal, test_raw=m_raw)
        write_json(results, art_dir / f"{model_name}_results.json")
        bundle = mod_dir / f"{model_name}.pt"
        save_bundle(model, meta, bundle)
        for f in [f"{model_name}_history.csv", f"{model_name}_training_curves.png",
                  f"{model_name}_evaluation.png", f"{model_name}_results.json"]:
            mlflow.log_artifact(str(art_dir / f), "results")
        mlflow.log_artifact(str(bundle), "model")
        print(f"[{model_name}] best val AUC {best_auc:.4f} | test AUC {m_cal['roc_auc']:.4f} | "
              f"test recall {m_cal['recall']:.4f} | test F1 {m_cal['f1']:.4f} | {train_minutes:.1f} min\n")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model", default=None, help="train only this model")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-class-weights", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.no_class_weights:
        cfg["train"]["class_weighted_loss"] = False

    mlflow.set_tracking_uri(rpath(cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    print("Device:", get_device())
    dfs, loaders = make_loaders(cfg)
    names = [args.model] if args.model else [r["model"] for r in cfg["runs"]]
    for name in names:
        train_one(cfg, name, dfs, loaders)


if __name__ == "__main__":
    main()
