"""Shared helpers: config, models, transforms, Grad-CAM, metrics."""
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["NORMAL", "PNEUMONIA"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MODEL_NAMES = ["resnet50", "densenet121", "efficientnet_b0"]

# The course requires a committed mlruns/ folder, so we use MLflow's file store.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


# ---------------------------------------------------------------- config
def load_config(path="configs/config.yaml"):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        return yaml.safe_load(f)


def rpath(p):
    """Resolve a path relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def patient_id(fname):
    """person1_bacteria_1.jpeg -> person1 ; IM-0115-0001.jpeg -> IM-0115 ;
    NORMAL2-IM-1427-0001.jpeg -> NORMAL2-IM-1427"""
    stem = Path(fname).stem
    m = re.match(r"(person\d+)_", stem)
    if m:
        return m.group(1)
    m = re.match(r"((?:NORMAL\d-)?IM-\d+)-\d+", stem)
    if m:
        return m.group(1)
    return stem


def build_transforms(img_size):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


class CXRDataset(torch.utils.data.Dataset):
    def __init__(self, frame, tf):
        self.paths = [str(rpath(p)) for p in frame.cpath]
        self.labels = frame.label.tolist()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


# ---------------------------------------------------------------- models
def build_model(name, pretrained=True, dropout=0.3):
    """Returns (model, classification_head)."""
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 2))
        head = m.fc
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier.in_features, 2))
        head = m.classifier
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, 2))
        head = m.classifier
    else:
        raise ValueError(f"Unknown model: {name}")
    return m, head


def save_bundle(model, meta, path):
    """Save a compact fp16 checkpoint plus metadata (temperature, threshold...)."""
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "meta": meta}, path)


def load_bundle(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model, _ = build_model(meta["model"], pretrained=False, dropout=meta.get("dropout", 0.3))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    return model.to(device).eval(), meta


# ---------------------------------------------------------------- Grad-CAM
def gradcam_layer(name, model):
    return model.layer4 if name == "resnet50" else model.features


def grad_cam(model, name, x, target=1):
    """Plain Grad-CAM. x: (1,3,H,W) tensor on the model's device. Returns HxW map in [0,1]."""
    store = {}
    layer = gradcam_layer(name, model)
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    model.eval()
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = model(x)
            act = store["act"]
            grad = torch.autograd.grad(logits[0, target], act)[0]
    finally:
        h.remove()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), logits.detach().float().cpu()


def overlay_cam(rgb, cam, alpha=0.45):
    """rgb: HxWx3 float [0,1]; cam: HxW [0,1]. Returns uint8 overlay (jet colormap)."""
    import matplotlib
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return (np.clip((1 - alpha) * rgb + alpha * heat, 0, 1) * 255).astype(np.uint8)


def denorm(t):
    return np.clip(t.permute(1, 2, 0).cpu().numpy() * np.array(STD) + np.array(MEAN), 0, 1)


# ---------------------------------------------------------------- calibration & metrics
def fit_temperature(logits, y):
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    yt = torch.as_tensor(y)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / logT.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logT.exp().item())


def ece_score(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(n_bins) if (idx == b).any()))


def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 1e-6, 1 - 1e-6))


def compute_metrics(y, p, thr):
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                                 confusion_matrix, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), specificity=tn / max(tn + fp, 1),
                f1=f1_score(y, pred, zero_division=0), roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p), ece=ece_score(y, p))


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys).numpy()


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
