"""Predict a single chest X-ray from the command line.

Usage:
    python src/predict.py --input path/to/xray.jpeg
    python src/predict.py --input path/to/xray.jpeg --cam artifacts/cam.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_transforms, denorm, grad_cam, load_bundle, overlay_cam, rpath  # noqa: E402


class Predictor:
    def __init__(self, model_path="models/best_model.pt", device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.meta = load_bundle(rpath(model_path), self.device)
        _, self.tf = build_transforms(self.meta["img_size"])

    def __call__(self, image, with_cam=True):
        """image: PIL.Image. Returns dict with label, probability, confidence and optional Grad-CAM overlay."""
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        if with_cam:
            cam, logits = grad_cam(self.model, self.meta["model"], x)
        else:
            with torch.no_grad():
                logits = self.model(x).float().cpu()
            cam = None
        p = float((logits / self.meta["temperature"]).softmax(1)[0, 1])
        label = "PNEUMONIA" if p >= self.meta["threshold"] else "NORMAL"
        rgb = denorm(x[0])
        return dict(label=label, p_pneumonia=p, p_normal=1 - p,
                    confidence=p if label == "PNEUMONIA" else 1 - p,
                    threshold=self.meta["threshold"], model=self.meta["model"],
                    input_rgb=rgb, cam_overlay=overlay_cam(rgb, cam) if cam is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", default="models/best_model.pt")
    ap.add_argument("--cam", default=None, help="save a Grad-CAM overlay PNG here")
    args = ap.parse_args()
    pred = Predictor(args.model)
    out = pred(Image.open(args.input), with_cam=args.cam is not None)
    print(f"Model:       {out['model']}")
    print(f"Prediction:  {out['label']}")
    print(f"P(pneumonia) {out['p_pneumonia']:.4f}  (decision threshold {out['threshold']:.3f})")
    print(f"Confidence:  {out['confidence']:.2%}")
    if args.cam:
        side = np.concatenate([(out["input_rgb"] * 255).astype(np.uint8), out["cam_overlay"]], axis=1)
        Image.fromarray(side).save(args.cam)
        print("Grad-CAM saved to", args.cam)


if __name__ == "__main__":
    main()
