"""Streamlit prediction app: upload a chest X-ray, get the prediction and a Grad-CAM heatmap.

Run locally:   streamlit run app/app.py
Run in Docker: docker run -p 8501:8501 pneumonia-xray-app:1.0
"""
import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import Predictor  # noqa: E402

st.set_page_config(page_title="Pneumonia X-ray Classifier", page_icon="🫁", layout="wide")


@st.cache_resource
def get_predictor():
    return Predictor(ROOT / "models" / "best_model.pt")


st.title("🫁 Pneumonia Detection from Chest X-Rays")
st.caption("Transfer learning with Grad-CAM explanations · SICIP AI/ML Final Project · Md. Tawhid Anwar")

model_file = ROOT / "models" / "best_model.pt"
if not model_file.exists():
    st.error("No trained model found at models/best_model.pt. Run `python src/train.py` and "
             "`python src/evaluate.py` first, then rebuild the Docker image.")
    st.stop()

predictor = get_predictor()
meta = predictor.meta

with st.sidebar:
    st.header("Model information")
    st.write(f"**Architecture:** {meta['model']}")
    st.write(f"**Validation ROC-AUC:** {meta['best_val_auc']:.4f}")
    st.write(f"**Decision threshold:** {meta['threshold']:.3f}")
    st.write(f"**Temperature (calibration):** {meta['temperature']:.3f}")
    st.write(f"**Input size:** {meta['img_size']} px")
    st.markdown("---")
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=True)
    st.markdown("---")
    st.warning("Research and education demo only. Not for clinical use.")

uploaded = st.file_uploader("Upload a chest X-ray image (JPEG or PNG)", type=["jpg", "jpeg", "png"])
samples_dir = ROOT / "app" / "samples"
samples = sorted(samples_dir.glob("*.jp*g")) + sorted(samples_dir.glob("*.png")) if samples_dir.exists() else []
choice = None
if samples:
    choice = st.selectbox("...or try a sample image", ["(none)"] + [s.name for s in samples])

image = None
if uploaded is not None:
    image = Image.open(io.BytesIO(uploaded.read()))
elif choice and choice != "(none)":
    image = Image.open(samples_dir / choice)

if image is None:
    st.info("Upload an image to get a prediction.")
    st.stop()

with st.spinner("Running the model..."):
    out = predictor(image, with_cam=show_cam)

color = "#d62728" if out["label"] == "PNEUMONIA" else "#2ca02c"
st.markdown(f"<h2 style='color:{color};margin-bottom:0'>Prediction: {out['label']}</h2>", unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.metric("Confidence", f"{out['confidence']:.1%}")
c2.metric("P(pneumonia)", f"{out['p_pneumonia']:.3f}")
c3.metric("P(normal)", f"{out['p_normal']:.3f}")
st.progress(min(max(out["p_pneumonia"], 0.0), 1.0), text=f"Pneumonia probability (threshold {out['threshold']:.2f})")

cols = st.columns(2)
cols[0].image(image.convert("RGB"), caption="Uploaded image", width="stretch")
if show_cam and out["cam_overlay"] is not None:
    cols[1].image(out["cam_overlay"], caption="Grad-CAM: regions that pushed the model towards PNEUMONIA",
                  width="stretch")
    st.caption("Red areas had the strongest influence. For a trustworthy prediction they should lie inside the lungs.")
