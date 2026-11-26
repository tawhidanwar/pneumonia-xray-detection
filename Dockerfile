# Pneumonia X-ray prediction app (Streamlit, CPU inference)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only PyTorch keeps the image small (no CUDA libraries needed for inference)
COPY requirements-app.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements-app.txt

# Only what the app needs: source code, app, config and the exported best model
COPY src/ src/
COPY app/ app/
COPY configs/ configs/
COPY models/best_model.pt models/best_model.pt

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
