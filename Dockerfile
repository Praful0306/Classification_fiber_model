FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/hf \
    TORCH_HOME=/app/.cache/torch \
    MPLCONFIGDIR=/tmp/mpl_cache \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/.cache/hf /app/.cache/torch /tmp/mpl_cache && \
    python -c "import timm; timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True, num_classes=0)"

COPY . .

RUN mkdir -p /app/models /tmp/mpl_cache && chmod -R 777 /app/models /app/.cache /tmp

EXPOSE 7860

CMD ["streamlit", "run", "src/ui/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
