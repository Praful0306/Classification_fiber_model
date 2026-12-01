FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    TORCH_HOME=/tmp/torch_cache \
    MPLCONFIGDIR=/tmp/mpl_cache \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/models /tmp/hf_cache /tmp/torch_cache /tmp/mpl_cache && chmod -R 777 /app/models /tmp

EXPOSE 7860

CMD ["streamlit", "run", "src/ui/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
