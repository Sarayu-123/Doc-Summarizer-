FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for pdfplumber, camelot (ghostscript, opencv)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ghostscript \
    python3-tk \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-optimized PyTorch first (~180MB instead of ~3GB CUDA wheels), then the rest
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
