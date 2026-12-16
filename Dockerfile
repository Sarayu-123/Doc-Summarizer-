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

# Install CPU-optimized PyTorch & torchvision first (~200MB instead of ~3GB CUDA wheels), then the rest
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu && \
    python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY . .

EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port 8000 & exec streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
