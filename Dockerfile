FROM nvidia/cuda:12.3.2-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# ==========================================
# SYSTEM DEPENDENCIES
# ==========================================

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    wget \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# PYTHON
# ==========================================

RUN pip3 install --upgrade pip

# ==========================================
# INSTALL PREBUILT CUDA WHEEL
# ==========================================

RUN pip3 install \
    llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu123

# ==========================================
# OTHER PACKAGES
# ==========================================
COPY  requirements.txt .
RUN pip3 install -r requirements.txt

# ==========================================
# DOWNLOAD MODEL
# ==========================================

RUN mkdir -p /models

RUN wget -O /models/qwen.gguf \
https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf

# ==========================================
# COPY APP
# ==========================================

COPY app.py .

EXPOSE 8000

CMD ["python3", "app.py"]