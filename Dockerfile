# ==============================================================================
# Dockerfile for VGGT 1B AI Server (Pre-packaged Weights)
# Platform: RunPod, FPT GPU Container, or local GPU instances
# ==============================================================================

FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# 1. Thiết lập các biến môi trường hệ thống
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/vggt-space \
    BASE_DIR=/app/vggt_room3d_jobs \
    HF_HOME=/app/hf_cache

# 2. Cài đặt các package hệ thống cần thiết (cho OpenCV, Open3D, git, v.v.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libusb-1.0-0 \
    libsm6 \
    libice6 \
    libxext6 \
    libxrender1 \
    libx11-6 \
    && rm -rf /var/lib/apt/lists/*

# 3. Clone repo VGGT của Hugging Face
WORKDIR /app
RUN git clone https://huggingface.co/spaces/JianyuanWang/VGGT /app/vggt-space

# 4. Cài đặt các thư viện Python & nâng cấp libstdc++ cho Open3D
WORKDIR /app/vggt-space
RUN conda install -y -c conda-forge libstdcxx-ng && \
    pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r requirements_demo.txt && \
    pip install --no-cache-dir fastapi uvicorn python-multipart aiofiles boto3 open3d gdown runpod huggingface-hub==0.24.0 safetensors opencv-python-headless scipy matplotlib shapely transformers timm simple-lama-inpainting

# 5. Tải trước trọng số model VGGT-1B và Object Removal (GroundingDINO + SAM + LaMa) vào cache
ARG HF_TOKEN
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='facebook/VGGT-1B-Commercial', token='${HF_TOKEN}'); snapshot_download(repo_id='IDEA-Research/grounding-dino-tiny'); snapshot_download(repo_id='facebook/sam-vit-base')" && \
    python -c "from simple_lama_inpainting import SimpleLama; SimpleLama()"

# 6. Copy floorplan generator, icons, file API Server chính, object_remover và handler vào thư mục space
COPY floorplan_generator /app/vggt-space/floorplan_generator
COPY icon /app/vggt-space/icon
COPY object_remover.py /app/vggt-space/object_remover.py
COPY backend_api_extended_manhattan.py /app/vggt-space/backend_api_extended_manhattan.py
COPY handler.py /app/vggt-space/handler.py

# 7. Tạo thư mục để lưu các jobs tạm thời
RUN mkdir -p /app/vggt_room3d_jobs && chmod -R 777 /app/vggt_room3d_jobs

# Mở port 8000 của API
EXPOSE 8000

# 8. Khởi chạy RunPod handler
CMD ["python", "-u", "handler.py"]
