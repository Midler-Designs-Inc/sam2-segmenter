FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/sam2:/app/Grounded-SAM-2:/app/Grounded-SAM-2/grounding_dino

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip python3.10-dev \
    git wget libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev zip \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

RUN git clone https://github.com/facebookresearch/sam2.git && \
    cd sam2 && pip install -e . --no-build-isolation

RUN mkdir -p /app/sam2/checkpoints && \
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt \
    -O /app/sam2/checkpoints/sam2_hiera_large.pt

RUN git clone https://github.com/IDEA-Research/Grounded-SAM-2.git && \
    cd Grounded-SAM-2 && pip install -e . --no-build-isolation

RUN cd /app/Grounded-SAM-2/grounding_dino && pip install -e . --no-build-isolation

RUN mkdir -p /app/Grounded-SAM-2/checkpoints && \
    wget -q https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth \
    -O /app/Grounded-SAM-2/checkpoints/groundingdino_swint_ogc.pth

RUN pip install \
    opencv-python-headless Pillow numpy supervision matplotlib \
    hydra-core omegaconf addict yapf pycocotools timm \
    transformers==4.36.2 \
    flask

COPY app/ /app/app/

VOLUME ["/images"]
VOLUME ["/prompts"]

WORKDIR /app/app
EXPOSE 5000
CMD ["python3", "app.py"]
