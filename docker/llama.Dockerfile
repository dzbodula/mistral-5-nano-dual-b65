# Offline reference tooling: llama.cpp PR #35028 (CPU backend) + its GGUF converter.
# Build: docker build -t nemochonk-llama:1 -f docker/llama.Dockerfile docker
FROM python:3.12-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends cmake build-essential git ninja-build && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy safetensors sentencepiece transformers "mistral-common>=1.8" protobuf
