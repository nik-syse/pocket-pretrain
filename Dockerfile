FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_NCCL_ASYNC_ERROR_HANDLING=1

WORKDIR /workspace

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

RUN pip install --upgrade pip && pip install .

ENTRYPOINT ["pocket-pretrain"]
CMD ["inspect", "--config", "configs/qwen4_200m_fsdp.yaml"]
