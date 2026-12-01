ARG PYTORCH_IMAGE=pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel
FROM ${PYTORCH_IMAGE}

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2
COPY requirements-service.txt .
RUN python -m pip install --no-cache-dir -r requirements-service.txt \
    && useradd --create-home --uid 10001 prefill
COPY serve_prefill.py prefill.py triton_fused_attention.py ./
COPY cuda_ext/ cuda_ext/
USER prefill
EXPOSE 8000
CMD ["python", "serve_prefill.py", "--device", "cuda", "--host", "0.0.0.0", "--port", "8000"]
