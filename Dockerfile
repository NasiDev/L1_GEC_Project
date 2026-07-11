# l1-gec reproducible environment.
#
# Single image covers both fine-tuning (run with `--gpus all` where available)
# and evaluation/reporting (CPU-only invocation of the same image). See
# docs/adr/0001-single-dockerfile-not-compose.md for why this is one image
# rather than a multi-service docker-compose setup.

FROM python:3.10-slim

LABEL maintainer="Nastaran Dadashrostami Sales <nastaran.dadashrostamisales@gmail.com>"
LABEL description="Reproducible environment for l1-gec: L1-transfer-aware GEC research"

# System dependencies required by tokenizers / sentencepiece / build tooling.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install Python dependencies first (separate layer) so that code changes
# don't invalidate the dependency-install cache layer during development.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Install the package itself in editable mode.
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir -e .

# Configs, docs, and tests are mounted or copied at run time depending on
# whether the container is used for development (volume-mounted) or a
# frozen reproduction run (copied in).
COPY configs/ configs/
COPY tests/ tests/

RUN mkdir -p logs data results

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/src

CMD ["bash"]
