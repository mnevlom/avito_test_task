FROM python:3.11.14-slim-bookworm

ARG MINIFORGE_VERSION=24.11.3-0
ARG RDAGENT_VERSION=1.0.0

ENV CONDA_DIR=/opt/conda \
    PATH=/opt/conda/bin:/usr/local/bin:/usr/bin:/bin \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl bzip2 strace \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" -o /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p "${CONDA_DIR}" \
    && rm /tmp/miniforge.sh \
    && conda install -y -n base python=3.11 pip=25.2 \
    && conda create -y -n kaggle python=3.11 pip=25.2 coverage=7.6.1 pandas=2.2.3 numpy=2.2.6 scikit-learn=1.6.1 pyarrow=23.0.1 \
    && conda clean -afy \
    && python -m pip install "rdagent==${RDAGENT_VERSION}" \
    && python -c "import rdagent; from rdagent.scenarios.data_science.scen import DataScienceScen"

RUN python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -c "import torch; assert torch.__version__.startswith('2.5.1')"

RUN apt-get update \
    && apt-get install -y --no-install-recommends passwd \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/sbin/groupadd --gid 10001 agent \
    && /usr/sbin/useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin agent

RUN /opt/conda/envs/kaggle/bin/python -m pip install --no-deps lightgbm==4.6.0 \
    && /opt/conda/envs/kaggle/bin/python -c "import lightgbm; assert lightgbm.__version__ == '4.6.0'"

RUN /opt/conda/envs/kaggle/bin/python -m pip install --no-deps xgboost==3.2.0 \
    && /opt/conda/envs/kaggle/bin/python -c "import xgboost; assert xgboost.__version__ == '3.2.0'; assert xgboost.build_info()['USE_CUDA']"

COPY pyproject.toml .
COPY src ./src
RUN python -m pip install --no-deps . \
    && python -c "import fastapi, httpx, uvicorn; print('bounded gateway dependencies available')"
COPY scripts/bounded_smoke.py /workspace/bounded_smoke.py

WORKDIR /workspace
CMD ["python", "-m", "avito_rank.agent_runner", "--", "rdagent", "data_science", "--competition", "avito-ranking"]
