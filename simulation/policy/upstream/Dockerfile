# Author: Codex (IIC)
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS base
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git libegl1 libgl1 libglfw3 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

FROM base AS play
ENV UV_PROJECT_ENVIRONMENT=/usr/local UV_LINK_MODE=copy PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir uv==0.13.10
WORKDIR /opt
RUN git init -q mjlab && git -C mjlab fetch -q --depth=1 https://github.com/mujocolab/mjlab.git 0fb8a681136be94ffc636a3dd423cabb97d91f10 && git -C mjlab checkout -q --detach FETCH_HEAD \
 && git init -q InstinctMJ && git -C InstinctMJ fetch -q --depth=1 https://github.com/project-instinct/InstinctMJ.git 6edbc19d4e386ba42ec8a0f8c705ec4a2f983ffb && git -C InstinctMJ checkout -q --detach FETCH_HEAD
WORKDIR /opt/InstinctMJ
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --python /usr/local/bin/python
# Use the dataset directory expected by the unmodified author task.
ENV HOME=/tmp/instinct-home
RUN mkdir -p "/tmp/instinct-home/Xyk/Datasets/data&model" && ln -s /data/parkour_motion_reference "/tmp/instinct-home/Xyk/Datasets/data&model/parkour_motion_reference" && chmod -R a+rwX /tmp/instinct-home
ENTRYPOINT ["instinct-play", "Instinct-Parkour-Target-Amp-G1-Play-v0", "--load-run", "/data", "--checkpoint-file", "/data/model_57000.pt"]
CMD ["--help"]
