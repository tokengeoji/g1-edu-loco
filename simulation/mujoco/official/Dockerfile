# Author: Codex (IIC)
FROM ubuntu:20.04
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git python3-pip python-is-python3 \
        libgl1-mesa-dri libglx-mesa0 libglfw3 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --upgrade pip==25.0.1 setuptools==75.3.4 wheel==0.45.1
# Unitree's G1 inference loop runs on CPU. Use the upstream PyTorch CPU wheel.
RUN python -m pip install \
        'https://download.pytorch.org/whl/cpu/torch-2.3.1%2Bcpu-cp38-cp38-linux_x86_64.whl#sha256=cab92d5101e6db686c5525e04d87cedbcf3a556073d71d07fbe7d1ce09630ffb' \
        numpy==1.20.0 mujoco==3.2.3 PyYAML==6.0.2 \
    && python -m pip check

WORKDIR /opt/unitree_rl_gym
RUN git init -q . \
    && git fetch --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git 276801e46c5d433564f24658bac64f254b7d2d4b \
    && git checkout -q --detach FETCH_HEAD \
    && git config --system --add safe.directory /opt/unitree_rl_gym \
    && useradd --uid 1000 --create-home --shell /bin/bash sim
ENV PYTHONPATH=/opt/unitree_rl_gym
COPY run_viewer.py /usr/local/bin/run_viewer.py
USER sim
CMD ["python", "/usr/local/bin/run_viewer.py", "deploy/deploy_mujoco/deploy_mujoco.py", "g1.yaml"]
