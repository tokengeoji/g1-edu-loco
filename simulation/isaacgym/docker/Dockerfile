# Author: Codex (IIC)
FROM ubuntu:20.04
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git g++ ninja-build python3-dev python3-pip python-is-python3 \
        libegl1 libgl1 libglx0 libvulkan1 libx11-6 libxcursor1 libxi6 libxinerama1 libxrandr2 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --upgrade pip==25.0.1 setuptools==75.3.4 wheel==0.45.1
# Linux x86_64 PyTorch 2.3.1 wheels on PyPI depend on the CUDA 12.1 runtime.
RUN python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
        numpy==1.20.0 scipy==1.9.3 Pillow==9.5.0 imageio==2.35.1 \
        matplotlib==3.6.3 tensorboard==2.14.0 PyYAML==6.0.2 ninja==1.11.1.3

RUN --mount=type=bind,source=simulation/vendor/isaacgym-sdk/IsaacGym_Preview_4_Package.tar.gz,target=/tmp/sdk.tar.gz \
    echo 'c51d77ac1144b91b356f439c7313d8d59468147e37187ebffe7cdbc3154fdb8f  /tmp/sdk.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/sdk.tar.gz -C /opt \
    && python -m pip install --use-pep517 --no-build-isolation --no-deps -e /opt/isaacgym/python
RUN git init -q /opt/rsl_rl \
    && git -C /opt/rsl_rl fetch -q --depth 1 https://github.com/leggedrobotics/rsl_rl.git 2ad79cf0caa85b91721abfe358105f869a784121 \
    && git -C /opt/rsl_rl checkout -q --detach FETCH_HEAD \
    && python -m pip install --use-pep517 --no-build-isolation --no-deps -e /opt/rsl_rl
RUN git init -q /opt/unitree_rl_gym \
    && git -C /opt/unitree_rl_gym fetch -q --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git 276801e46c5d433564f24658bac64f254b7d2d4b \
    && git -C /opt/unitree_rl_gym checkout -q --detach FETCH_HEAD \
    && python -m pip install --use-pep517 --no-build-isolation -e /opt/unitree_rl_gym \
    && python -m pip check \
    && git -C /opt/unitree_rl_gym diff --exit-code HEAD
ENV PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
RUN useradd --uid 1000 --create-home --shell /bin/bash sim \
    && git config --system --add safe.directory /opt/unitree_rl_gym \
    && install -d -o sim -g sim /opt/unitree_rl_gym/logs
WORKDIR /opt/unitree_rl_gym
USER sim
# Upstream play requires a runner checkpoint produced by upstream train.
CMD ["sleep", "infinity"]
