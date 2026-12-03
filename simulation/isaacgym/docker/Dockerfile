# Author: Codex (IIC)
FROM ubuntu:20.04 AS deps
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

FROM deps AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install pyrealsense2==2.55.1.6486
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
    && python -m pip install --use-pep517 --no-build-isolation --no-deps -e /opt/unitree_rl_gym
ENV PYTHONPATH=/opt/g1:/opt/g1/src \
    PYTHONUNBUFFERED=1 \
    G1_SIM_SOCKET=/tmp/g1-isaacgym-1000/control.sock \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
RUN useradd --uid 1000 --create-home --shell /bin/bash sim \
    && git config --system --add safe.directory /opt/unitree_rl_gym \
    && git config --system --add safe.directory /opt/rsl_rl \
    && install -d -o sim -g sim /workspace \
    && ln -s /workspace/runs/isaacgym-training /opt/unitree_rl_gym/logs
USER sim
RUN python -c "from isaacgym import gymtorch; import legged_gym.envs; from legged_gym.utils import get_args; import pyrealsense2, PIL.Image"
USER root
RUN python -m pip install python-xlib==0.33
RUN python -m pip install numpy==1.23.5 onnxruntime==1.19.2
# Unitree RL Lab's exported 29-joint velocity policy and its matching deployment parameters.
RUN python - <<'PY'
import hashlib
from pathlib import Path
from urllib.request import urlopen

root = Path("/opt/unitree_g1_velocity")
root.mkdir()
base = ("https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/"
        "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0/")
for path, sha in (
    ("exported/policy.onnx", "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f"),
    ("params/deploy.yaml", "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"),
):
    with urlopen(base + path, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected Unitree file digest: {path}")
    (root / Path(path).name).write_bytes(data)
PY
# Build the same native G1 LocoClient extension used in the robot's PC2 image.
ARG UNITREE_SDK2_REF=aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/* \
    && git init -q /tmp/g1-sdk2 \
    && git -C /tmp/g1-sdk2 fetch --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git "$UNITREE_SDK2_REF" \
    && git -C /tmp/g1-sdk2 checkout -q --detach FETCH_HEAD \
    && cmake -G Ninja -S /tmp/g1-sdk2 -B /tmp/g1-sdk2-build -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics \
    && cmake --install /tmp/g1-sdk2-build \
    && rm -rf /tmp/g1-sdk2 /tmp/g1-sdk2-build
RUN --mount=type=bind,source=src/g1_teleop/native,target=/build/native \
    cmake -G Ninja -S /build/native -B /tmp/g1-loco -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/unitree_robotics -DCMAKE_INSTALL_PREFIX=/opt/g1 \
    && cmake --build /tmp/g1-loco && cmake --install /tmp/g1-loco \
    && rm -rf /tmp/g1-loco && python -c 'import _g1_loco'
RUN --mount=type=bind,source=simulation/isaacgym/loco_sdk,target=/build/sport \
    cmake -G Ninja -S /build/sport -B /tmp/g1-sport -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH=/opt/unitree_robotics -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /tmp/g1-sport && cmake --install /tmp/g1-sport \
    && rm -rf /tmp/g1-sport && install -d -o sim -g sim /run/g1-tools
WORKDIR /opt/g1
RUN --mount=type=bind,source=src/g1_health_monitor,target=/build/health \
    mkdir -p simulation/vendor \
    && c++ -std=c++17 -O2 -fPIC -shared /build/health/temperature_replay.cpp -o simulation/vendor/libg1_temperature.so
COPY simulation/isaacgym/ simulation/isaacgym/
COPY simulation/session/ simulation/session/
COPY simulation/teleop/ simulation/teleop/
COPY simulation/monitoring/ simulation/monitoring/
COPY src/g1_teleop/ src/g1_teleop/
COPY src/g1stairs/ src/g1stairs/
RUN install -m 0755 simulation/isaacgym/docker/g1 /usr/local/bin/g1
COPY --chown=sim:sim workspace/first_walk.py workspace/inspect_camera.py workspace/stand_walk_trial.py /workspace/
USER sim
WORKDIR /workspace
CMD ["g1", "service"]
