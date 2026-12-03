# Author: Codex (IIC)
FROM ubuntu:20.04 AS mujoco
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git python3-pip python-is-python3 \
        libgl1-mesa-dri libglx-mesa0 libglfw3 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --upgrade pip==25.0.1 setuptools==75.3.4 wheel==0.45.1
# The Linux x86_64 PyTorch wheel includes CUDA 12.1 support for user code.
RUN python -m pip install torch==2.3.1 \
        numpy==1.20.0 mujoco==3.2.3 PyYAML==6.0.2 \
    && python -m pip check

WORKDIR /opt/unitree_rl_gym
RUN git init -q . \
    && git fetch --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git 276801e46c5d433564f24658bac64f254b7d2d4b \
    && git checkout -q --detach FETCH_HEAD \
    && git config --system --add safe.directory /opt/unitree_rl_gym \
    && useradd --uid 1000 --create-home --shell /bin/bash sim \
    && install -d -o sim -g sim /workspace
ENV PYTHONPATH=/opt/unitree_rl_gym \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
COPY run_viewer.py /usr/local/bin/run_viewer.py
COPY --chmod=755 g1-play /usr/local/bin/g1-play

# Fetch only at build time. The simulator runs with Docker networking disabled.
FROM mujoco AS edu-download
RUN python -m pip download --only-binary=:all: --no-deps --dest /bundle/wheels \
        onnxruntime==1.10.0 protobuf==3.20.3 flatbuffers==24.3.25
ARG POLICY_URL=https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0
ADD --checksum=sha256:610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f ${POLICY_URL}/exported/policy.onnx /bundle/policy/policy.onnx
ADD --checksum=sha256:64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63 ${POLICY_URL}/params/deploy.yaml /bundle/policy/deploy.yaml
COPY install-edu.sh /bundle/install-edu.sh

FROM scratch AS edu-bundle
COPY --from=edu-download /bundle/ /

FROM mujoco
RUN --mount=type=bind,from=edu-bundle,source=/,target=/tmp/edu \
    sh /tmp/edu/install-edu.sh
RUN ln -s /workspace/simulation/mujoco/official/g1-sim /usr/local/bin/g1-sim \
    && ln -s /workspace/simulation/mujoco/official/g1 /usr/local/bin/g1
USER sim
WORKDIR /workspace
CMD ["sleep", "infinity"]
