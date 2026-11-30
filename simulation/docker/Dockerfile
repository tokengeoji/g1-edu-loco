# Author: Codex
FROM ubuntu:22.04 AS thermal-build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY src/g1_health_monitor/ ./
RUN c++ -std=c++17 -O2 -fPIC -shared temperature_replay.cpp -o libg1_temperature.so

FROM ubuntu:22.04

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git python3-pip python-is-python3 \
        libegl1 libgl1 libgl1-mesa-dri libglfw3 libglx0 libosmesa6 libusb-1.0-0 \
        libxcursor1 libxi6 libxinerama1 libxrandr2 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/g1
COPY simulation/setup.sh simulation/requirements.txt simulation/
RUN bash simulation/setup.sh --container
COPY simulation/policy/prepare.py simulation/policy/
RUN python simulation/policy/prepare.py
COPY simulation/ simulation/
COPY src/ src/
COPY --from=thermal-build /build/libg1_temperature.so simulation/vendor/
RUN install -m 0755 simulation/docker/g1 /usr/local/bin/g1

RUN useradd --uid 1000 --create-home --shell /bin/bash sim \
    && chmod 0755 simulation/vendor/unitree_mujoco simulation/vendor/unitree_rl_gym \
    && chmod -R a+rX simulation/vendor/hiking_stair \
    && install -d -o sim -g sim /opt/g1/simulation/runs /workspace
COPY --chown=sim:sim workspace/first_walk.py workspace/stand_walk_trial.py workspace/inspect_camera.py /workspace/
ENV PYTHONPATH=/opt/g1:/opt/g1/src
USER sim
CMD ["g1", "service"]
