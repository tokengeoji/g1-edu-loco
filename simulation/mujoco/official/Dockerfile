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
COPY simulation/mujoco/official/run_viewer.py /usr/local/bin/run_viewer.py
COPY --chmod=755 simulation/mujoco/official/g1-play /usr/local/bin/g1-play

# Fetch only at build time. The simulator runs with Docker networking disabled.
FROM mujoco AS edu-download
RUN python -m pip download --only-binary=:all: --no-deps --dest /bundle/wheels \
        onnxruntime==1.10.0 protobuf==3.20.3 flatbuffers==24.3.25
ARG POLICY_URL=https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0
ADD --checksum=sha256:610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f ${POLICY_URL}/exported/policy.onnx /bundle/policy/policy.onnx
ADD --checksum=sha256:64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63 ${POLICY_URL}/params/deploy.yaml /bundle/policy/deploy.yaml
COPY simulation/mujoco/official/install-edu.sh /bundle/install-edu.sh

FROM scratch AS edu-bundle
COPY --from=edu-download /bundle/ /

FROM mujoco AS edu-runtime
RUN --mount=type=bind,from=edu-bundle,source=/,target=/tmp/edu \
    sh /tmp/edu/install-edu.sh
RUN ln -s /workspace/simulation/mujoco/official/g1-sim /usr/local/bin/g1-sim \
    && ln -s /workspace/simulation/mujoco/official/g1 /usr/local/bin/g1

FROM edu-runtime AS sim-stack
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ADD --checksum=sha256:14c22046f6aae248a37a7bb52000ad1fae29aa1d7ae9fb7aead90bb01ad99355 https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.3.0/ros2-apt-source_1.3.0.focal_all.deb /tmp/ros-source.deb
RUN set -eu; export DEBIAN_FRONTEND=noninteractive; \
    apt-get update; apt-get install -y --no-install-recommends /tmp/ros-source.deb; apt-get update; \
    apt-get install -y --no-install-recommends build-essential cmake python3-dev iproute2 \
      libssl-dev libyaml-cpp-dev python3-colcon-common-extensions python3-numpy \
      ros-foxy-ros-base ros-foxy-sensor-msgs ros-foxy-tf2-msgs ros-foxy-rmw-cyclonedds-cpp \
      ros-foxy-rosidl-generator-dds-idl ros-foxy-rosidl-default-generators; \
    rm -rf /var/lib/apt/lists/* /tmp/ros-source.deb

ARG UNITREE_ROS2_REF=668d1ec5a05d1c38d3306bdca7d59f2ba3581a88
RUN set -e; cd /opt; git init -q unitree_ros2; cd unitree_ros2; \
    git fetch --depth 1 https://github.com/unitreerobotics/unitree_ros2.git "$UNITREE_ROS2_REF"; git checkout -q --detach FETCH_HEAD; \
    cd cyclonedds_ws; git clone --depth 1 --branch 0.10.2 https://github.com/eclipse-cyclonedds/cyclonedds.git src/cyclonedds; \
    export MAKEFLAGS=-j4 CMAKE_BUILD_PARALLEL_LEVEL=4; \
    colcon build --merge-install --executor sequential --packages-select cyclonedds --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_TESTING=OFF; \
    source /opt/ros/foxy/setup.bash; source install/local_setup.bash; \
    colcon build --merge-install --executor sequential --packages-select unitree_api unitree_go unitree_hg \
        --cmake-args -DCycloneDDS_DIR="$PWD/install/lib/cmake/CycloneDDS" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release; \
    rm -rf build log

ARG UNITREE_SDK2_REF=aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1
RUN set -e; git init -q /tmp/sdk2; cd /tmp/sdk2; git fetch --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git "$UNITREE_SDK2_REF"; \
    git checkout -q --detach FETCH_HEAD; cmake -S . -B build -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics; \
    cmake --install build; cd /; rm -rf /tmp/sdk2
ENV CYCLONEDDS_HOME=/opt/unitree_ros2/cyclonedds_ws/install
ARG SDK2PY_REF=814556d15970dd2ecf1c9984e845ca02ab07e206
RUN set -e; python -m pip install --no-binary=cyclonedds cyclonedds==0.10.2; \
    git init -q /tmp/sdk2py; cd /tmp/sdk2py; git fetch --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git "$SDK2PY_REF"; \
    git checkout -q --detach FETCH_HEAD; python -m pip install --no-deps .; cd /; rm -rf /tmp/sdk2py
ENV ROS_DISTRO=foxy ROS_VERSION=2 ROS_PYTHON_VERSION=3 ROS_DOMAIN_ID=0 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file:///opt/g1/loopback.xml \
    AMENT_PREFIX_PATH=/opt/unitree_ros2/cyclonedds_ws/install:/opt/ros/foxy \
    LD_LIBRARY_PATH=/opt/unitree_ros2/cyclonedds_ws/install/lib:/opt/ros/foxy/lib:/opt/ros/foxy/lib/x86_64-linux-gnu \
    PYTHONPATH=/workspace/src:/opt/g1:/opt/unitree_rl_gym:/opt/unitree_ros2/cyclonedds_ws/install/lib/python3.8/site-packages:/opt/ros/foxy/lib/python3.8/site-packages \
    PATH=/opt/ros/foxy/bin:${PATH}
COPY docker/windows/loopback.xml /opt/g1/loopback.xml
COPY docker/tools/verify-foxy.py /opt/g1/verify-foxy.py
RUN --mount=type=bind,source=src/g1_teleop/native,target=/build/native \
    cmake -S /build/native -B /tmp/native -DCMAKE_PREFIX_PATH=/opt/unitree_robotics -DCMAKE_INSTALL_PREFIX=/opt/g1 \
    && cmake --build /tmp/native --parallel 4 && cmake --install /tmp/native && rm -rf /tmp/native \
    && python -c 'import _g1_loco' && python /opt/g1/verify-foxy.py

FROM sim-stack
RUN --mount=type=bind,source=simulation/mujoco/official/sdk,target=/build/server \
    cmake -S /build/server -B /tmp/server -DCMAKE_PREFIX_PATH=/opt/unitree_robotics -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /tmp/server --parallel 4 && cmake --install /tmp/server && rm -rf /tmp/server \
    && install -d -m 1777 /run/g1-tools
USER sim
WORKDIR /workspace
CMD ["sleep", "infinity"]
