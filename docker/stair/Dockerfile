# Author: Codex (IIC)
# Use the locally built PC2 operator image. No model files, credentials or device access at build time.
FROM g1-jsj:base
LABEL org.iic.g1.role="stair-shadow"
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /opt/g1-stair
COPY docker/stair/requirements.txt ./
RUN set -e; test "$(dpkg --print-architecture)" = arm64; \
    test "$(git -C /opt/unitree_sdk2_python rev-parse HEAD)" = 814556d15970dd2ecf1c9984e845ca02ab07e206; \
    echo 'a4db103653db78540d141ff4dc55216b83e5298280e639b2ad54a84ac2fae9a5  /opt/unitree_sdk2_python/unitree_sdk2py/utils/lib/crc_aarch64.so' | sha256sum -c -; \
    python3 -m pip install --no-cache-dir --only-binary=:all: --no-deps --require-hashes \
      --target /opt/g1-stair/wheels -r requirements.txt

# Use the SDK checkout for CRC. The upstream Python wheel may omit its native library.
ENV PYTHONPATH=/opt/g1-stair/wheels:/opt/unitree_sdk2_python:/opt/g1-stair/src:${PYTHONPATH} \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY src/g1_teleop/__init__.py src/g1_teleop/control.py src/g1_teleop/stair_sensors.py \
    src/g1_teleop/single_step.py src/g1_teleop/sole_geometry.py ./src/g1_teleop/
COPY src/g1stairs/__init__.py src/g1stairs/session.py ./src/g1stairs/
COPY src/g1stairs/monitoring/__init__.py src/g1stairs/monitoring/telemetry.py ./src/g1stairs/monitoring/
COPY src/g1stairs/camera/__init__.py src/g1stairs/camera/realsense.py src/g1stairs/camera/shared_depth.py src/g1stairs/camera/keepalive.py ./src/g1stairs/camera/
COPY simulation/teleop/stop_balance.py simulation/teleop/b0_stairs.py ./simulation/teleop/
COPY evaluation/hardware/*.py ./evaluation/hardware/
COPY docker/tools/pc2.sh ./pc2.sh
RUN set -e; \
    printf '%s\n' '#!/bin/bash' 'exec python3 -B /opt/g1-stair/evaluation/hardware/pc2_stairs.py "$@"' > /usr/local/bin/g1-stair; \
    printf '%s\n' '#!/bin/bash' 'exec python3 -B /opt/g1-stair/evaluation/hardware/pc2_fetch.py "$@"' > /usr/local/bin/g1-stair-fetch; \
    printf '%s\n' '#!/bin/bash' 'source /opt/g1-stair/pc2.sh' 'print_create_command /sys stair-shadow' > /usr/local/bin/g1-stair-create-command; \
    chmod 0755 /usr/local/bin/g1-stair{,-fetch,-create-command}; \
    printf '%s\n' 'PS1="[jsj-g1-stair-shadow] \w\$ "' >> /root/.bashrc; \
    python3 -c 'import sys, numpy, onnxruntime, pyrealsense2; from unitree_sdk2py.utils.crc import CRC; from unitree_sdk2py.core.channel import ChannelSubscriber; from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as State; assert sys.version_info[:2] == (3,8) and numpy.__version__ == "1.24.4" and onnxruntime.__version__ == "1.17.3" and "CPUExecutionProvider" in onnxruntime.get_available_providers(); s = State(); c = CRC(); before = c.Crc(s); s.motor_state[0].q = .1; assert c.Crc(s) != before'; \
    python3 -m unittest discover -s evaluation/hardware -q; \
    g1-stair --help >/dev/null
WORKDIR /workspace
CMD ["sleep", "infinity"]
