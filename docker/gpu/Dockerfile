# Author: Codex (IIC)
# PC2 Orin SM87, JetPack 5.1.1 / L4T 35.3.1. Build from the local CPU image.
FROM g1-jsj:base
LABEL org.iic.g1.role="operator-gpu"
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /opt/g1-stair
COPY docker/gpu/requirements.txt /tmp/b0-graph.txt
COPY docker/gpu/jetson-r35.3.sha256 docker/stair/requirements.txt ./
# Extract only user-space packages. The host driver comes from the NVIDIA runtime.
RUN set -eu; test "$(dpkg --print-architecture)" = arm64; \
    echo 'a4db103653db78540d141ff4dc55216b83e5298280e639b2ad54a84ac2fae9a5  /opt/unitree_sdk2_python/unitree_sdk2py/utils/lib/crc_aarch64.so' | sha256sum -c -; \
    while read -r sha path; do \
      curl --retry 3 -fsSL "https://repo.download.nvidia.com/jetson/common/$path" -o /tmp/pkg.deb; \
      echo "$sha  /tmp/pkg.deb" | sha256sum -c -; \
      dpkg-deb -x /tmp/pkg.deb /; \
    done < jetson-r35.3.sha256; rm /tmp/pkg.deb; ldconfig
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/cuda-11.4/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu/tegra:${LD_LIBRARY_PATH}
RUN set -eu; wheel=/tmp/onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl; \
    curl --retry 3 -fsSL https://nvidia.box.com/shared/static/iizg3ggrtdkqawkmebbfixo7sce6j365.whl -o "$wheel"; \
    echo "44c82c33c41a0670702c67af1f1425002d57f66d5efb971b35e86067d0e971d9  $wheel" | sha256sum -c -; \
    grep -v '^onnxruntime==' requirements.txt > /tmp/gpu-requirements.txt; \
    python3 -m pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: --target wheels -r /tmp/gpu-requirements.txt -r /tmp/b0-graph.txt; \
    python3 -m pip install --no-index --no-deps --target wheels "$wheel"; rm "$wheel"; \
    PYTHONPATH="$PWD/wheels:$PYTHONPATH" python3 -c 'import onnxruntime as ort; assert "CUDAExecutionProvider" in ort.get_available_providers()'
COPY docker/gpu/install-codex docker/gpu/
# The installer verifies the CLI in a disposable home. Keep its temp aliases out of the image.
RUN bash docker/gpu/install-codex && test -x /usr/local/bin/codex
COPY src/g1stairs/ src/g1stairs/
COPY src/g1_teleop/ src/g1_teleop/
COPY evaluation/hardware/*.py evaluation/hardware/*.cu evaluation/hardware/
RUN set -eu; for file in src/g1stairs/camera/yuyv_cuda src/g1stairs/geometry/projection evaluation/hardware/stair_depth; do \
      /usr/local/cuda-11.4/bin/nvcc -O3 --std=c++14 -arch=sm_87 --cudart=static -Xcompiler=-fPIC \
        --shared "$file.cu" -o "${file%/*}/_${file##*/}.so"; \
    done
COPY simulation/teleop/b0_stairs.py simulation/teleop/stop_balance.py simulation/teleop/
COPY docker/tools/ docker/tools/
COPY docker/gpu/ docker/gpu/
COPY docker/stair/requirements.txt docker/stair/
COPY docs/real/ docs/real/
COPY AGENTS.md ./
COPY AGENTS.md /workspace/
ENV PYTHONPATH=/opt/g1-stair/src:/opt/g1-stair/native:${PYTHONPATH}
RUN set -eu; cmake -S src/g1_teleop/native -B /tmp/g1-gpu-build -DCMAKE_BUILD_TYPE=Release \
      -DG1_USERCTRL=ON -Dunitree_sdk2_DIR=/opt/unitree_robotics/lib/cmake/unitree_sdk2; \
    cmake --build /tmp/g1-gpu-build --parallel 2; cmake --install /tmp/g1-gpu-build --prefix "$PWD/native"; \
    chmod 755 docker/tools/{g1,g1-stair,pc2.sh}; \
    ln -sf "$PWD/docker/tools/g1" /usr/local/bin/g1; ln -sf "$PWD/docker/tools/g1-stair" /usr/local/bin/g1-stair; \
    ln -sf "$PWD/docker/tools/pc2.sh" /usr/local/bin/g1-pc2-create-command; \
    ln -s "$PWD" /workspace/g1-source; \
    printf '%s\n' 'PS1="[G1 NVIDIA] \w\\$ "' >> /root/.bashrc; \
    mkdir -p /workspace/runs /run/g1-tools; \
    python3 -c 'import _g1_loco, g1_teleop, g1stairs; assert all(m.__file__.startswith("/opt/g1-stair/") for m in (_g1_loco,g1_teleop,g1stairs))'; \
    python3 -m unittest discover -s src/g1_teleop -t src -q; \
    python3 -m unittest discover -s src/g1stairs/camera -t src -q; \
    python3 -m unittest discover -s src/g1stairs/geometry -t src -q; \
    PYTHONPATH="$PWD/wheels:/opt/unitree_sdk2_python:$PYTHONPATH" python3 -m unittest discover -s evaluation/hardware -q; \
    g1-stair --help >/dev/null; g1 camera start --help >/dev/null
ENV G1_B0_BACKEND=cuda G1_CAMERA_COLOR_BACKEND=cuda G1_STAIR_PROJECTION_BACKEND=cuda
WORKDIR /workspace
CMD ["g1", "camera", "keep-alive"]
