#!/bin/sh
# Author: Codex (IIC)
set -eu
bundle=$(dirname "$0")
python -m pip install --no-index --find-links "$bundle/wheels" \
    onnxruntime==1.10.0 protobuf==3.20.3 flatbuffers==24.3.25
python -m pip check
install -d /opt/unitree_g1_velocity
install -m 644 "$bundle"/policy/* /opt/unitree_g1_velocity/
