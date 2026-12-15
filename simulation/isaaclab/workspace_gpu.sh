# Author: Codex (IIC)
# Source from Bash inside the workspace container before installing or running tools.
actual_gpu=$(nvidia-smi --query-gpu=uuid,name,pci.bus_id --format=csv,noheader)
uuid=${actual_gpu%%,*}
if [[ ! $uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ||
      "$actual_gpu" != "$uuid, NVIDIA RTX A6000, 00000000:67:00.0" ]]; then
    echo "Expected only the RTX A6000 at 00000000:67:00.0; received: $actual_gpu" >&2
    return 2
fi
gpu_pin=/workspace/.jsj-g1-gpu-uuid
if [[ ${G1_EXPECTED_GPU_UUID:-$uuid} != "$uuid" ||
      ( -f "$gpu_pin" && $(cat "$gpu_pin") != "$uuid" ) ]]; then
    echo "GPU UUID differs from the initial allocation: $actual_gpu" >&2
    return 2
fi
if [[ ! -f "$gpu_pin" ]]; then
    printf '%s\n' "$uuid" > "$gpu_pin.tmp"
    mv "$gpu_pin.tmp" "$gpu_pin"
fi
export G1_EXPECTED_GPU_UUID="$uuid"
