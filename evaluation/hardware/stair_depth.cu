// Author: Codex (IIC)
// Match b0_replay.normalized on the calibrated 18 x 32 Z16 rays.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int width = 32, height = 18, count = width * height;
struct Buffers {
    uint16_t raw[count];
    float image[count];
};

__device__ int reflect(int i, int size) {
    return i < 0 ? -i : (i >= size ? 2 * size - 2 - i : i);
}

__global__ void normalize(Buffers* data, double scale) {
    int x = threadIdx.x, y = blockIdx.x;
    constexpr double edge = 0.274068619061197;
    double sum = 0.;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            auto raw = data->raw[reflect(y+j, height)*width + reflect(x+i, width)];
            double meters = raw ? fmin(raw * scale, 2.5) : 2.5;
            sum += meters * (i ? edge : 1.-2.*edge) * (j ? edge : 1.-2.*edge);
        }
    }
    data->image[y*width+x] = static_cast<float>(sum/2.5);
}
}  // namespace

extern "C" const char* depth_alloc(void** storage) {
    auto err = cudaMalloc(storage, sizeof(Buffers));
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
extern "C" const char* depth_run(Buffers* storage, const uint16_t* raw, double scale, float* out) {
    auto err = cudaMemcpy(storage->raw, raw, sizeof(storage->raw), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return cudaGetErrorString(err);
    normalize<<<height,width>>>(storage, scale);
    err = cudaGetLastError();
    if (err != cudaSuccess) return cudaGetErrorString(err);
    err = cudaMemcpy(out, storage->image, sizeof(storage->image), cudaMemcpyDeviceToHost);
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
extern "C" void depth_free(void* storage) {
    cudaFree(storage);
}
