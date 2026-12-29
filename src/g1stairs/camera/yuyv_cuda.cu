// Author: Codex (IIC)
// nvcc -O3 --std=c++14 -arch=sm_87 --cudart=static -Xcompiler=-fPIC --shared yuyv_cuda.cu -o _yuyv_cuda.so
#include <cuda_runtime.h>
#include <climits>

namespace {
// BT.601 limited range, fixed point with the same rounding as OpenCV YUY2.
__device__ unsigned char clip_channel(int value) {
    int rounded = (value + (1 << 19)) >> 20;
    return rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);
}

__device__ void convert_pair(const unsigned char* src, unsigned char* dst) {
    int u = src[1] - 128;
    int v = src[3] - 128;
    for (int i = 0; i < 2; ++i) {
        int y = src[i * 2] - 16;
        y = (y < 0 ? 0 : y) * 1220542;
        dst[i * 3]     = clip_channel(y + 2116026 * u);
        dst[i * 3 + 1] = clip_channel(y - 409993 * u - 852492 * v);
        dst[i * 3 + 2] = clip_channel(y + 1673527 * v);
    }
}

__global__ void yuyv_to_bgr(const unsigned char* src, unsigned char* dst, int pairs) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < pairs) convert_pair(src + 4 * p, dst + 6 * p);
}
}  // namespace

// Allocate once per camera session. The host validates each packed frame before
// passing it here. A synchronous readback completes the kernel before ROS publish.
extern "C" const char* yuyv_alloc(void** storage, size_t pixels) {
    if (!pixels || pixels > INT_MAX / 5) return "Invalid CUDA frame size";
    auto status = cudaMalloc(storage, pixels * 5);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char* yuyv_convert(unsigned char* storage, const void* input,
                                    void* output, int pixels) {
    auto dst = storage + 2 * pixels;
    auto status = cudaMemcpy(storage, input, 2 * pixels, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    int pairs = pixels / 2;
    yuyv_to_bgr<<<(pairs + 255) / 256, 256>>>(storage, dst, pairs);
    status = cudaGetLastError();
    if (status != cudaSuccess) return cudaGetErrorString(status);
    status = cudaMemcpy(output, dst, 3 * pixels, cudaMemcpyDeviceToHost);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" void yuyv_free(void* storage) {
    cudaFree(storage);
}
