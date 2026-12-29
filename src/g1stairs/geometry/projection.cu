// Author: Codex (IIC)
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>

namespace {
struct Pose { double r[9], t[3]; };

__global__ void project(const unsigned short* depth, const float3* rays, double scale,
                        Pose pose, int count, double3* xyz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (!depth[i]) {
        xyz[i] = make_double3(NAN, NAN, NAN);
        return;
    }
    double z = depth[i] * scale;
    float3 ray = rays[i];
    double a = ray.x * z, b = ray.y * z, c = ray.z * z;
    const double* r = pose.r;
    xyz[i] = make_double3(r[0]*a + r[1]*b + r[2]*c + pose.t[0],
                          r[3]*a + r[4]*b + r[5]*c + pose.t[1],
                          r[6]*a + r[7]*b + r[8]*c + pose.t[2]);
}
}  // namespace

extern "C" const char* project_z16(const unsigned short* depth, const float3* rays,
                                   const double* rotation, const double* translation,
                                   double scale, int count, double3* output) {
    Pose pose;
    std::memcpy(pose.r, rotation, sizeof(pose.r));
    std::memcpy(pose.t, translation, sizeof(pose.t));
    double3* xyz = nullptr;
    auto status = cudaMalloc(&xyz, count * (sizeof(double3) + sizeof(float3) + sizeof(*depth)));
    if (status != cudaSuccess) return cudaGetErrorString(status);
    auto directions = reinterpret_cast<float3*>(xyz + count);
    auto raw = reinterpret_cast<unsigned short*>(directions + count);
    status = cudaMemcpy(directions, rays, count * sizeof(float3), cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
        status = cudaMemcpy(raw, depth, count * sizeof(*depth), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        project<<<(count + 255) / 256, 256>>>(raw, directions, scale, pose, count, xyz);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpy(output, xyz, count * sizeof(double3), cudaMemcpyDeviceToHost);
    cudaFree(xyz);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
