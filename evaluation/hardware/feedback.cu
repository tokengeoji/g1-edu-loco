// Author: Codex (IIC)
// A single launch evaluates the batch-one F200 row. The generated expression
// contains the exact casts and constants from the locally verified graph.
#include <cuda_runtime.h>
#include <cstring>

namespace {
struct Row {
    float mean[29];
    double joint[29], context[4];
};
__global__ void evaluate(Row input, float* action) {
    const auto& mean = input.mean;
    const auto& joint = input.joint;
    const auto& context = input.context;
    #include "expression.inc"
}
}

extern "C" const char* allocate(float** out) {
    const auto error = cudaMalloc(out, 29*sizeof(float));
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
extern "C" void release(float* out) { cudaFree(out); }

extern "C" const char* feedback(float* buffer, const float* mean, const double* joint,
                                const double* context, float* out) {
    Row row{};
    std::memcpy(row.mean, mean, sizeof(row.mean));
    std::memcpy(row.joint, joint, sizeof(row.joint));
    std::memcpy(row.context, context, sizeof(row.context));
    evaluate<<<1, 1>>>(row, buffer);
    auto error = cudaGetLastError();
    if (error == cudaSuccess)
        error = cudaMemcpy(out, buffer, 29*sizeof(float), cudaMemcpyDeviceToHost);
    return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
