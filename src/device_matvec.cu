#include "device_matvec.h"
#include <cstdint>
#include <cublas_v2.h>
#include "device_buffer.h"

namespace {

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Erro cuBLAS " + std::to_string(status));
}

__global__ void rowPerThread(const float* matrix, const float* input, float* output,
                             int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (int col = 0; col < cols; ++col)
        sum += matrix[static_cast<size_t>(row) * cols + col] * input[col];
    output[row] = sum;
}

constexpr int WARP_SIZE = 32;

__device__ float dot(float a, float b) { return a * b; }

__device__ float dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ float sumWarp(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

// As 32 threads do warp leem trechos vizinhos da mesma linha.
template <typename Vector>
__global__ void warpPerRow(const Vector* matrix, const Vector* input, float* output,
                           int rows, int vectorsPerRow) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (row >= rows) return;
    const Vector* weights = matrix + static_cast<size_t>(row) * vectorsPerRow;
    float sum = 0.0f;
    for (int i = lane; i < vectorsPerRow; i += WARP_SIZE) sum += dot(weights[i], input[i]);
    sum = sumWarp(sum);
    if (lane == 0) output[row] = sum;
}

class NaiveMatVec : public DeviceMatVec {
public:
    void run(const float* matrix, int rows, int cols, const float* input, float* output) override {
        constexpr int BLOCK_SIZE = 256;
        const int blocks = (rows + BLOCK_SIZE - 1) / BLOCK_SIZE;
        rowPerThread<<<blocks, BLOCK_SIZE>>>(matrix, input, output, rows, cols);
        ::check(cudaGetLastError());
    }
};

template <typename Vector>
class WarpMatVec : public DeviceMatVec {
public:
    void run(const float* matrix, int rows, int cols, const float* input, float* output) override {
        constexpr int BLOCK_SIZE = 128, ROWS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
        constexpr int VECTOR_LENGTH = sizeof(Vector) / sizeof(float);
        if (cols % VECTOR_LENGTH != 0) throw std::runtime_error("Número de colunas não suportado");
        const int blocks = (rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
        warpPerRow<<<blocks, BLOCK_SIZE>>>(asVectors(matrix), asVectors(input), output,
                                           rows, cols / VECTOR_LENGTH);
        ::check(cudaGetLastError());
    }

private:
    static const Vector* asVectors(const float* data) {
        if (reinterpret_cast<uintptr_t>(data) % sizeof(Vector) != 0)
            throw std::runtime_error("Memória desalinhada para leitura vetorial");
        return reinterpret_cast<const Vector*>(data);
    }
};

class CublasMatVec : public DeviceMatVec {
public:
    CublasMatVec() { check(cublasCreate(&handle_)); }
    ~CublasMatVec() override { cublasDestroy(handle_); }
    CublasMatVec(const CublasMatVec&) = delete;
    CublasMatVec& operator=(const CublasMatVec&) = delete;

    void run(const float* matrix, int rows, int cols, const float* input, float* output) override {
        const float alpha = 1.0f, beta = 0.0f;
        // cuBLAS é column-major: a matriz row-major entra como sua transposta.
        check(cublasSgemv(handle_, CUBLAS_OP_T, cols, rows, &alpha, matrix, cols,
                          input, 1, &beta, output, 1));
    }

private:
    cublasHandle_t handle_ = nullptr;
};

}

std::unique_ptr<DeviceMatVec> createDeviceMatVec(const std::string& name) {
    if (name == "ingenuo") return std::unique_ptr<DeviceMatVec>(new NaiveMatVec());
    if (name == "warp") return std::unique_ptr<DeviceMatVec>(new WarpMatVec<float>());
    if (name == "vetorizado") return std::unique_ptr<DeviceMatVec>(new WarpMatVec<float4>());
    if (name == "cublas") return std::unique_ptr<DeviceMatVec>(new CublasMatVec());
    throw std::runtime_error("Backend desconhecido: " + name);
}
