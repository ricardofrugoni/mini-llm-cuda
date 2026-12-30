#pragma once
#include <cstddef>

class MatVec {
public:
    virtual ~MatVec() = default;
    virtual void multiply(const float* matrix, int rows, int cols,
                          const float* input, float* output) = 0;
};

class CpuMatVec : public MatVec {
public:
    void multiply(const float* matrix, int rows, int cols,
                  const float* input, float* output) override {
        for (int row = 0; row < rows; ++row) {
            float sum = 0.0f;
            for (int col = 0; col < cols; ++col)
                sum += matrix[static_cast<size_t>(row) * cols + col] * input[col];
            output[row] = sum;
        }
    }
};
