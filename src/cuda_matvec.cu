#include "cuda_matvec.h"
#include <algorithm>
#include "device_buffer.h"
#include "device_matvec.h"

namespace {

class CudaMatVec : public MatVec {
public:
    CudaMatVec(std::unique_ptr<DeviceMatVec> matvec, const Checkpoint& checkpoint)
        : matvec_(std::move(matvec)), hostWeights_(checkpoint.data().data()),
          weights_(checkpoint.data().size()), input_(largestVector(checkpoint.config())),
          output_(largestVector(checkpoint.config())) {
        check(cudaMemcpy(weights_.get(), hostWeights_, checkpoint.data().size() * sizeof(float),
                         cudaMemcpyHostToDevice));
    }

    void multiply(const float* matrix, int rows, int cols,
                  const float* input, float* output) override {
        check(cudaMemcpy(input_.get(), input, cols * sizeof(float), cudaMemcpyHostToDevice));
        matvec_->run(weights_.get() + (matrix - hostWeights_), rows, cols,
                     input_.get(), output_.get());
        check(cudaMemcpy(output, output_.get(), rows * sizeof(float), cudaMemcpyDeviceToHost));
    }

private:
    static size_t largestVector(const Config& config) {
        return std::max({config.dim, config.hiddenDim, config.vocabSize});
    }

    std::unique_ptr<DeviceMatVec> matvec_;
    const float* hostWeights_;
    DeviceBuffer weights_, input_, output_;
};

}

std::unique_ptr<MatVec> createCudaMatVec(const std::string& kernel, const Checkpoint& checkpoint) {
    return std::unique_ptr<MatVec>(new CudaMatVec(createDeviceMatVec(kernel), checkpoint));
}
