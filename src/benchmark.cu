#include "benchmark.h"
#include <chrono>
#include <iostream>
#include "device_buffer.h"
#include "device_matvec.h"

namespace {

struct MatrixGroup {
    const float* first;
    int rows, cols, count;

    size_t elements() const { return static_cast<size_t>(rows) * cols; }
};

double secondsToMultiply(DeviceMatVec& matvec, const MatrixGroup& group, const float* matrices,
                         const DeviceBuffer& input, DeviceBuffer& output, int repetitions) {
    check(cudaDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int repetition = 0; repetition < repetitions; ++repetition)
        for (int i = 0; i < group.count; ++i)
            matvec.run(matrices + i * group.elements(), group.rows, group.cols,
                       input.get(), output.get());
    check(cudaDeviceSynchronize());
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}

void measureBandwidth(const std::string& kernel, const Checkpoint& checkpoint, int repetitions) {
    const Config& config = checkpoint.config();
    const Weights& weights = checkpoint.weights();
    const float* hostBase = checkpoint.data().data();
    const size_t bytes = checkpoint.data().size() * sizeof(float);

    DeviceBuffer deviceWeights(checkpoint.data().size());
    DeviceBuffer input(config.hiddenDim), output(config.vocabSize);
    check(cudaMemcpy(deviceWeights.get(), hostBase, bytes, cudaMemcpyHostToDevice));
    check(cudaMemset(input.get(), 0, config.hiddenDim * sizeof(float)));
    const auto matvec = createDeviceMatVec(kernel);

    // Percorrer todas as camadas evita medir o cache L2 no lugar da memória.
    const MatrixGroup groups[] = {
        {weights.query, config.dim, config.dim, config.layers},
        {weights.gate, config.hiddenDim, config.dim, config.layers},
        {weights.down, config.dim, config.hiddenDim, config.layers},
        {weights.classifier, config.vocabSize, config.dim, 1},
    };
    for (const MatrixGroup& group : groups) {
        const float* matrices = deviceWeights.get() + (group.first - hostBase);
        secondsToMultiply(*matvec, group, matrices, input, output, 1);
        const double seconds =
            secondsToMultiply(*matvec, group, matrices, input, output, repetitions);
        const double gigabytes =
            1e-9 * group.elements() * sizeof(float) * group.count * repetitions;
        std::cout << kernel << " " << group.rows << "x" << group.cols << " "
                  << gigabytes / seconds << " GB/s\n";
    }
}
