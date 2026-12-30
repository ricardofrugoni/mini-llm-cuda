#include "cuda_transformer.h"
#include "device_buffer.h"
#include "device_matvec.h"

namespace {

constexpr float NORM_EPSILON = 1e-5f;
constexpr float ROPE_BASE = 10000.0f;
// As reduções em árvore exigem uma potência de 2.
constexpr int BLOCK_SIZE = 256;

struct Sum {
    __device__ float operator()(float a, float b) const { return a + b; }
};

struct Max {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template <typename Operation>
__device__ float reduceBlock(float* shared, float value, Operation combine) {
    const int thread = threadIdx.x;
    shared[thread] = value;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (thread < half) shared[thread] = combine(shared[thread], shared[thread + half]);
        __syncthreads();
    }
    const float result = shared[0];
    __syncthreads();
    return result;
}

__global__ void rmsNorm(const float* state, const float* scale, float* normalized, int dim) {
    __shared__ float shared[BLOCK_SIZE];
    float squares = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) squares += state[i] * state[i];
    squares = reduceBlock(shared, squares, Sum());
    const float inverse = 1.0f / sqrtf(squares / dim + NORM_EPSILON);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) normalized[i] = scale[i] * inverse * state[i];
}

__global__ void rotate(float* vector, int size, int headSize, int position) {
    const int i = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= size) return;
    const float exponent = (i % headSize) / static_cast<float>(headSize);
    const float angle = position / powf(ROPE_BASE, exponent);
    const float cosine = cosf(angle), sine = sinf(angle);
    const float even = vector[i], odd = vector[i + 1];
    vector[i] = even * cosine - odd * sine;
    vector[i + 1] = even * sine + odd * cosine;
}

// Cada bloco calcula uma cabeça de atenção.
__global__ void attendHeads(const float* queries, const float* keys, const float* values,
                            float* allScores, float* attended, Config config, int position) {
    __shared__ float shared[BLOCK_SIZE];
    const int head = blockIdx.x, thread = threadIdx.x, threads = blockDim.x;
    const int headSize = config.dim / config.heads, kvDim = headSize * config.kvHeads;
    const int kvOffset = head / (config.heads / config.kvHeads) * headSize;
    const float* query = queries + head * headSize;
    float* scores = allScores + head * config.maxTokens;

    float peak = -INFINITY;
    for (int t = thread; t <= position; t += threads) {
        const float* key = keys + t * kvDim + kvOffset;
        float dot = 0.0f;
        for (int i = 0; i < headSize; ++i) dot += query[i] * key[i];
        scores[t] = dot / sqrtf(static_cast<float>(headSize));
        peak = fmaxf(peak, scores[t]);
    }
    peak = reduceBlock(shared, peak, Max());

    float total = 0.0f;
    for (int t = thread; t <= position; t += threads) {
        scores[t] = expf(scores[t] - peak);
        total += scores[t];
    }
    total = reduceBlock(shared, total, Sum());

    for (int i = thread; i < headSize; i += threads) {
        float sum = 0.0f;
        for (int t = 0; t <= position; ++t) sum += scores[t] * values[t * kvDim + kvOffset + i];
        attended[head * headSize + i] = sum / total;
    }
}

__global__ void swiGlu(float* gate, const float* up, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) gate[i] *= up[i] / (1.0f + expf(-gate[i]));
}

__global__ void addResidual(float* state, const float* projected, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) state[i] += projected[i];
}

int blocksFor(int elements) { return (elements + BLOCK_SIZE - 1) / BLOCK_SIZE; }

class CudaTransformer : public LanguageModel {
public:
    CudaTransformer(std::unique_ptr<DeviceMatVec> matvec, const Checkpoint& checkpoint)
        : config_(checkpoint.config()), host_(checkpoint.weights()),
          hostBase_(checkpoint.data().data()), matvec_(std::move(matvec)),
          weights_(checkpoint.data().size()), state_(config_.dim), normalized_(config_.dim),
          query_(config_.dim), attended_(config_.dim), projected_(config_.dim),
          gate_(config_.hiddenDim), up_(config_.hiddenDim),
          scores_(static_cast<size_t>(config_.heads) * config_.maxTokens),
          keys_(cacheSize()), values_(cacheSize()), deviceLogits_(config_.vocabSize),
          logits_(config_.vocabSize) {
        check(cudaMemcpy(weights_.get(), hostBase_, checkpoint.data().size() * sizeof(float),
                         cudaMemcpyHostToDevice));
    }

    const std::vector<float>& forward(int token, int position) override {
        const float* embedding = onDevice(host_.embedding) + static_cast<size_t>(token) * config_.dim;
        check(cudaMemcpy(state_.get(), embedding, config_.dim * sizeof(float),
                         cudaMemcpyDeviceToDevice));
        for (int layer = 0; layer < config_.layers; ++layer) {
            attention(layer, position);
            feedForward(layer);
        }
        normalize(host_.finalNorm);
        multiply(host_.classifier, config_.vocabSize, config_.dim, normalized_, deviceLogits_.get());
        check(cudaGetLastError());
        check(cudaMemcpy(logits_.data(), deviceLogits_.get(), logits_.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        return logits_;
    }

private:
    size_t cacheSize() const {
        return static_cast<size_t>(config_.layers) * config_.maxTokens * config_.kvDim();
    }

    const float* onDevice(const float* hostWeight) const {
        return weights_.get() + (hostWeight - hostBase_);
    }

    void multiply(const float* hostMatrix, int rows, int cols,
                  const DeviceBuffer& input, float* output) {
        matvec_->run(onDevice(hostMatrix), rows, cols, input.get(), output);
    }

    void normalize(const float* hostScale) {
        rmsNorm<<<1, BLOCK_SIZE>>>(state_.get(), onDevice(hostScale), normalized_.get(), config_.dim);
    }

    void applyRope(float* vector, int size, int position) {
        rotate<<<blocksFor(size / 2), BLOCK_SIZE>>>(vector, size, config_.headSize(), position);
    }

    void addProjected() {
        addResidual<<<blocksFor(config_.dim), BLOCK_SIZE>>>(state_.get(), projected_.get(), config_.dim);
    }

    void attention(int layer, int position) {
        const int dim = config_.dim, kvDim = config_.kvDim();
        const size_t square = static_cast<size_t>(layer) * dim * dim;
        const size_t rectangular = static_cast<size_t>(layer) * dim * kvDim;
        const size_t cache = static_cast<size_t>(layer) * config_.maxTokens * kvDim;
        float* keys = keys_.get() + cache;
        float* values = values_.get() + cache;
        float* key = keys + static_cast<size_t>(position) * kvDim;
        float* value = values + static_cast<size_t>(position) * kvDim;

        normalize(host_.attentionNorm + layer * dim);
        multiply(host_.query + square, dim, dim, normalized_, query_.get());
        multiply(host_.key + rectangular, kvDim, dim, normalized_, key);
        multiply(host_.value + rectangular, kvDim, dim, normalized_, value);
        applyRope(query_.get(), dim, position);
        applyRope(key, kvDim, position);
        attendHeads<<<config_.heads, BLOCK_SIZE>>>(query_.get(), keys, values, scores_.get(),
                                                   attended_.get(), config_, position);
        multiply(host_.attentionOut + square, dim, dim, attended_, projected_.get());
        addProjected();
    }

    void feedForward(int layer) {
        const int dim = config_.dim, hidden = config_.hiddenDim;
        const size_t offset = static_cast<size_t>(layer) * dim * hidden;

        normalize(host_.ffnNorm + layer * dim);
        multiply(host_.gate + offset, hidden, dim, normalized_, gate_.get());
        multiply(host_.up + offset, hidden, dim, normalized_, up_.get());
        swiGlu<<<blocksFor(hidden), BLOCK_SIZE>>>(gate_.get(), up_.get(), hidden);
        multiply(host_.down + offset, dim, hidden, gate_, projected_.get());
        addProjected();
    }

    const Config config_;
    const Weights host_;
    const float* hostBase_;
    std::unique_ptr<DeviceMatVec> matvec_;
    DeviceBuffer weights_, state_, normalized_, query_, attended_, projected_;
    DeviceBuffer gate_, up_, scores_, keys_, values_, deviceLogits_;
    std::vector<float> logits_;
};

}

std::unique_ptr<LanguageModel> createCudaTransformer(const std::string& kernel,
                                                     const Checkpoint& checkpoint) {
    return std::unique_ptr<LanguageModel>(
        new CudaTransformer(createDeviceMatVec(kernel), checkpoint));
}
