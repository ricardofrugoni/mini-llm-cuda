#pragma once
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>
#include "checkpoint.h"
#include "language_model.h"
#include "matvec.h"

class Transformer : public LanguageModel {
public:
    Transformer(std::unique_ptr<MatVec> matvec, const Checkpoint& checkpoint)
        : config_(checkpoint.config()), weights_(checkpoint.weights()), matvec_(std::move(matvec)),
          state_(config_.dim), normalized_(config_.dim), query_(config_.dim),
          attended_(config_.dim), projected_(config_.dim),
          gate_(config_.hiddenDim), up_(config_.hiddenDim), scores_(config_.maxTokens),
          keys_(cacheSize()), values_(cacheSize()), logits_(config_.vocabSize) {}

    const std::vector<float>& forward(int token, int position) override {
        const float* embedding = weights_.embedding + static_cast<size_t>(token) * config_.dim;
        std::copy(embedding, embedding + config_.dim, state_.begin());
        for (int layer = 0; layer < config_.layers; ++layer) {
            attention(layer, position);
            feedForward(layer);
        }
        rmsNorm(weights_.finalNorm);
        matvec_->multiply(weights_.classifier, config_.vocabSize, config_.dim,
                         normalized_.data(), logits_.data());
        return logits_;
    }

private:
    static constexpr float NORM_EPSILON = 1e-5f;
    static constexpr float ROPE_BASE = 10000.0f;

    size_t cacheSize() const {
        return static_cast<size_t>(config_.layers) * config_.maxTokens * config_.kvDim();
    }

    void rmsNorm(const float* scale) {
        float squares = 0.0f;
        for (float value : state_) squares += value * value;
        const float inverse = 1.0f / std::sqrt(squares / config_.dim + NORM_EPSILON);
        for (int i = 0; i < config_.dim; ++i) normalized_[i] = scale[i] * inverse * state_[i];
    }

    void rotate(float* vector, int size, int position) const {
        const int headSize = config_.headSize();
        for (int i = 0; i < size; i += 2) {
            const float exponent = (i % headSize) / static_cast<float>(headSize);
            const float angle = position / std::pow(ROPE_BASE, exponent);
            const float cosine = std::cos(angle), sine = std::sin(angle);
            const float even = vector[i], odd = vector[i + 1];
            vector[i] = even * cosine - odd * sine;
            vector[i + 1] = even * sine + odd * cosine;
        }
    }

    void softmax(int count) {
        const float peak = *std::max_element(scores_.begin(), scores_.begin() + count);
        float total = 0.0f;
        for (int i = 0; i < count; ++i) total += scores_[i] = std::exp(scores_[i] - peak);
        for (int i = 0; i < count; ++i) scores_[i] /= total;
    }

    void attendHead(int head, int position, const float* keys, const float* values) {
        const int headSize = config_.headSize(), kvDim = config_.kvDim();
        const int kvOffset = head / (config_.heads / config_.kvHeads) * headSize;
        const float* query = &query_[head * headSize];
        float* output = &attended_[head * headSize];

        for (int t = 0; t <= position; ++t) {
            const float* key = keys + t * kvDim + kvOffset;
            float dot = 0.0f;
            for (int i = 0; i < headSize; ++i) dot += query[i] * key[i];
            scores_[t] = dot / std::sqrt(static_cast<float>(headSize));
        }
        softmax(position + 1);

        std::fill(output, output + headSize, 0.0f);
        for (int t = 0; t <= position; ++t) {
            const float* value = values + t * kvDim + kvOffset;
            for (int i = 0; i < headSize; ++i) output[i] += scores_[t] * value[i];
        }
    }

    void attention(int layer, int position) {
        const int dim = config_.dim, kvDim = config_.kvDim();
        const size_t square = static_cast<size_t>(layer) * dim * dim;
        const size_t rectangular = static_cast<size_t>(layer) * dim * kvDim;
        const size_t cache = static_cast<size_t>(layer) * config_.maxTokens * kvDim;
        float* keys = &keys_[cache];
        float* values = &values_[cache];
        float* key = keys + position * kvDim;

        rmsNorm(weights_.attentionNorm + layer * dim);
        matvec_->multiply(weights_.query + square, dim, dim, normalized_.data(), query_.data());
        matvec_->multiply(weights_.key + rectangular, kvDim, dim, normalized_.data(), key);
        matvec_->multiply(weights_.value + rectangular, kvDim, dim, normalized_.data(),
                         values + position * kvDim);
        rotate(query_.data(), dim, position);
        rotate(key, kvDim, position);

        for (int head = 0; head < config_.heads; ++head) attendHead(head, position, keys, values);
        matvec_->multiply(weights_.attentionOut + square, dim, dim, attended_.data(),
                         projected_.data());
        addResidual();
    }

    void feedForward(int layer) {
        const int dim = config_.dim, hidden = config_.hiddenDim;
        const size_t offset = static_cast<size_t>(layer) * dim * hidden;

        rmsNorm(weights_.ffnNorm + layer * dim);
        matvec_->multiply(weights_.gate + offset, hidden, dim, normalized_.data(), gate_.data());
        matvec_->multiply(weights_.up + offset, hidden, dim, normalized_.data(), up_.data());
        for (int i = 0; i < hidden; ++i) gate_[i] *= up_[i] / (1.0f + std::exp(-gate_[i]));
        matvec_->multiply(weights_.down + offset, dim, hidden, gate_.data(), projected_.data());
        addResidual();
    }

    void addResidual() {
        for (int i = 0; i < config_.dim; ++i) state_[i] += projected_[i];
    }

    const Config& config_;
    const Weights& weights_;
    std::unique_ptr<MatVec> matvec_;
    std::vector<float> state_, normalized_, query_, attended_, projected_;
    std::vector<float> gate_, up_, scores_, keys_, values_, logits_;
};
