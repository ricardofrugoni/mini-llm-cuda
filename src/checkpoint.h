#pragma once
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Config {
    int32_t dim, hiddenDim, layers, heads, kvHeads, vocabSize, maxTokens;
    int headSize() const { return dim / heads; }
    int kvDim() const { return headSize() * kvHeads; }
};

struct Weights {
    const float *embedding, *attentionNorm, *query, *key, *value, *attentionOut;
    const float *ffnNorm, *gate, *down, *up, *finalNorm, *classifier;
};

class Checkpoint {
public:
    explicit Checkpoint(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error("Não foi possível abrir " + path);
        const size_t weightBytes = static_cast<size_t>(file.tellg()) - sizeof(Config);
        file.seekg(0);
        file.read(reinterpret_cast<char*>(&config_), sizeof(Config));
        data_.resize(weightBytes / sizeof(float));
        file.read(reinterpret_cast<char*>(data_.data()), weightBytes);
        if (!file) throw std::runtime_error("Arquivo incompleto: " + path);
        mapWeights();
    }

    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    const Config& config() const { return config_; }
    const Weights& weights() const { return weights_; }
    const std::vector<float>& data() const { return data_; }

private:
    void mapWeights() {
        // Vocabulário negativo indica classificador separado do embedding.
        const bool sharedClassifier = config_.vocabSize > 0;
        config_.vocabSize = std::abs(config_.vocabSize);

        const size_t dim = config_.dim, hidden = config_.hiddenDim;
        const size_t layers = config_.layers, kvDim = config_.kvDim();
        const float* cursor = data_.data();
        auto take = [&](size_t count) {
            const float* start = cursor;
            cursor += count;
            return start;
        };

        weights_.embedding = take(config_.vocabSize * dim);
        weights_.attentionNorm = take(layers * dim);
        weights_.query = take(layers * dim * dim);
        weights_.key = take(layers * dim * kvDim);
        weights_.value = take(layers * dim * kvDim);
        weights_.attentionOut = take(layers * dim * dim);
        weights_.ffnNorm = take(layers * dim);
        weights_.gate = take(layers * dim * hidden);
        weights_.down = take(layers * dim * hidden);
        weights_.up = take(layers * dim * hidden);
        weights_.finalNorm = take(dim);
        take(static_cast<size_t>(config_.maxTokens) * config_.headSize());
        weights_.classifier =
            sharedClassifier ? weights_.embedding : take(config_.vocabSize * dim);

        if (cursor != data_.data() + data_.size())
            throw std::runtime_error("Tamanho do checkpoint não confere com o cabeçalho");
    }

    Config config_{};
    Weights weights_{};
    std::vector<float> data_;
};
