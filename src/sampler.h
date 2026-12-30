#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <vector>

inline int mostLikely(const std::vector<float>& logits) {
    return std::max_element(logits.begin(), logits.end()) - logits.begin();
}

struct SamplingOptions {
    float temperature = 0.0f, repetitionPenalty = 1.0f, topP = 1.0f;
    unsigned int seed = 0;
};

class Sampler {
public:
    explicit Sampler(const SamplingOptions& options) : options_(options), random_(options.seed) {}

    int choose(std::vector<float> logits, const std::vector<int>& history) {
        penalizeRepetition(logits, history);
        return options_.temperature <= 0.0f ? mostLikely(logits) : sample(logits);
    }

private:
    void penalizeRepetition(std::vector<float>& logits, const std::vector<int>& history) const {
        for (int token : std::set<int>(history.begin(), history.end())) {
            float& logit = logits[token];
            logit = logit > 0.0f ? logit / options_.repetitionPenalty
                                 : logit * options_.repetitionPenalty;
        }
    }

    int sample(const std::vector<float>& logits) {
        const float peak = *std::max_element(logits.begin(), logits.end());
        std::vector<float> probabilities(logits.size());
        for (size_t i = 0; i < logits.size(); ++i)
            probabilities[i] = std::exp((logits[i] - peak) / options_.temperature);
        const float total = std::accumulate(probabilities.begin(), probabilities.end(), 0.0f);

        // Somados, os tokens abaixo do corte não alcançam a parte que o top-p descarta.
        const float cutoff = (1.0f - options_.topP) * total / logits.size();
        std::vector<int> order;
        for (size_t i = 0; i < probabilities.size(); ++i)
            if (probabilities[i] >= cutoff) order.push_back(i);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return probabilities[a] > probabilities[b]; });

        std::vector<float> nucleus;
        float mass = 0.0f;
        for (int token : order) {
            nucleus.push_back(probabilities[token]);
            mass += probabilities[token];
            if (mass >= options_.topP * total) break;
        }
        return order[std::discrete_distribution<int>(nucleus.begin(), nucleus.end())(random_)];
    }

    SamplingOptions options_;
    std::mt19937 random_;
};
