#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include "benchmark.h"
#include "checkpoint.h"
#include "cuda_matvec.h"
#include "cuda_transformer.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

constexpr float LOGIT_TOLERANCE = 1e-2f;

const std::string WHOLE_GPU_PREFIX = "gpu-";

std::unique_ptr<LanguageModel> createModel(const std::string& backend, const Checkpoint& checkpoint) {
    if (backend.rfind(WHOLE_GPU_PREFIX, 0) == 0)
        return createCudaTransformer(backend.substr(WHOLE_GPU_PREFIX.size()), checkpoint);
    auto matvec = backend == "cpu" ? std::unique_ptr<MatVec>(new CpuMatVec())
                                   : createCudaMatVec(backend, checkpoint);
    return std::unique_ptr<LanguageModel>(new Transformer(std::move(matvec), checkpoint));
}

void generate(LanguageModel& model, const Tokenizer& tokenizer, Sampler& sampler,
              const std::string& prompt, int steps) {
    std::vector<int> tokens = tokenizer.encode(prompt);
    if (tokens.size() >= static_cast<size_t>(steps))
        throw std::runtime_error("O texto inicial é longo demais");

    std::cout << prompt;
    int position = 0;
    const auto start = std::chrono::steady_clock::now();
    while (position < steps) {
        const auto& logits = model.forward(tokens[position], position);
        ++position;
        if (static_cast<size_t>(position) < tokens.size()) continue;
        const int next = sampler.choose(logits, tokens);
        if (next == BOS_TOKEN || next == EOS_TOKEN) break;
        std::cout << tokenizer.decode(next) << std::flush;
        tokens.push_back(next);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "\n\ntokens/s: " << position / elapsed.count() << "\n";
}

bool validate(LanguageModel& reference, LanguageModel& candidate, int steps) {
    float largestError = 0.0f;
    int token = BOS_TOKEN;
    for (int position = 0; position < steps; ++position) {
        const auto& expected = reference.forward(token, position);
        const auto& actual = candidate.forward(token, position);
        for (size_t i = 0; i < expected.size(); ++i) {
            const float error = std::fabs(expected[i] - actual[i]);
            if (!(error <= LOGIT_TOLERANCE)) {
                std::cout << "FALHOU na posição " << position << ", erro " << error << "\n";
                return false;
            }
            largestError = std::max(largestError, error);
        }
        token = mostLikely(expected);
    }
    std::cout << "OK, maior erro nos logits: " << largestError << "\n";
    return true;
}

SamplingOptions parseSampling(int argc, char** argv) {
    SamplingOptions options;
    if (argc > 7) options.temperature = std::stof(argv[7]);
    if (argc > 8) options.repetitionPenalty = std::stof(argv[8]);
    if (argc > 9) options.topP = std::stof(argv[9]);
    if (argc > 10) options.seed = std::stoul(argv[10]);
    return options;
}

}

int main(int argc, char** argv) try {
    if (argc < 6 || argc > 11) {
        std::cerr << "Uso: mini_llm <gerar|validar|medir> <backend> <modelo> <vocabulario> <passos> "
                     "[texto] [temperatura] [penalidade] [top-p] [semente]\n"
                     "Backends: cpu, ingenuo, warp, vetorizado e cublas. O prefixo gpu- executa o "
                     "modelo inteiro na GPU. O modo medir não usa cpu nem prefixo.\n";
        return 1;
    }
    const std::string mode = argv[1];
    const Checkpoint checkpoint(argv[3]);
    if (mode == "medir") {
        measureBandwidth(argv[2], checkpoint, std::stoi(argv[5]));
        return 0;
    }
    const int steps = std::min(std::stoi(argv[5]), static_cast<int>(checkpoint.config().maxTokens));
    const auto model = createModel(argv[2], checkpoint);

    if (mode == "validar") {
        const auto reference = createModel("cpu", checkpoint);
        return validate(*reference, *model, steps) ? 0 : 1;
    }
    if (mode != "gerar") throw std::runtime_error("Modo desconhecido: " + mode);
    const std::string prompt = argc > 6 ? argv[6] : "";
    Sampler sampler(parseSampling(argc, argv));
    generate(*model, Tokenizer(argv[4]), sampler, prompt, steps);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Erro: " << error.what() << "\n";
    return 1;
}
