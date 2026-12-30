#pragma once
#include <memory>
#include <string>
#include "checkpoint.h"
#include "language_model.h"

std::unique_ptr<LanguageModel> createCudaTransformer(const std::string& kernel,
                                                     const Checkpoint& checkpoint);
