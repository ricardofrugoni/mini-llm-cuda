#pragma once
#include <vector>

class LanguageModel {
public:
    virtual ~LanguageModel() = default;
    virtual const std::vector<float>& forward(int token, int position) = 0;
};
