#pragma once
#include <string>
#include "checkpoint.h"

void measureBandwidth(const std::string& kernel, const Checkpoint& checkpoint, int repetitions);
