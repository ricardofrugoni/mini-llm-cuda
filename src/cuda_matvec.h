#pragma once
#include <memory>
#include <string>
#include "checkpoint.h"
#include "matvec.h"

std::unique_ptr<MatVec> createCudaMatVec(const std::string& kernel, const Checkpoint& checkpoint);
