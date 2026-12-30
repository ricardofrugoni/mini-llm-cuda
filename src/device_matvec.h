#pragma once
#include <memory>
#include <string>

class DeviceMatVec {
public:
    virtual ~DeviceMatVec() = default;
    virtual void run(const float* matrix, int rows, int cols,
                     const float* input, float* output) = 0;
};

std::unique_ptr<DeviceMatVec> createDeviceMatVec(const std::string& name);
