#include "../src/auto_backend.hpp"
using gsv::supportsAutoTensorRT;
int main() {
    if (!supportsAutoTensorRT("NVIDIA GeForce RTX 3060 Ti", 4992, 384) ||
        !supportsAutoTensorRT("NVIDIA GeForce RTX 5070 Laptop GPU", 5500, 384) ||
        supportsAutoTensorRT("NVIDIA GeForce RTX 5090", 4991, 384) ||
        supportsAutoTensorRT("NVIDIA GeForce RTX 4090", 4096, 8192))
        return 1;
    for (auto name : {"", "NVIDIA GeForce RTX 2080 Ti", "GeForce RTX 3050", "GeForce RTX 4050",
                      "NVIDIA RTX A6000", "NVIDIA GeForce RTX 30900", "GeForce RTX 30xx"})
        if (supportsAutoTensorRT(name, 24000, 384))
            return 2;
    return 0;
}
