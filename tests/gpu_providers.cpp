// Run beside the installed tools. Provider enumeration does not require a GPU.
#include <algorithm>
#include <iostream>
#include <onnxruntime_cxx_api.h>

int main(int argc, char **argv) {
    auto providers = Ort::GetAvailableProviders();
    std::cout << "ONNX Runtime " << Ort::GetVersionString() << '\n';
    if (argc != 2 || Ort::GetVersionString() != argv[1])
        return 1;
    for (auto name :
         {"CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"}) {
        if (std::find(providers.begin(), providers.end(), name) == providers.end()) {
            std::cerr << "Missing " << name << '\n';
            return 2;
        }
        std::cout << name << '\n';
    }
}
