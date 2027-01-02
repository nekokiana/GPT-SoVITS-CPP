# 构建和验证

使用 64 位工具链、CMake 3.22+、C++17、zlib 和完整的 [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) 1.22+。指定 `ORT_ROOT` 为包含 lib 子目录的解压路径，或者直接通过 `ORT_LIBRARY` 指定链接库。移动端可关闭桌面工具。桌面下载器另需带 HTTPS 的 libcurl 7.85+。编译推理程序无需模型。

## Linux 与 macOS

Linux 可从系统包管理器安装编译器、CMake、zlib 与 libcurl 开发包。macOS 使用 Xcode 命令行工具，系统 curl 版本较低时可用带开发头文件的新版 libcurl，并设置 `CURL_ROOT`。请使用匹配主机架构的 ONNX Runtime。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORT_ROOT=/path/to/onnxruntime
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/dist"
```

CMake 从 [dependencies.cmake](../dependencies.cmake) 中固定的 URL 取头文件，核对 SHA-256。离线构建可预先将对应版本的头文件放入构建目录的 deps 子目录。安装后把 ORT 运行库和所需提供程序库放入 dist/lib，保留动态库名与符号链接。macOS 分发时需处理依赖的 install name 和签名。Windows 详见[单独说明](WINDOWS.md)。

Linux x86-64 发行包由 GitHub Actions 在 Ubuntu 24.04 上构建，包含 CPU 或 CUDA 13 版 ONNX Runtime 1.32.0，使用系统 libcurl.so.4、zlib、glibc 和 libstdc++。较旧发行版建议自行编译。发布包不包含权重。配合 GPU SDK 构建时传 `-DGSV_GPU_PACKAGE=ON` 会生成打包检查程序，并让下载器默认获取两套 v5turbo 融合图。该选项本身不会安装 GPU 运行库。

## 测试

`ctest` 不依赖权重。完整测试使用本地模型目录、获得授权的英文 WAV 和对应文本。Python 3.11+ 标准库即可运行以下测试。测试 HTTP 时会临时启动本机回环服务。

```sh
dist/bin/gsv-download --models models --verify
python3 tests/direct.py dist/lib/libgsv.so models ref.wav "The exact reference transcript."
python3 tests/desktop.py dist/bin models ref.wav "The exact reference transcript."
```

macOS 调整为 libgsv.dylib，Windows 使用 bin/gsv.dll。直接调用测试覆盖两版合成、五种语言、语义复用、速度和释放。桌面测试覆盖 CSV 引号与换行、错误记录、HTTP 参数校验和合成。验证发音还需人工试听。

仅构建共享库时传 `-DGSV_TOOLS=OFF`。静态库另外传 `-DGSV_STATIC=ON`，使用方定义 `GSV_STATIC` 并显式链接 ORT、C++ 标准库、线程库和 zlib。

## GitHub Actions 跨平台测试

在 [Native platform checks](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/workflows/platforms.yml) 选择 Run workflow。main 推送与 PR 会自动构建和检查，纯 Markdown 改动除外。发布 vX.Y.Z 标签时自动跑全部平台的模型测试，全部成功后再发布 GitHub Release 和 SHA256SUMS。只有标签发布任务可写入仓库。也可用 GitHub CLI 指定平台。

```sh
gh workflow run platforms.yml -f target=all -f speech=true
```

- `target` 可选 `linux`、`windows`、`apple`、`apple-intel`、`android`、`mobile` 和 `all`。Apple 默认在同一台 ARM64 Mac 上运行 macOS 和 iOS Simulator 测试。apple-intel 可手动选择 x86_64 运行器。mobile 组合 Apple 和 Android 任务。
- `speech=false` 只验证编译、加载及接口。启用后，每台运行器各自从 ModelScope 下载 58 个公开资源，并校验仓库中固定的字节数和 SHA-256。GPU 包还通过下载器补齐并校验 8 个融合图。参考 WAV 在运行器临时生成，无需提供真人音频或令牌。
- 桌面端测试通过 CLI 和 HTTP 检查 CSV、输入错误、语义复用、输出速率和非静音波形。Windows 还从 Python 动态加载 DLL。手机端以 Swift 或 Java 调用相同 C ABI，分别验证 v2ProPlus 和 v5turbo。
- Android 编译 arm64-v8a 和 x86_64，虚拟设备运行 x86_64。iOS 使用与运行器匹配的模拟器切片。测试在模拟系统中启动命令行进程，不覆盖 APK、IPA 安装、应用签名、后台运行、商店上架或真机资源限制。
- Linux 和 Windows 同时构建 CPU 与 [CUDA 13 包](GPU.md)。工作流核对 SDK 哈希、打包后的主库和提供程序，并在安装目录枚举 CPU、CUDA 和 TensorRT。托管运行器使用 CPU 合成，不能验证真实 GPU 推理。linux-core 供自行配套 ONNX Runtime。移动端产物为 JNI 或模拟器库，需要集成对应运行库。不包含模型或录音。

## GPU

通过 CLI 的 `--backend`、HTTP 请求或 C ABI 的 JSON 字段 `backend` 选择。默认 [auto](LINUX.md#自动选择后端) 按 v5turbo 融合图、运行库和可用显存选择 TensorRT 或 CPU。Linux x64、Windows x64 构建链接 ORT 1.32.0，其他平台构建使用 1.22.0。不要混用不同版本的动态库。插件或设备不可用时显式请求会报错，启用后个别算子仍可由 ORT 放在 CPU 上执行。

- **webgpu** 使用 [原生 WebGPU 插件](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html)。从官方 onnxruntime-ep-webgpu 0.6.0 或 Microsoft.ML.OnnxRuntime.EP.WebGpu 包提取平台对应的提供程序，将环境变量 GSV_WEBGPU_LIBRARY 设置为受信任插件的绝对路径。Linux 使用 libonnxruntime_providers_webgpu.so。Windows 使用 onnxruntime_providers_webgpu.dll，配套 DXC 及 Vulkan 系统加载器见 [Windows 实测配置](WINDOWS.md#webgpu-与-vulkan-运行库)。路径只能由宿主程序配置。
- **vulkan** 在同一原生插件中显式请求 Dawn 的 Vulkan 后端。要求驱动和插件支持 Vulkan。webgpu 由 Dawn 选择，Linux 下两者可能使用同一设备和图形 API。
- **cuda** 在 Linux 下可使用 linux-core 配合 [官方 ORT GPU](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) 的 CUDA 12 或 13 版本。将同一包的 libonnxruntime.so.1、CUDA 和 shared 提供程序放入 lib，配置相应 NVIDIA 驱动、CUDA 运行库、cuBLAS、cuFFT、cuRAND 和 cuDNN 9 的搜索路径。不要用 CPU 库加载 CUDA 提供程序。

CUDA 使用 I/O Binding 在显存中传递 GPT KV 缓存、DiT 隐层和缓存残差，主机读取采样 logits、漂移标量和速度场。配置 cuDNN HEURISTIC、按需增长的显存池和 TF32。Linux 命令行程序默认设置 CUBLAS_WORKSPACE_CONFIG=:16:8，保留已有值。嵌入动态库时由宿主在初始化 CUDA 前设置，此项可减少 22 层 DiT 同时持有 cuBLAS 句柄时的显存需求。

在 Linux、RTX 5070 Laptop 8 GB、CUDA 13、ORT 1.32.0 上，用 5213 固定种子、短中文文本和同一英文参考，交替运行三轮独立 CLI 进程。下表为含初始化和文件写入的中位耗时。基线为相同工作区设置下的原 CUDA 配置，设 GSV_CUDA_BASELINE=1 可复测。v5turbo 为 4 步，较低步数可能出现电音。

| 模型 | CUDA 基线 | 优化后 |
| --- | ---: | ---: |
| v2ProPlus | 4.833 s | 4.445 s |
| v5turbo | 5.658 s | 5.212 s |

```sh
python3 tests/benchmark_gpu.py dist/bin/gsv-cli models ref.wav "Reference transcript"
```

只测了这台 Linux 笔记本上的 GPU。不同驱动、硬件、句长及缓存状态会改变结果。两组 v5turbo 输出的 PCM 哈希一致。v2ProPlus 同一种子的输出长度一致，PCM 不保证逐位相同。测试未评估主观音质。
