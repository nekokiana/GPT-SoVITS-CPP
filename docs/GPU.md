# Linux 和 Windows x64 的 CUDA 13 版

选择 `linux-x64-gpu-cuda13.tar.gz` 或 `windows-x64-gpu-cuda13.zip`。从 Actions 下载的 Linux 产物需先解开外层 ZIP。解压到独立目录，保留 bin、lib 等目录结构。旧版 v1.0.0 的两个桌面包只带 CPU 运行库。标准模型可以复用。

## 先安装 NVIDIA 依赖

GPU 包包含 [ONNX Runtime 1.32.0](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0) 的主库、shared、CUDA 和 TensorRT 执行提供程序。**驱动和以下 NVIDIA 运行库由用户自行安装**。模型下载器只下载模型。

| 使用方式 | 需自行安装 | 模型 |
| --- | --- | --- |
| CUDA | 兼容 CUDA 13 的 [NVIDIA 驱动](https://www.nvidia.com/drivers/)、[CUDA 13](https://developer.nvidia.com/cuda-toolkit-archive) 运行库（含 cuBLAS、cuFFT、cuRAND）和 [cuDNN 9](https://developer.nvidia.com/cudnn-downloads) | 两版都能使用标准图 |
| TensorRT | 上述全部依赖，另加 CUDA 13 对应的 [TensorRT 10](https://developer.nvidia.com/tensorrt/download/10x) 完整运行库，包含构建器、插件和 ONNX 解析器。项目实测 10.16.1.11 | v5turbo 融合 FP32 或混合 FP16 |
| CPU | 无需 NVIDIA 组件，优先下载较小的 CPU 包 | 两版均支持 |

Linux 请让动态链接器能找到这些库。若装在非系统目录，可在启动程序的终端将对应库目录加入 `LD_LIBRARY_PATH`。在解压根目录执行下列命令，检查是否有 `not found`。仅使用 CUDA 时只需检查第一项。

```sh
ldd lib/libonnxruntime_providers_cuda.so
ldd lib/libonnxruntime_providers_tensorrt.so
```

Windows 请将各组件中实际存放 x64 DLL 的目录加入启动程序的终端的 `$env:Path`，保留包内 bin 的全部 DLL。避免把不同版本的 ORT 或 NVIDIA DLL 混到同一目录。宿主调用共享库时也需要配置相同的库搜索路径。另见 [Windows 说明](WINDOWS.md) 和 [ORT CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)、[ORT TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) 配置文档。

## 下载与加载

以下命令从解压根目录运行。Windows PowerShell 在程序名后加 `.exe`。已有模型时，两个命令的 `--models` 都指向原来的目录，例如此前从 bin 目录运行下载器时用 `--models bin/models`。

```sh
./bin/gsv-download --models models --version v5turbo --native all
./bin/gsv-server --models models
```

在 [本机测试页](http://127.0.0.1:9880/) 选择 v5turbo 和 CUDA 或 TensorRT，点击加载模型。TensorRT 首次构建引擎可能需要较长时间。请查看顶部“驻留模型”下的实际后端，设备栏只显示硬件。自动模式会根据显卡、剩余显存、融合图和运行库选择 TensorRT 或 CPU。仅安装 CUDA 时请显式选择 CUDA。v2ProPlus 使用 CUDA 时无需融合图。

| 下载选项 | v5turbo 标准模型之外的下载量 | 用途 |
| --- | ---: | --- |
| `--native all` | 约 1.16 GB | GPU 包默认，包含两种精度 |
| `--native fp32` | 约 763 MB | 自动模式默认选择的融合精度 |
| `--native fp16` | 约 394 MB | 选择混合 FP16 |
| `--native none` | 0 | CPU 包默认，也可用于 CUDA 标准图 |

下载器从 [ModelScope](https://modelscope.cn/models/leletxh/GPT-SoVITS-ONNX) 获取原版文件，校验大小和 SHA-256。每套 4 个图齐备后写入内置的 `v5turbo/native-*.json`。已有标准图会跳过。加 `--verify` 可离线校验，请使用与下载时相同的版本和精度选项。`--version v2ProPlus` 单独使用时只处理标准模型。专用权重请[单独生成融合图](LINUX.md#专用模型与参考音频)，不能套用原版融合图。

命令行显式指定后端的示例，参考录音请替换为有权使用的 WAV 和原文。

```sh
./bin/gsv-cli --models models --version v5turbo --backend tensorrt --profile fp32 --reference ref.wav --prompt "这里填录音原文。" --text "你好，今天过得怎么样？" --steps 16 --output output.wav
```

如需排查问题，先用 `--backend cuda --profile standard` 测试 CUDA。如果 CUDA 能用而 TensorRT 失败，请核对 TensorRT 主版本、融合图和模型目录。WebGPU 与 Vulkan 仍使用[独立的 WebGPU 插件](BUILD.md#gpu)。
