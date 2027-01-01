# Windows x64 GPU 复测

此页对应 dev 的本机测试包。Windows 端只做离线开发和验证，由 Linux 侧负责提交和发布。测试目录以 `build/windows-gpu-<提交号>` 命名，包含与程序同版的 tests、src、头文件和参考音频。请优先使用目录内的测试，避免混用上轮源码和新 DLL。模型仍从仓库根目录的 models 加载。

| 位置 | 用途 |
| --- | --- |
| bin | GPU 版 ONNX Runtime、执行提供程序、依赖、gsv.dll 和三个桌面程序 |
| cpu/bin | 同次 Actions 生成的原始 CPU 包，用于基线与退出测试 |
| ref.wav | 英文合成测试录音 |
| SHA256SUMS | 本机测试包清单，不含外部模型和运行时产生的缓存 |

请保留原来的 dist 与 build/dev-win。不要把测试包、缓存、模型、用户参考录音或机器路径提交到仓库。以下为单独的 PowerShell 测试命令，先从仓库根目录进入本轮测试目录。

## 校验与 CPU 回归

```powershell
Set-Location .\build\windows-gpu-b3c0571
$models = (Resolve-Path ..\..\models).Path
$prompt = 'Hello everyone. It is a beautiful day to go for a walk in the park.'
Get-Content .\SHA256SUMS | ForEach-Object {
    $sha, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $sha) { throw $file }
}
.\cpu\bin\gsv-download.exe --models $models --verify
python tests/desktop.py cpu/bin $models ref.wav "$prompt"
python tests/direct.py cpu/bin/gsv.dll $models ref.wav "$prompt"
python tests/residency.py cpu/bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --recovery
```

在带控制台的普通终端执行，检查每条命令的退出码。desktop 应打印 Ctrl+Break、端口复用与合成中取消通过的消息。无控制台的普通环境跳过该项。另在独立控制台启动服务，分别实测 Ctrl+C 和关窗，并核对端口释放。关窗时系统只给有限的清理时间。

## GPU 运行库

本机测试目录采用 ORT 1.32.0 CUDA 13 x64、cuDNN 9、TensorRT 10.16.1 与 WebGPU 插件 0.6.0。保持 bin 下各 DLL 配套。下面的设置只影响当前 PowerShell 及其子进程。切换回 CPU 基线请另开终端。无需修改全局 PATH 或安装系统服务。

```powershell
$bin = (Resolve-Path .\bin).Path
$env:Path = "$bin;$env:Path"
$env:GSV_WEBGPU_LIBRARY = "$bin\onnxruntime_providers_webgpu.dll"
$env:CUBLAS_WORKSPACE_CONFIG = ':16:8'
$env:GSV_TRT_CACHE = (New-Item -ItemType Directory -Path .\trt-cache -Force).FullName
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.reserved,memory.used,memory.free --format=csv
```

用每条命令启动独立进程。记录真实错误和退出码，某个后端失败时继续测试其他后端。每组按顺序运行，避免多个进程同时占用显存。

```powershell
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend cuda --recovery
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --backend cuda --profile fp32 --steps 16
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --backend cuda --profile fp16 --steps 16 --runs 5
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --backend tensorrt --profile fp16 --steps 16 --runs 5
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --backend tensorrt --profile fp16 --steps 16 --graph --runs 5
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend webgpu
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend vulkan
```

- 每次测试先做显式加载，再打印首条和热请求。脚本末尾主动提交无效参数并验证恢复，出现 Unsupported version 日志符合预期。首次编译 TensorRT 引擎可能耗时较长。更换驱动、运行库或显卡后改用新缓存目录。
- CUDA Graph 在 Windows x64 上使用已经加载的 CUDA 运行库。若提示 CUDA runtime unavailable，请记录进程中实际加载的 cudart64_13.dll 和提供程序路径。两个 CUDA 主版本同时加载时主动报错。
- WebGPU 插件包含 D3D12 子目录。部分驱动或系统设置可能不支持预览版 Agility SDK。若插件加载失败，请记录错误，不要自行变更系统开发者模式。Vulkan 还需要可用的 Vulkan 驱动。

## 服务器与页面

```powershell
.\bin\gsv-server.exe --models $models --model-dir "voice=$models" --port 19880
```

打开 [本机页面](http://127.0.0.1:19880/)，选择 voice、v5turbo、CUDA、混合 FP16，上传 ref.wav，参考语言选英文，填写上文原话。目标为“你好，今天天气很好。”，种子 5213。比较 8 步与 16 步。低步数可能有电音。voice 指向原版模型，测试专用微调模型时请替换成有使用权限的完整 ONNX 目录。

在第二个 PowerShell 窗口进入同一测试目录。仅对这个独立实例执行 live.py，它会取消推理、切换后端并卸载模型。请在确认 TensorRT 可以正常合成后再执行。

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:19880/status -Headers @{'X-GSV-Client'='1'} | ConvertTo-Json -Depth 5
python tests/live.py http://127.0.0.1:19880 ref.wav
```

对照 nvidia-smi 核对 gpuUsedMiB、gpuReservedMiB 和 gpuFreeMiB。NVML v2 单列驱动预留量，旧接口可能没有该字段。数值代表 GPU 0 整卡。关注变长、CFG、DiT 缓存、图回放、忙时 HTTP 429、取消后重载。若相同种子输出哈希不同，记录后端、库版本与输出长度，保留本地复现材料。

将结果写到仓库根目录 WINDOWS_GPU_RESULTS.md，标明测试包提交号、命令、退出码、冷启动和热请求耗时、显存、主机工作集及剩余问题。保留先前的 WINDOWS_RESULTS.md。暂不推送、合并、打标签或发布。
