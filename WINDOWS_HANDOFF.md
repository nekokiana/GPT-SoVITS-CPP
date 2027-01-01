# Windows 11 真机交接 · WebGPU 与 Vulkan

上一轮的显存对照和各后端基准已完成，见[实测汇总](docs/WINDOWS.md)。本轮只复测新版 DLL、DXC 组合和控制台退出。不要覆盖已有的 WINDOWS_RESULTS.md、WINDOWS_GPU_RESULTS.md、WINDOWS_WEBGPU_RESULTS.md、旧包和外层工作区修改。Windows 端不推送、打标签或发布。

## 本机测试包

使用卷标 Project 的 GPT-SoVITS-CPP 目录。当前包为 `build/windows-webgpu-0b477ca`，含 [Actions 0b477ca](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53144735672) 的核心、三个程序、[813dd6b 的 HTTP 探针](https://github.com/nekokiana/GPT-SoVITS-CPP/commit/813dd6b)、ORT 1.32.0、WebGPU EP 0.6.0、D3D12 721 和本机已验证的 LunarG DXC。此包只用于这台机器的 WebGPU 与 Vulkan 复测，无需下载权重。CUDA、TensorRT 历史对照仍在旧包。不要混用新旧 bin，也不要手动预加载 vulkan-1.dll 或另放 dxil.dll。

在独立 PowerShell 从外层目录进入新包，后续均使用包内文件。若已经在新包，请跳过第一行。

```powershell
Set-Location .\build\windows-webgpu-0b477ca
$ErrorActionPreference = 'Stop'
$models = (Resolve-Path ..\..\models).Path
$bin = (Resolve-Path .\bin).Path
$prompt = 'Hello everyone. It is a beautiful day to go for a walk in the park.'
$out = (New-Item -ItemType Directory -Path ("results\" + (Get-Date -Format 'yyyyMMdd-HHmmss'))).FullName
python -c "import struct,sys; assert __debug__ and struct.calcsize('P')==8 and sys.version_info>=(3,10)"
if ($LASTEXITCODE) { throw 'Need 64-bit Python 3.10+ with assertions' }
Get-Content -Encoding utf8 SHA256SUMS | ForEach-Object {
    $hash, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $hash) { throw $file }
}
Get-Content -Encoding utf8 MODELS.sha256 | ForEach-Object {
    $hash, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath (Join-Path $models $file) -Algorithm SHA256).Hash -ne $hash) { throw $file }
}
Get-AuthenticodeSignature "$bin\dxcompiler.dll" | Format-List Status,SignerCertificate
.\bin\gsv-download.exe --models $models --verify
if ($LASTEXITCODE) { throw 'Model verification failed' }
python tests/windows_providers.py "$bin\gsv.dll"
if ($LASTEXITCODE) { throw 'Windows loader test failed' }
```

核对 PACKAGE.txt 和 DXC 签名。新进程运行加载器测试时会故意不配置插件。已安装 Vulkan 运行库的机器应输出 `system Vulkan loader present: True` 并正常退出。若失败，记录原始错误并单独测试可用的后端。不要改全局 PATH 或系统设置。

## 常驻 DLL 和性能

仅在当前终端设置环境。接电、同一功耗模式、串行测试，记录系统、驱动、空闲显存和实际适配器。若存在其他占用显存的任务，先记录并等待，勿终止用户进程。每条命令独立运行，记录退出码。失败时保留日志，继续另一组。只使用已有的 fixed.json，参数沿用[原始基准](docs/WINDOWS_GPU.md)。

```powershell
$env:Path = "$bin;$env:Path"
$env:GSV_WEBGPU_LIBRARY = "$bin\onnxruntime_providers_webgpu.dll"
$env:CUBLAS_WORKSPACE_CONFIG = ':16:8'
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
python -u tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend vulkan
python -u tests/benchmark_resident.py bin/gsv.dll $models cases/fixed.json "$out/vulkan" --backend vulkan --profile fp32 --steps 16 --runs 3 --wav
python -u tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend webgpu
python -u tests/benchmark_resident.py bin/gsv.dll $models cases/fixed.json "$out/webgpu" --backend webgpu --profile fp32 --steps 16 --runs 3 --wav
```

v5turbo 固定用例各 7 次，首条后交替 DiT 自动和关闭各三次。核对实际后端与图、48 kHz、12.78 秒、哈希、热中位数、P95、倍速、进程专用显存峰值与卸载后余量。v2ProPlus 为 standard 和 32 kHz。参考旧包 results 下 20270101-203354/vulkan-preload 和 20270101-2106-dxc/fixed-vksdk。若哈希不一致，保留样本并核对参数、时长与听感。不要针对某段音频调整实现。

## HTTP 和退出

在上述控制台启动独立服务。若端口已被占用，换用空闲端口并同步修改下方命令。

```powershell
.\bin\gsv-server.exe --models $models --model-dir "voice=$models" --port 19880
```

第二个控制台从新包目录执行。只针对本次测试服务运行，探针会切换和卸载模型。

```powershell
python -u tests/live.py http://127.0.0.1:19880 ref.wav --dawn vulkan
python -u tests/live.py http://127.0.0.1:19880 ref.wav --dawn webgpu
```

每个后端依次加载 v5turbo、v2ProPlus，各合成两次。检查后端、精度、步数、采样率、WAV 哈希、参考命中、会话复用和卸载归零。确认进程实际加载 System32 的 Vulkan 运行库及包内 DXC。验证 Ctrl+Break、退出码和端口释放。若方便，另开独立 Windows Terminal 窗口手动关闭，仅关闭本次服务窗口并核对端口。无法确认时列为未测。

结果另存于外层根目录 `WINDOWS_DAWN_RESULTS.md`，写明版本、执行命令、结果相对路径和剩余问题。原始音频、文本、模型、DLL、缓存及日志仅保留在本机。需修改代码时另存补丁并注明适用提交。正式发布由用户确认后再处理。
