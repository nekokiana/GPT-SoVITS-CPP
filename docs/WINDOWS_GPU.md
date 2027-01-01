# Windows x64 真机性能测试

以下保留 `build/windows-gpu-dddf29d` 的完整基准流程。旧包的 WebGPU 和 Vulkan 需要额外处理，详见[实测报告](WINDOWS.md)。新包的定向验证使用[当前交接清单](../WINDOWS_HANDOFF.md)。所有命令从该目录运行。若在仓库根目录，先进入上述旧包目录。使用 64 位 Python 3.10 或以上版本，测试只用 Python 标准库。先检查已有工具。不要混用全局 Python 包里的 CUDA DLL 或覆盖旧测试结果。

## 1. 核对测试包和硬件

```powershell
$models = (Resolve-Path ..\..\models).Path
$prompt = 'Hello everyone. It is a beautiful day to go for a walk in the park.'
$run = New-Item -ItemType Directory -Path ("results\" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$out = $run.FullName
$bench = 'tests/benchmark_resident.py'
python -c "import sys,struct; print(sys.version); assert sys.version_info >= (3,10) and struct.calcsize('P') == 8 and __debug__"
Get-Content -Encoding utf8 .\SHA256SUMS | ForEach-Object {
    $sha, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $sha) { throw $file }
}
Get-Content -Encoding utf8 .\MODELS.sha256 | ForEach-Object {
    $sha, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath (Join-Path $models $file) -Algorithm SHA256 -ErrorAction Stop).Hash -ne $sha) { throw $file }
}
.\cpu\bin\gsv-download.exe --models $models --verify
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.reserved,memory.used,memory.free --format=csv
```

每条原生程序命令后检查 `$LASTEXITCODE`。校验失败先排查文件版本。每次重新测试使用新的输出目录，避免混入上次数据。保留 `dist`、旧测试包及原始模型。CPU 包在 `cpu/bin`，GPU 包在 `bin`，基线是 `bin/gsv-da1bf17.dll`。版本与来源见 `PACKAGE.txt`。

## 2. 固定输入与 CPU 基线

本地 `cases/fixed.json` 已保存 Linux 对照使用的 69 字中文、带引号的原始提示文本和参考录音路径。请直接读取文件，避免复制时改变标点。基准为 v5turbo、融合 FP32、48 kHz、16 步、CFG 0、语速 1、停顿 0.3 秒、Top K 15、Top P 1、温度 1、重复惩罚 1.35、种子 3220468111，开启中文多音字消歧，整段输入，不复用上次语义。

```powershell
python $bench cpu/bin/gsv.dll $models cases/fixed.json "$out/cpu" --backend cpu --runs 3 --wav
```

每次命令启动独立进程，每个进程只加载一次模型。每条输入先做一次预热，再按 DiT 自动、关闭交替测 3 轮。自动模式前置层数为 -1，阈值 0.02，预热 8 步，下采样 4。单独记录预热和模型加载，不计入热请求。零命中时检查候选数和最低漂移，保留默认阈值。CPU 组耗时可能较长。

复用测试工具时，输入为 UTF-8 JSON 数组，每个对象提供 `reference`（相对 JSON 文件的 WAV 路径）、`prompt`、`promptLang`、中文 `text` 和整数 `seed`。每次测试使用新的输出目录。

## 3. GPU 固定输入

先用 nvidia-smi 检查后台负载。不要一边运行常驻服务一边测 DLL。若有其他服务占用大量显存，先保留其状态并记录阻塞，等待空闲后再测。不要擅自终止用户进程。自动模式的显存门槛不保证所有显式后端都能运行。

以下设置仅在当前 PowerShell 及其子进程生效。保持控制台可见。GPU 包使用 ORT 1.32.0 CUDA 13 x64、cuDNN 9、TensorRT 10.16.1、WebGPU 插件 0.6.0 与 D3D12 依赖。Vulkan 需要可用的驱动。缺少依赖时保留原始错误，勿擅自切换系统开发者模式或更改全局 PATH。

```powershell
$bin = (Resolve-Path .\bin).Path
$env:Path = "$bin;$env:Path"
$env:GSV_WEBGPU_LIBRARY = "$bin\onnxruntime_providers_webgpu.dll"
$env:CUBLAS_WORKSPACE_CONFIG = ':16:8'
$cache = (New-Item -ItemType Directory -Path "$out/trt-fp32").FullName
$env:GSV_TRT_CACHE = $cache
python $bench bin/gsv.dll $models cases/fixed.json "$out/cuda" --backend cuda --runs 3 --wav
python $bench bin/gsv.dll $models cases/fixed.json "$out/tensorrt" --backend tensorrt --runs 3 --wav
python $bench bin/gsv.dll $models cases/fixed.json "$out/webgpu" --backend webgpu --runs 3 --wav
python $bench bin/gsv.dll $models cases/fixed.json "$out/vulkan" --backend vulkan --runs 3 --wav
python $bench bin/gsv.dll $models cases/fixed.json "$out/auto" --backend auto --profile standard --runs 3 --wav
```

- 自动模式下记录实际后端、图精度和可用显存。v5turbo 融合图与运行库齐全、显卡满足 RTX 3060 及后续同档以上条件、可用显存达到默认 4992 MiB 时预期选择 TensorRT FP32。详见[自动选择](LINUX.md#自动选择后端)。显存不足或执行提供程序不可用时可回退 CPU，勿将回退数据计入 GPU 组。
- WebGPU 与 Vulkan 使用同一插件。WebGPU 使用默认配置，Vulkan 指定 Dawn 后端。另行记录实际使用的 GPU 或核显。若无法确认设备，请标注。首次 TensorRT 测试含构建引擎，记录建缓存开销。
- 混合 FP16 单独比较，保留 16 步、输入和其他参数。不要复用不同精度或驱动的引擎。

```powershell
python $bench bin/gsv.dll $models cases/fixed.json "$out/cuda-half" --backend cuda --profile fp16 --runs 3 --wav
$env:GSV_TRT_CACHE = (New-Item -ItemType Directory -Path "$out/trt-fp16").FullName
python $bench bin/gsv.dll $models cases/fixed.json "$out/tensorrt-half" --backend tensorrt --profile fp16 --runs 3 --wav
$env:GSV_TRT_CACHE = $cache
```

## 4. 变长压力和同引擎显存对照

`cases/varied.json` 含六组不同长度和两种参考录音。先使用新版完成每组一次首次合成、五次热请求，共 36 次。再把已有的 **Windows 本机** FP32 引擎复制两份，分别用上个无 CG 版本 da1bf17 和新版 dddf29d 测同样的四组输入，各 12 次。不要跨系统复制 Linux 引擎。两版均关闭 DiT 和语义复用。

```powershell
python $bench bin/gsv.dll $models cases/varied.json "$out/varied" --backend tensorrt --runs 5 --cache off --wav
$engines = Get-ChildItem -Path $cache -Recurse -Filter *.engine
if (-not $engines) { throw 'No cached Windows TensorRT engines' }
$originalHashes = ($engines | Get-FileHash -Algorithm SHA256).Hash | Sort-Object
Copy-Item -LiteralPath $cache -Destination "$out/trt-before" -Recurse
Copy-Item -LiteralPath $cache -Destination "$out/trt-after" -Recurse
$env:GSV_TRT_CACHE = "$out\trt-before"
python $bench bin/gsv-da1bf17.dll $models cases/memory.json "$out/before" --backend tensorrt --cache off --runs 2 --wav
$env:GSV_TRT_CACHE = "$out\trt-after"
python $bench bin/gsv.dll $models cases/memory.json "$out/after" --backend tensorrt --cache off --runs 2 --wav
$env:GSV_TRT_CACHE = $cache
$before = Import-Csv "$out/before/requests.csv"
$after = Import-Csv "$out/after/requests.csv"
if ($before.Count -ne 12 -or $after.Count -ne 12) { throw 'Incomplete memory A/B' }
Compare-Object $before $after -Property case,round,seed,referenceSha256,audioSeconds,sha256
foreach ($dir in 'trt-before','trt-after') {
    $hashes = (Get-ChildItem "$out/$dir" -Recurse -Filter *.engine | Get-FileHash -Algorithm SHA256).Hash | Sort-Object
    if (Compare-Object $originalHashes $hashes) { Write-Warning "Engine changed in $dir" }
}
```

若引擎未生成、尺寸变化导致重编译或两份引擎哈希有差异，应标明无法确认同引擎。比较相同输入和轮次下的峰值、合成后占用、热延迟和哈希。差异需保留 WAV 在本地试听，检查爆音、截断、漏字、变调、电音等。速度和显存都重要。若出现显存保护、驱动错误或崩溃，记录最后成功的轮次和错误，检查退出后资源是否释放，勿关闭保护机制硬跑。

## 5. 读数与交付

- `run.json` 包含 DLL 与输入清单哈希、加载前设备信息、加载耗时、实际模型、卸载后读数，以及按实际后端、精度和 DiT 模式分组的热请求中位数、P95、实时倍速和波形哈希数量。三到五次热请求的最近秩 P95 是样本最大值，只作初步参考。
- `requests.csv` 每行一次请求。`case` 从 1 开始，`round=0` 是该输入首次请求。`latencyMs` 为引擎耗时，`wallMs` 为宿主调用耗时。核对音频时长、RTF、参考命中、会话累计创建数、DiT 候选、命中和漂移。加 `--wav` 仅保存每个输入每种模式第一轮热请求的 WAV。
- 约每 20 ms 采样，可能错过瞬时峰值。`rssMiB` 为进程工作集，`gpu0MiB` 为 NVML 整卡用量，`pidDedicatedMiB` 为 Windows PDH 按本进程汇总的跨适配器专用显存。后缀 Peak 和 After 分别为该次峰值和结束读数。缺失计数器留空。[进程计数器的局限](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value)可能影响读数，请结合驱动读数与整卡基线核对。不同来源分别报告，勿直接相减。
- 记录每组命令、退出码、驱动和运行库版本、首次加载、首条、热中位数、P95、倍速、峰值、请求后常驻及卸载后占用。按[报告模板](WINDOWS_RESULTS_TEMPLATE.md) 在外层仓库根目录填写 `WINDOWS_GPU_RESULTS.md`，保留历史报告。不可用、失败和未测分别标明。
- GitHub Actions 的手动 Windows 语音回归另外提供 `windows-cpu-benchmark`。它使用系统合成英文参考、短中文和 standard 图。真机对照按上文固定输入执行。公开仓库只含测试工具，不包含私人用例。

## 6. 功能与退出回归

在原终端完成 GPU 功能回归，先结束全部计时进程。通过提高预留量模拟可用显存不足，验证自动模式选中 CPU 后恢复原环境。再次启动服务器前检查 19880 端口是否空闲。

```powershell
$reserve = $env:GSV_VRAM_RESERVE_MIB
try {
    $env:GSV_VRAM_RESERVE_MIB = '65536'
    python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --backend auto --runs 1
    if ($LASTEXITCODE) { throw 'Automatic CPU fallback failed' }
} finally {
    $env:GSV_VRAM_RESERVE_MIB = $reserve
}
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend cuda --recovery
$env:GSV_TRT_CACHE = "$out/trt-fp16"
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --backend tensorrt --profile fp16 --steps 16 --check-dit --runs 5
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend webgpu
python tests/residency.py bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --backend vulkan
.\bin\gsv-server.exe --models $models --model-dir "voice=$models" --port 19880
```

访问 [本机页面](http://127.0.0.1:19880/)。使用 ref.wav 和上面的英文原文，检查 8、16 步、手动切分、总进度、常显提示、切换模型、实际后端、延迟和内存。voice 是原版的别名。另有获授权的专用模型时可指向完整 ONNX 目录。第二个控制台从测试包目录运行如下命令，**只对这个独立实例执行**。live.py 会取消请求、切换模型并卸载。

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:19880/status -Headers @{'X-GSV-Client'='1'} | ConvertTo-Json -Depth 5
python tests/live.py http://127.0.0.1:19880 ref.wav
```

核实忙时 429、取消后恢复、CFG、重复生成、模型切换、Ctrl+C 和关窗退出。确认端口释放。再开一个未修改 PATH 的普通终端，进入本轮测试包，执行 CPU 回归。

```powershell
$models = (Resolve-Path ..\..\models).Path
$prompt = 'Hello everyone. It is a beautiful day to go for a walk in the park.'
python tests/desktop.py cpu/bin $models ref.wav "$prompt"
python tests/direct.py cpu/bin/gsv.dll $models ref.wav "$prompt"
python tests/residency.py cpu/bin/gsv.dll $models ref.wav "$prompt" --version v2ProPlus --recovery
```

检查 CLI、中文和空格路径、UTF-8 CSV、DLL 宿主、错误恢复、Ctrl+Break、空闲退出与端口复用。无控制台时明确记录跳过的项目。测试脚本主动触发的非法参数和内存预算错误应能恢复。
