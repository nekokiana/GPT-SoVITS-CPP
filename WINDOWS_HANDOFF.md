# Windows 本机接续测试

本轮目标是验证 dev 的 Windows x64 桌面与 DLL 宿主稳定性。本轮由 Linux 侧负责推送和发布。进入仓库后先看工作区状态，保留本地改动。不要在 Windows 推送、合并、打标签或发布，不要切回 main。将补丁留在当前工作区，并把实测与待办记入 WINDOWS_RESULTS.md，方便回到 Linux 后接续。项目构建由 GitHub Actions 负责。

## 本机文件

- `build/dev-win/bin` 是 GitHub Actions 的 x64 CPU 构建，含三个 EXE、gsv.dll、ONNX Runtime 及依赖。导入库在 `build/dev-win/lib`，C 头文件在 `include/gsv.h`。保留 `dist` 中现有正式版。
- `models` 是原版模型与字典。v5turbo 下另有 native-fp16 和 native-fp32 融合图。测试英文录音在 `build/dev-win/ref.wav`。回传时只带源代码、测试和文档，不包含录音、模型、机器环境、缓存和凭证。
- [调用示例和诊断](docs/LINUX.md)中的 C、HTTP、命令行接口同样适用于 Windows。控制台应保持可见。先检查现有工具和依赖，测试 CPU 不需要重新下载模型。下列 PowerShell 命令均从仓库根目录运行。

```powershell
git status --short --branch
$bin = "build/dev-win/bin"
$ref = "build/dev-win/ref.wav"
$prompt = "Hello everyone. It is a beautiful day to go for a walk in the park."
& "$bin/gsv-download.exe" --models models --verify
python tests/desktop.py $bin models $ref $prompt
python tests/direct.py "$bin/gsv.dll" models $ref $prompt
python tests/residency.py "$bin/gsv.dll" models $ref $prompt --version v2ProPlus
& "$bin/gsv-server.exe" --models models --model-dir "voice=models" --port 9880
```

## 检查清单

1. 测试页打开 http://127.0.0.1:9880/，选择 voice、v5turbo，上传参考音频，填写英文原文并选择英文参考。比较 8、16 步。检查重复合成命中参考、实时率、延迟、进程工作集和内存。用中文、空格路径和 Excel UTF-8 CSV 检查 CLI。别名 voice 在示例中指向原版。若有授权的专用 ONNX 目录，替换为该目录再次测试，无需上传权重。
2. 连续调用、取消、卸载和再次加载。检查未知模型、损坏 WAV、内存预算过低时的报错和恢复。验证 DLL v1 旧调用省略版本时回到默认 v2PP，显式 gsv_load 预设可被后续请求继承。并发访问只允许在所有调用结束后销毁。关闭控制台后观察进程是否退出。评估 Windows 控制台中断与服务的优雅停机，代码入口为 src/server.cpp。
3. src/monitor.cpp 使用 Windows 进程工作集、可用物理内存和可选的 System32 NVML。核对 GPU 0 整卡显存与系统读数，无法读取时应显示不可用。测试多显卡时核实 CUDA 可见设备与 NVML 的编号对应关系。当前不支持逐进程 GPU 显存计数。
4. GPU 后端请用独立目录和与编译版本匹配的 ORT GPU 库，避免改动 CPU 包。先核对显卡、驱动和已安装运行库。确认 CUDA 路径后依次检查 FP32/FP16 融合图、TensorRT、WebGPU 和 Vulkan。记录每个后端实际可用性，分开记录模型加载、首次合成和热请求。详细配置见 [GPU 说明](docs/BUILD.md#gpu)。未装合适依赖时保留待办。
5. CUDA Graph 目前只在 Linux 实现。Windows 接续入口为 src/graph.cpp 的 replay 和 src/providers.cpp 的 TensorRT 配置。若移植，只从已加载的受信任 CUDA 运行库解析 cudaMemcpy，保留固定地址的输入、时间步和输出，变长时先释放绑定再重建会话。对照 tests/live.py 检查相同种子、变长、CFG、DiT 缓存和切换模型。未实测前请记录为待验证。

请记录系统、GPU、运行库版本、git 提交、实测命令、退出码、测试结果及必要的脱敏日志。Windows 未经用户确认前不进行大版本发布。
