# Windows 11 真机交接 · dev

本轮需要完成 **性能对照、显存采样和功能回归**。请在 Windows 真机使用独立 PowerShell 控制台，按 [测试说明](docs/WINDOWS_GPU.md) 执行，完成后把数据写到工作区根目录的 `WINDOWS_GPU_RESULTS.md`。保留之前的 `WINDOWS_RESULTS.md`。

## 从这里开始

Windows 可见卷标为 `Project`。在该卷的 `GPT-SoVITS-CPP` 根目录运行以下命令。若当前已经在测试包内，直接打开包内的 `docs/WINDOWS_GPU.md`。

```powershell
git status --short --branch
Set-Location .\build\windows-gpu-dddf29d
Get-Content -Encoding utf8 .\docs\WINDOWS_GPU.md
```

- 测试包由 [dddf29d 的 Windows x64 Actions 产物](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53134814956) 和本地 GPU 运行库组成。基线 DLL 来自 [da1bf17](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53131153660)。两者都已移除 CUDA Graph。不要使用旧测试包、旧页面或带回放开关的命令。
- 用包内的 tests、src、web 和头文件。外层仓库仍有上轮 Windows 改动，保留原状。模型和词典复用外层 `models`。两份 DLL 共用 Windows GPU 运行库，但必须用不同进程加载。
- 保持接电、同一功耗模式。先记录 GPU、驱动、系统和空闲显存。性能测试串行执行，暂停其他占用大量显存的工作，避免同时运行推理服务器。某个后端失败时记录失败阶段、退出码和脱敏错误，继续其他组。自动回退 CPU 时单独标记。
- 优先比较同引擎下的 **进程专用显存峰值、请求结束后的常驻量、卸载后余量和音频一致性**。保留节省显存且延迟可接受的方案。禁止对某条文本、音频或种子做特化，禁止用降步数、降精度或复用上次语义代替优化。

## 交付清单

1. v5turbo 16 步固定输入，CPU、CUDA、TensorRT、WebGPU、Vulkan 分别先开再关 DiT。另测自动选择与 CUDA、TensorRT 混合 FP16。记录首次、热中位数、P95、倍速和缓存命中。
2. TensorRT 两版同缓存对照 12 次，检查每条 WAV 哈希。再按规定顺序完成 36 次变长合成。若显存计数器不可用，报告缺失项与原因，不填零。对照 Linux 数据时注明 Windows 的 WDDM、驱动和图精度。
3. 验证 v2ProPlus、v5turbo、DLL 复用、命令行及 CSV、HTTP、手动切分、模型切换、取消、内存保护和控制台退出。程序启动时控制台保持可见。
4. 将每组的 `run.json`、`requests.csv`、失败日志及必要的试听样本留在测试包的 `results` 里。报告写明实际命令、结果目录和未测项。若要修复问题，在包外另存补丁并在报告中指出适用提交。

Windows 端不推送、合并、打标签或发布。后续构建交给 GitHub Actions，待用户确认真机结果后再由 Linux 侧处理发布。私人录音、输入文本、模型、缓存、机器路径和凭证均留在本机。
