# Windows x64 构建与验证

[Windows Server 2022 完整回归](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53123621241/job/164504254552) 在 dev 提交 `b3c0571` 上验证了 x64 CPU 的两种模型、DLL、五种语言、中文和空格路径、CSV、HTTP、跨线程取消恢复及 Ctrl+Break。检查包含空闲退出、同端口重新监听和合成中断。配套的 [Linux 回归](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53123634161)也通过。

Windows 11 本机此前已验证 CPU 合成。使用同一段英文测试录音与原版模型，v2ProPlus 的 DLL 热请求用时 2.37 秒，v5turbo 8 步用时 9.37 秒。这是上轮 CPU 包的单次取样，不能用于估计 GPU 性能。Edge 测试页可在 8 和 16 步间切换，重复请求命中参考缓存。主动卸载后会话数归零。

旧包 Ctrl+Break 返回 0xC000013A。新版服务器收到控制台中断时取消合成、停止监听并等待工作线程退出。直接关窗时系统留给进程的时间有限，需要在 Windows 桌面单独复测。NVML v2 单列驱动预留显存，缺失时退回旧版计数。详见 [GPU 真机复测说明](WINDOWS_GPU.md)。Windows CUDA、TensorRT、CUDA Graph、WebGPU、Vulkan 尚待真机确认。

使用预编译包时请保留 bin 下的全部 DLL。若提示缺少 MSVCP140 或 VCRUNTIME140 系列 DLL，请安装或更新微软 Visual C++ x64 运行库。在项目根目录可执行 `dist/bin/gsv-download.exe --models models --verify` 验证已有模型。

## 从源码复测

1. 检查 Git、CMake、Visual Studio 2022 或更新版的 MSVC 和 Windows SDK。准备 zlib、带 HTTPS 的 libcurl 7.85+ 以及 x64 ONNX Runtime 1.22+。可用 vcpkg 的 x64-windows 动态库。先检查本机已有依赖。
2. 用开发者 PowerShell 配置。示例假设已有 vcpkg 并安装上述依赖，`ORT_ROOT` 指向解压的 ORT SDK。可改为 `-DORT_LIBRARY=C:/.../onnxruntime.lib`。
3. 将 ORT 的 onnxruntime.dll、需要的执行提供程序 DLL、libcurl、zlib 及其依赖放到程序目录或当前测试进程的 PATH。请同时保留第三方许可证。

```powershell
cmake -S . -B build-win -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" "-DORT_ROOT=$env:ORT_ROOT"
cmake --build build-win --config Release --parallel 3
$env:Path = "$env:ORT_ROOT/lib;$env:VCPKG_ROOT/installed/x64-windows/bin;$env:Path"
ctest --test-dir build-win -C Release --output-on-failure
cmake --install build-win --config Release --prefix dist
dumpbin /exports dist/bin/gsv.dll
```

4. 确认 gsv.dll、gsv.lib 和三个程序 gsv-cli.exe、gsv-server.exe、gsv-download.exe。检查 [gsv.h](../include/gsv.h) 的导出名能直接由 C / ctypes 调用。
5. 若已有 models 目录先运行 `dist/bin/gsv-download.exe --models models --verify`。未安装时去掉 `--verify` 下载。使用有权使用的录音执行 [测试](BUILD.md)，并测试带空格及中文路径、Excel UTF-8 CSV、WAV 下载和服务关闭。
6. 打包时从干净安装目录测试启动，检查依赖 DLL、许可文件与 SHA-256。把编译器、ORT 版本、后端、实测结果和剩余问题写入发布记录。请勿提交模型、测试录音、凭证和生成目录。
