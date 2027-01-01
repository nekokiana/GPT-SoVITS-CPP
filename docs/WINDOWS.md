# Windows 接手清单

本版已在 Linux CPU 验证。以下 Windows x64 流程待 Windows 环境执行。请在独立仓库根目录工作，保留用户已有文件。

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
