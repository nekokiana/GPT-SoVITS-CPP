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

Linux 预览包来自 Ubuntu 26.10 x86-64，含 CPU 版 ONNX Runtime 1.32.0，使用系统 libcurl.so.4、zlib、glibc 2.38+ 与提供 GLIBCXX_3.4.32 的 libstdc++。较旧发行版建议自行编译。发布包不包含权重。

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

在 [Native platform checks](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/workflows/platforms.yml) 选择 Run workflow。工作流仅手动触发，对仓库只申请读取权限。也可用 GitHub CLI 指定平台。

```sh
gh workflow run platforms.yml -f target=all -f speech=true
```

- `target` 可选 `windows`、`apple`、`android`、`mobile` 和 `all`。Apple 任务在同一台 ARM64 Mac 上运行 macOS 和 iOS Simulator 测试。mobile 组合 Apple 和 Android 任务。
- `speech=false` 只验证编译、加载及接口。启用后，每台运行器各自从 ModelScope 下载 58 个公开资源，并校验仓库中固定的字节数和 SHA-256。参考 WAV 在运行器临时生成，无需提供真人音频或令牌。
- 桌面端测试通过 CLI 和 HTTP 检查 CSV、输入错误、语义复用、输出速率和非静音波形。Windows 还从 Python 动态加载 DLL。手机端以 Swift 或 Java 调用相同 C ABI，分别验证 v2ProPlus 和 v5turbo。
- Android 编译 arm64-v8a 和 x86_64，虚拟设备运行 x86_64。iOS 使用 arm64 模拟器切片。测试在模拟系统中启动命令行进程，不覆盖 APK、IPA 安装、应用签名、后台运行、商店上架或真机资源限制。
- Windows 完整测试成功时提供短期的 `windows-x64-tested` 构建产物，保留一天，不含模型或录音。
