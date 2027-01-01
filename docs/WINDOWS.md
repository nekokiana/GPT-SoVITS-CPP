# Windows x64 构建与验证

[Windows Server 2022 完整回归](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53123621241/job/164504254552) 在 dev 提交 `b3c0571` 上验证了 x64 CPU 的两种模型、DLL、五种语言、中文和空格路径、CSV、HTTP、跨线程取消恢复及 Ctrl+Break。检查包含空闲退出、同端口重新监听和合成中断。配套的 [Linux 回归](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53123634161)也通过。

Windows 11 本机此前已验证 CPU 合成。使用同一段英文测试录音与原版模型，v2ProPlus 的 DLL 热请求用时 2.37 秒，v5turbo 8 步用时 9.37 秒。这是上轮 CPU 包的单次取样，不能用于估计 GPU 性能。Edge 测试页可在 8 和 16 步间切换，重复请求命中参考缓存。主动卸载后会话数归零。

旧包 Ctrl+Break 返回 0xC000013A。新版服务器收到控制台中断时取消合成、停止监听并等待工作线程退出。直接关窗时系统留给进程的时间有限，需要在 Windows 桌面单独复测。NVML v2 单列驱动预留显存，缺失时退回旧版计数。详见 [GPU 真机复测说明](WINDOWS_GPU.md)。下表记录了后续 GPU 测试。

使用预编译包时请保留 bin 下的全部 DLL。若提示缺少 MSVCP140 或 VCRUNTIME140 系列 DLL，请安装或更新微软 Visual C++ x64 运行库。在项目根目录可执行 `dist/bin/gsv-download.exe --models models --verify` 验证已有模型。

## Windows 11 真机结果

[dddf29d](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53134814956) 在 Core Ultra 9 275HX、RTX 5070 Laptop 8 GB、WDDM 617.14 上测试。使用 ORT 1.32.0、CUDA 13、cuDNN 9.20、TensorRT 10.16.1.11 和 WebGPU 插件 0.6.0。各组复用同一条 69 字输入、参考录音、提示文本和种子，v5turbo 16 步、CFG 0、输出 48 kHz 单声道 12.78 秒。关闭语义复用。每组一个进程，加载和首次合成单独计时，再交替测 DiT 自动和关闭各三次。热请求列为中位数 / P95，三个样本的 P95 即最大值。显存为进程专用显存的 PDH 采样峰值，约 20 ms 一次，短峰值可能漏采。

| 后端与精度 | 加载 / 首次 ms | 自动 ms | 关闭 ms | 关闭时倍速 | 合成峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 5431 / 90487 | 86126 / 86374 | 72037 / 89159 | 0.177× | 未采集 |
| CUDA FP32 | 6449 / 23709 | 4279 / 4290 | 4263 / 4265 | 2.998× | 3782 |
| CUDA 混合 FP16 | 3625 / 8198 | 3965 / 3978 | 3945 / 3972 | 3.239× | 3454 |
| TensorRT FP32 | 7755 / 57853 | 3812 / 3863 | 3814 / 3855 | 3.351× | 3802 |
| TensorRT 混合 FP16 | 6042 / 60016 | 3012 / 3415 | 3022 / 3188 | 4.230× | 2844 |
| 自动选择 → TensorRT FP32 | 7445 / 10463 | 3814 / 3831 | 3812 / 3828 | 3.352× | 2966 |
| Vulkan FP32，宿主预加载 | 5627 / 16519 | 8642 / 9526 | 8612 / 9014 | 1.484× | 4740 |
| WebGPU FP32，Dawn DXC | 5950 / 16070 | 9686 / 9790 | 9572 / 9590 | 1.335× | 4845 |
| WebGPU FP32，LunarG DXC | 6275 / 13445 | 9905 / 10319 | 9772 / 9972 | 1.308× | 4845 |

- 显式 TensorRT 首次合成包含构建引擎。自动组在约 6018 MiB 空闲显存下复用 FP32 引擎，7 次均未回退。各组 DiT 自动缓存均为 0/72，最低漂移约 0.041，高于 0.02。CPU 组后半程波动较大，不能把时间差归因于缓存。
- 另以同一批 4 个 Windows FP32 引擎比较 da1bf17 和 dddf29d。两版关闭 DiT，4 组变长输入各 3 次，12 对 WAV 的 SHA-256 均相同。专用显存峰值从 3497.55 降至 3031.54 MiB，减少 466.01 MiB（13.3%）。首条峰值增加 124 MiB。两版卸载后都约 152 MiB。每例只有两次热请求，尚不能判断持续提速。
- 独立的变长测试完成 36/36 次，常驻和累计创建均为 19 个会话，未发生 OOM。固定输入的 TensorRT 两种精度和变长第 3 例出现首次与热请求哈希不同，时长相同。两套有效 DXC 的 14 条固定请求 WAV 哈希一致。未做主观听评。
- CUDA、TensorRT、CLI、CSV、HTTP、错误恢复、Ctrl+Break 和独立 conhost 关窗通过。默认 Windows Terminal 关窗仍需人工确认。下列两项兼容性处理在旧版验证过，内置加载器的新 DLL 需在 Windows GPU 实机复测。

## WebGPU 与 Vulkan 运行库

在独立的 x64 程序目录准备同版 ORT 和插件，保留插件配套的 D3D12 子目录。将 GSV_WEBGPU_LIBRARY 设为该目录中 onnxruntime_providers_webgpu.dll 的绝对路径。不要修改系统 PATH。GitHub 的 Windows CPU 包不附带这套可选 GPU 依赖。

**WebGPU** 在这台机器上使用 D3D12。原插件所配 DXC 1.8.2502.8 在创建计算管线时报 E_INVALIDARG，Windows SDK 的 1.9.2602.17 报 E_FAIL。仅更换插件同目录的 dxcompiler.dll 即可完成两版合成，没有额外放置 dxil.dll。尚未定位编译器内部的失败参数。按文件哈希复测，版本号不能单独判定兼容性。

| 文件 | 测试使用的 SHA-256 |
| --- | --- |
| WebGPU EP 0.6.0 x64 | `6bf102c322d6bad5b1b5a04b0b0c3d43191f70f428ad1d6b4c43719674fc57d9` |
| D3D12/D3D12Core.dll，Agility 721 | `97e081df6724064c1d1a6cc9de0e9cf5817ada128eca6e0e8201e79be15a4f9a` |
| LunarG Vulkan SDK 1.4.350.0 x64，DXC 1.9.0.5347 | `6e990d20e53390cde413ce9a8016a8f43582e325a04cf72ecc706b4bea504f0c` |
| Google Dawn Custom Build 1.9.2602.0，机器本地对照 | `793b567f181d47e0ea40b3fe6ea426fbc98b0abfdf7cd22a4162d094422abada` |

复现实验可从 [LunarG SDK](https://vulkan.lunarg.com/sdk/home#windows) 选择 [1.4.350.0](https://vulkan.lunarg.com/doc/view/1.4.350.0/windows/getting_started.html)，核对其中 x64 DXC 的签名和哈希。SDK 是编译器来源，选择 WebGPU 时仍由 Dawn 选择后端。更换插件或 DXC 后需重新实测。正式分发前应核对具体二进制的来源、[DXC 许可](https://github.com/microsoft/DirectXShaderCompiler/blob/main/LICENSE.TXT) 和[第三方声明](https://github.com/microsoft/DirectXShaderCompiler/blob/main/ThirdPartyNotices.txt)。本地软件中的 DLL 仅供本机验证，不上传到仓库或 Release。

**Vulkan** 在旧包直接请求时出现 Windows 错误 87，宿主从 System32 预加载 vulkan-1.dll 后两版均通过。自 [0b477ca](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53144689171) 起，显式请求 Vulkan 时由核心在枚举设备前加载系统运行库。每个引擎保留一个引用，在会话和 ORT 环境销毁后释放。其他后端不执行该加载步骤。系统缺少运行库时检查显卡驱动。Actions 的 Windows Server 环境没有 Vulkan 加载器，覆盖缺失依赖和重复失败路径。正常加载与实际推理按[真机交接](../WINDOWS_HANDOFF.md)验证。

## Windows Server 2022 常驻性能基线

[dev 9502ec7 测试](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53136863421)通过了 Windows x64 构建、CLI、CSV、HTTP、DLL 和实际合成测试。Actions 运行器为 4 个逻辑处理器、约 16 GiB 内存，使用 ORT 1.32.0 CPU、v5turbo standard、16 步和种子 5213。参考录音由 Windows System.Speech 生成，目标为“你好，今天天气很好。”。输出 3.02 秒，加载 2.63 秒，首次合成 47.68 秒。

| DiT | 热请求数 | 中位数 | P95 | 实时倍速 |
| --- | ---: | ---: | ---: | ---: |
| 自动 | 3 | 44.27 s | 44.48 s | 0.068× |
| 关闭 | 3 | 44.24 s | 44.65 s | 0.068× |

最近秩 P95 是各组最大值。7 次 WAV 哈希一致，39 个会话常驻。自动模式每次 8 个候选、0 次命中，最低漂移约 0.0441，高于阈值 0.02。进程工作集采样峰值 3784 MiB，卸载后 35 MiB。手动运行 Windows 工作流并开启 speech 后，可从 `windows-cpu-benchmark` 下载 JSON 和 CSV。

[0b477ca 的 Windows Server 回归](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53144735672)再次通过两版 CPU 合成、CLI、CSV、DLL 和 HTTP。相同的公开短句、standard 图和 16 步设置下，7 条 WAV 哈希一致，39 个会话常驻。自动与关闭 DiT 的热中位数分别为 41.65 和 41.61 秒，进程工作集采样峰值为 3782 MiB，卸载后 21 MiB。不同运行器的计时不能用于推断 GPU 加速幅度。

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
