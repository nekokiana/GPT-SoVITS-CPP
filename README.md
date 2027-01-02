# GPT-SoVITS C++

使用 ONNX Runtime 在本机运行原版 **v2ProPlus（32 kHz）** 和 **v5turbo（48 kHz）**。支持 C ABI、CSV 批量合成、本地 HTTP 服务和按需下载。桌面程序与移动端接口共用 C++17 核心。合成不依赖 Python、Node.js 或浏览器。

[下载发行版](https://github.com/nekokiana/GPT-SoVITS-CPP/releases) · [模型仓库](https://modelscope.cn/models/leletxh/GPT-SoVITS-ONNX) · [构建和测试](docs/BUILD.md) · [Android 与 iOS](docs/MOBILE.md) · [导出模型](https://github.com/nekokiana/GPT-SoVITS-ONNX-Exporter/blob/main/tools/web_onnx/README.md) · [JavaScript 版](https://github.com/nekokiana/GPT-SoVITS-JS)

Native GPT-SoVITS inference with a stable C entry point, local WAV input/output, a CSV-capable CLI and a loopback HTTP server. The three desktop programs share the same model directory. Use voices you have permission to synthesize.

## 桌面下载

[常驻模式、专用模型与 Linux 优化](docs/LINUX.md) · [Windows 运行库与实测](docs/WINDOWS.md) · [发行说明](docs/releases/v1.0.0.md) · [移动端宿主](docs/MOBILE.md)

Linux 和 Windows x64 的 [Actions 构建](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/workflows/platforms.yml) 分为 CPU 包和 **`-gpu-cuda13` 包**。后者包含 ONNX Runtime 的 CUDA 和 TensorRT 执行提供程序。**需自行安装 NVIDIA 驱动、CUDA 13、cuDNN 9，使用 TensorRT 时另装 TensorRT 10**。详见[安装和验证](docs/GPU.md)。旧版 v1.0.0 只提供 CPU 包。

运行 `bin/gsv-server --models models --model-dir voice=/data/voice`，在 [本机测试页](http://127.0.0.1:9880/) 选择模型、参考音频和参数。CLI、CSV、HTTP 和宿主都支持 `modelId` 与 `steps`。原版 v5turbo 在 GPU 包中默认下载两套融合图，可用 `--native none` 跳过。专用模型需用[共享转换器](https://github.com/nekokiana/GPT-SoVITS-ONNX-Exporter/tree/dev)单独生成。

## 既有发行版验证记录

| 目标 | 进度 |
| --- | --- |
| Linux x86-64 | GitHub Actions 构建，提供 x86-64 桌面包和[本机 GPU 实测](docs/LINUX.md) |
| Windows x64 | [Windows Server 2022](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53105644473) 已验证两版合成、DLL、CLI、CSV 和 HTTP，另见 [Windows 11 GPU 实测与依赖](docs/WINDOWS.md) |
| macOS | [macOS 15 ARM64](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53104558492) 实测动态库、CSV 与 HTTP 合成 |
| Android | [Android 14 x86_64 模拟器](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53105576070) 实测 Java/JNI 两版合成，ARM64 编译通过，未测真机 |
| iOS | [iPhone 16 Pro 模拟器](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/runs/53104558492) 实测 Swift 调用和两版合成，未测真机 |

[跨平台测试说明](docs/BUILD.md#github-actions-跨平台测试) · [GitHub Actions 构建](https://github.com/nekokiana/GPT-SoVITS-CPP/actions/workflows/platforms.yml)

## 开始使用

解压 Linux 包后在解压目录运行。自行编译的用户可从安装目录运行相同命令。Windows 在程序名后加 `.exe`。使用有权使用的 3–10 秒清晰单人 WAV，每段最多 50 MiB，所有参考音频合计最多 64 MiB。支持 PCM 16/24/32 位及浮点 32 位，8–192 kHz、1–8 声道。输出为单声道 16 位 WAV。

```sh
./bin/gsv-download --models models --version v2ProPlus
./bin/gsv-cli --models models --reference ref.wav --text "你好，今天天气很好。" --output hello.wav
```

v5turbo 需要录音原话。扩散步数较少时可能出现电音，可尝试 8、16 或 32 步。

```sh
./bin/gsv-download --models models --version v5turbo
./bin/gsv-cli --models models --version v5turbo --reference ref.wav --prompt "这里填录音原文。" --text "欢迎使用语音合成。" --steps 8 --seed 5213 --output turbo.wav
```

下载器默认下载两版，标准模型共约 2.7 GB。GPU 包默认再下载约 1.16 GB 的融合图，可用 `--native none|fp32|fp16|all` 选择。共用文件只需一份。也可直接指定现有模型目录，该目录下需要 `gpt/manifest.json` 和所选声学模型的 `manifest.json`。下载器使用[内置清单](manifests)，按大小和 SHA-256 检查文件，跳过已验证文件，失败最多重试两次。重跑时会重新下载未完成的单个文件。`--base` 可指向相同布局的 HTTPS 镜像。请在独立目录保存自定义模型。

```sh
./bin/gsv-download --models models --verify
```

`--verify` 只按本地清单校验，不联网。只安装一版时请同时指定 `--version`。合成时检查清单和文件大小，更新模型前应卸载或销毁相关引擎。请使用可信的模型文件和清单。

## 批量合成

将 [jobs.csv](examples/jobs.csv) 和参考 WAV 放在同一目录，修改文本、文件名及参考录音原话。可用 `--options settings.json` 传入全局 JSON 参数。各列非空值覆盖命令行配置，路径相对于 CSV 所在目录解析。

```sh
./bin/gsv-cli --models models --csv examples/jobs.csv --seed 5213
```

使用 UTF-8 CSV，可含 BOM。支持逗号、双引号转义及带换行的字段。默认仅按显式换行分段。`extra` 列填写 JSON 字符串数组，单条命令可重复使用 `--extra voice.wav`。程序默认保护已有结果，显式传入 `--overwrite` 才覆盖。每条成功记录向 stdout 输出一行 JSON，失败记录写入 stderr 并继续。退出码 0 表示成功，1 表示启动或单条任务失败，2 表示批次中有失败项。

## HTTP

```sh
./bin/gsv-server --models models --port 9880
```

仅监听 `127.0.0.1`。`GET /health` 查看服务状态，`GET /defaults` 获取完整默认参数。`POST /synthesize` 通过 multipart 上传一个 `reference` 文件和可选的多个 `extra` 文件。合成参数既可放在 `options` JSON 中，也可使用同名表单字段，后者优先。请求总大小限制 64 MiB。

```sh
curl --fail-with-body http://127.0.0.1:9880/synthesize \
  -H 'X-GSV-Client: 1' -F 'reference=@ref.wav' \
  --form-string 'text=你好，欢迎使用语音合成。' \
  --form-string 'options={"version":"v2ProPlus","speed":1.1,"seed":5213}' \
  -o output.wav
```

成功时返回 `audio/wav` 和 `X-Seed`、`X-Sample-Rate`、`X-Reused`、`X-Cache-Hits`。无效参数返回 400。为限制浏览器跨站调用，Host 必须对应当前监听端口的 127.0.0.1 或 localhost。合成请求缺少指定客户端头或携带不同源的 Origin 时返回 403。引擎忙时返回 429。客户端头不提供身份验证。服务面向单用户本地进程，所有请求共享上次语义，不应直接暴露到公网。

## 推理参数

CLI 用 `--参数名 值`，JSON、HTTP、CSV 使用同名字段，区分大小写。布尔值用 `true` 或 `false`。

| 名称 | 默认 | 说明 |
| --- | --- | --- |
| text / prompt | 空 | 合成文本必填，参考文本与录音对应。每项上限 16 KiB |
| version | v2ProPlus | v2ProPlus、v5turbo |
| modelId | default | 已登记的本地 ONNX 模型目录别名 |
| profile | standard | 标准图，或 v5turbo 专用 fp32、fp16 融合图 |
| lowMemory | false | 开启后按阶段释放会话 |
| backend | auto | [auto](docs/LINUX.md#自动选择后端) 在显存足够且运行库和融合图齐全时为 GeForce RTX 3060 及后续同档以上显卡选择 TensorRT，其余使用 CPU。tensorrt 需要 v5turbo 融合图。[cuda、webgpu 和 vulkan](docs/BUILD.md#gpu) 在 Linux 实测。coreml 和 xnnpack 需另配执行提供程序，尚未实测 |
| promptLang / targetLang | all_zh | all_zh、en、all_ja、all_ko、all_yue、zh、ja、ko、yue、auto、auto_yue |
| refFree | false | v2ProPlus 可跳过参考文本，留空时自动跳过 |
| speed / pause | 1 / 0.3 | 语速 0.6–1.65，段后静音 0.01–1 秒 |
| topK / topP | 15 / 1 | 1–100 的整数 / 0–1 |
| temperature / repetition | 1 / 1.35 | 温度 0–1，重复惩罚 0–2，0 关闭惩罚 |
| seed | -1 | -1 随机或 0–4294967295 的整数 |
| freeze | false | 同一引擎内复用相同版本、文本、目标语言和多音字开关对应的上次语义 |
| useG2pw | true | 中文多音字模型，关闭可降低运行内存 |
| steps / cfg | 4 / 0 | v5turbo 扩散步数 4、8、16、32，CFG 0–2 |
| ditCache | off | 16 步及以上支持 auto、f4、f8、f16 |
| ditFront / ditThreshold | -1 / 0.02 | -1 跟随模式，0 禁用，1–21 指定前置层数。阈值非负 |
| ditWarmup / ditDownsample | 8 / 4 | 预热 0–32，下采样 1–1000，均为整数 |

旧预览版的 CUDA Graph 已移除。请使用普通 TensorRT。旧配置中的 `cudaGraph: false` 可继续读取，启用回放时会返回明确错误。

### 查看 DiT 缓存效果

在 CLI 的单行 JSON、HTTP `/status` 的 `last` 或宿主的 `gsv_status()` 中检查以下字段。C ABI v1 的结果结构保持不变。

| 字段 | 含义 |
| --- | --- |
| `evaluations` | 已启用缓存的扩散步数，包含预热。声学块和 CFG 分支分别计数 |
| `cacheEligible` | 已有残差且通过预热限制的候选次数 |
| `cacheMinDrift` | 候选中最小的相对漂移。没有候选时为 `null` |
| `cacheHits` | 漂移严格小于 `cacheThreshold` 时复用残差的次数 |

测试页显示上次合成的命中数、候选次数、最低漂移和阈值。HTTP 合成响应还包含 `X-Cache-Hits`、`X-Cache-Evaluations`、`X-Cache-Eligible` 和有候选时的 `X-Cache-Min-Drift`。

例如每个声学块采样 16 步、预热 8 步，3 个块且 CFG 为 0 时最多有 24 次候选。最低漂移为 0.041 时，默认阈值 0.02 不会命中。`auto` 自动选择前置层数，仍遵守指定阈值。提高阈值后可能改变音质，建议固定种子试听。DiT 缓存只在单个块的同一分支内生效，与参考特征命中、复用上次语义和 TensorRT 引擎缓存相互独立。

v2ProPlus 最多接受 16 条辅助参考，启用时使用辅助参考的平均音色。v5turbo 只接受一段录音。一次最多 64 个非空行，单个中文上下文最多 510 字，单段参考和目标音素合计最多 4000 个，最多生成 1500 个语义标记。建议手动换行。

## 嵌入其他软件

[include/gsv.h](include/gsv.h) 是公共 C 接口。动态库名为 `gsv.dll`、`libgsv.dylib` 或 `libgsv.so`。模型目录和 JSON 使用以零结尾的 UTF-8 字符串。音频使用内存中的完整 WAV。可参照 [Python ctypes 示例和测试](tests/direct.py)。

```c
#include "gsv.h"
#include <stdio.h>

int speak(const void *wav, size_t bytes, FILE *output) {
    gsv_engine *engine = gsv_create("models");
    if (!engine) return -1;
    gsv_bytes clip = { wav, bytes };
    gsv_result result = {0};
    int rc = gsv_synthesize(engine, "{\"text\":\"你好，世界。\"}", &clip, 1, &result);
    if (rc == 0) {
        if (fwrite(result.wav.data, 1, result.wav.size, output) != result.wav.size) rc = -2;
        gsv_release(&result);
    }
    gsv_destroy(engine);
    return rc;
}
```

实际项目可长期持有引擎。同一引擎串行处理，调用返回后才能销毁。输入由调用方持有，输出由 `gsv_release` 释放。失败后在同一线程用 `gsv_error()` 读取错误。`gsv_abi_version()` 当前为 1。

## 精度与许可

原生文本前端复用 ONNX 和词典。数字按位处理，普通话变调、英语词性、日语分词和韩语连读采用简化实现，混合语种识别也有差异。各语种的非静音测试仅证明流程可用。发音、重采样、浮点计算和随机采样都可能与 Python 或 JS 版不同。

源自 [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 与 [GPT-SoVITS-JS](https://github.com/nekokiana/GPT-SoVITS-JS)，代码按 [MIT](LICENSE) 开源。[依赖许可](THIRD_PARTY.md)和[模型与词典许可](https://github.com/nekokiana/GPT-SoVITS-ONNX-Exporter/blob/main/tools/web_onnx/NOTICE.md)分别适用。
