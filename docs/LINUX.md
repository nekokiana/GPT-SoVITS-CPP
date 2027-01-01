# 常驻推理与 Linux GPU

`dev` 开发版使用 [C ABI](../include/gsv.h) v1。桌面合成程序按动态库方式链接，默认前台运行。每个引擎只维护一套活动模型。多个引擎各自占用内存。

## 专用模型与参考音频

用[共享转换器](https://github.com/nekokiana/GPT-SoVITS-ONNX-Exporter/tree/dev)把匹配的 GPT 和 SoVITS 推理权重导出到独立目录。例如，以下命令在配置好的转换器仓库运行。

```sh
python -m tools.web_onnx.export --out /data/voice --target gpt v5turbo --gpt voice.ckpt --sovits voice.pth
python -m tools.web_onnx.native --models /data/voice --precision fp16
python -m tools.web_onnx.check_native --models /data/voice --precision fp16
```

标准推理只需要第一步。v2PP 用 `v2ProPlus` 替换版本名并跳过后两步。目录下应有 `gpt/manifest.json` 和对应声学子目录的清单及资源。不同 GPT 请分开导出。更换原始权重后重新生成融合图。仅使用可信模型和有权使用的录音。

用 `--models /data/voice` 直接指定一套专用模型，或用可重复的 `--model-dir 名称=目录` 添加可选模型。默认目录对应 `default`。相对模型目录从启动目录解析。原始 CKPT、PT、PTH 需要先转换。

```sh
bin/gsv-cli --models models --model-dir voice=/data/voice --modelId voice \
  --version v5turbo --reference ref.wav --prompt "这里填录音原话。" \
  --text "你好，欢迎使用语音合成。" --steps 16 --cfg 0.25 --speed 1.1 --output test.wav

bin/gsv-server --models models --model-dir voice=/data/voice --port 9880
```

CSV 也可指定同名参数。空列使用命令行设置或默认值，各行按顺序处理，同一套模型留在内存中。

```csv
modelId,version,reference,prompt,text,steps,cfg,speed,output
voice,v5turbo,ref.wav,这里填录音原话。,你好。,16,0.25,1.1,a.wav
default,v2ProPlus,ref.wav,,再见。,,,1,b.wav
```

## HTTP 与测试页

浏览器打开 [本机测试页](http://127.0.0.1:9880/)。页面和脚本内置在服务器中，可以手动分段、录音或上传、预加载、合成、停止、试听和下载。v5turbo 扩散步数少时可能出现电音。服务启动时只登记目录，首个请求可以直接合成。

```sh
url=http://127.0.0.1:9880
client='X-GSV-Client: 1'
curl --fail-with-body -H "$client" -H 'Content-Type: application/json' \
  -d '{"modelId":"voice","version":"v5turbo","steps":16,"cfg":0.25}' "$url/model/load"
curl --fail-with-body -H "$client" -F 'reference=@ref.wav' \
  --form-string 'modelId=voice' --form-string 'version=v5turbo' \
  --form-string 'prompt=这里填录音原话。' --form-string 'text=你好。' \
  -F steps=8 -F speed=1.1 "$url/synthesize" -o voice.wav
curl -H "$client" "$url/status"
curl -H "$client" -d '' "$url/model/unload"
```

- `GET /defaults` 返回全部参数及默认值。[参数表](../README.md#推理参数)同样适用于 C 接口、HTTP、CLI 和 CSV。请求只能选择已登记的模型 ID，禁止 HTTP 指定任意文件路径。每次合成都提交主录音，v2PP 可附加最多 16 个 `extra` 文件。
- `POST /model/load` 接受至多 4096 字节的 JSON。预加载 GPT 和声学图，语种资源按需初始化。只有显式加载才设置后续默认参数。未显式加载时，单次请求省略的字段使用 /defaults，兼容原有 ABI。切换模型会清空原模型的预设参数。切换时建议明确给出全套模型字段，尤其从 TensorRT 切回 v2PP 时使用 `{"modelId":"default","version":"v2ProPlus","backend":"cpu","profile":"standard","lowMemory":false}`。
- `GET /status` 返回已登记的 models、当前 model、状态、会话数 sessions、累计创建次数 created、调用次数 calls、估算总进度 progress（0–100）和设备信息。last 含上次合成延迟、音频时长、实时率 RTF、实时倍速、有效扩散步数、种子与缓存信息。进度按合成阶段、行、分块与扩散步分配，不能预测剩余时间。
- 合成和模型操作互斥，忙时返回 429。`POST /cancel` 协作取消，当前算子或引擎编译可能仍需运行到检查点。取消或运行时出错会清空会话，下一次可重新加载。Linux 服务器收到 SIGINT 或 SIGTERM 后停止接收请求并等待工作线程退出。日志写入控制台。
- 同一服务器的客户端共享当前模型、预设和上次语义。服务仅用于可信本机环境。避免不同用户共享进程。

## 宿主持有引擎

```c
#include "gsv.h"

int prepare(gsv_engine *e, const void *wav, size_t size) {
    gsv_bytes clip = {wav, size};
    if (gsv_register_model(e, "voice", "/data/voice")) return -1;
    if (gsv_set_reference(e, &clip, 1)) return -1;
    return gsv_load(e, "{\"modelId\":\"voice\",\"version\":\"v5turbo\","
                       "\"prompt\":\"这里填录音原话。\",\"steps\":16}");
}

int speak(gsv_engine *e, gsv_result *result) {
    return gsv_synthesize(e, "{\"text\":\"你好。\",\"steps\":8,\"cfg\":0.25}",
                          NULL, 0, result);
}
```

1. 调用一次 `gsv_create("models")`，检查非空。每个别名只登记一次。成功设置参考音频后可释放原始输入。也可直接把临时录音传给某次合成。用 `gsv_set_reference(e, NULL, 0)` 清除预设录音。
2. 重复调用 speak，使用后调用 `gsv_release(&result)`。输出和引擎的生命周期独立。失败时立即在当前线程复制 `gsv_error()`。状态 JSON 也需在本线程下次查询之前复制。
3. 同一引擎的加载和合成串行执行。其他线程可查询 `gsv_status(e)` 或调用 `gsv_cancel(e)`。等待所有调用返回后再 `gsv_destroy(e)`。需要主动回收时可先 `gsv_unload(e)`，它保留模型注册表并清空预设和缓存。参见[完整 ctypes 测试](../tests/residency.py)。
4. modelId、version、backend、profile、lowMemory 任一改变都会先释放旧模型。改变语速、步数、文本不会切换模型。引擎按最近一次匹配的解码音频、参考文本、语种等复用特征。参数校验失败时保留原模型。已进入加载或执行阶段的异常会清理活动模型及预设录音，需要重新提交。替换磁盘文件前请主动卸载。

## CUDA 与 TensorRT

按[运行库配置](BUILD.md#gpu)准备 Linux x64 GPU 版 ORT 及依赖。TensorRT 还需要配套的 libonnxruntime_providers_tensorrt.so 和 TensorRT 库。实测环境为 ORT 1.32.0、CUDA 13、cuDNN 9 和 TensorRT 10.16.1。缓存目录可选，要求使用绝对路径、当前用户可写且来源可信。按 GPU、驱动、ORT 和 TensorRT 版本隔离，环境变化后使用新目录。

```sh
export CUBLAS_WORKSPACE_CONFIG=:16:8
export GSV_TRT_CACHE="$PWD/trt-cache"
mkdir -p "$GSV_TRT_CACHE"
bin/gsv-cli --models models --version v5turbo --backend tensorrt --profile fp16 \
  --reference ref.wav --prompt "这里填录音原话。" \
  --text "你好。" --steps 16 --output trt.wav
```

- `standard` 使用公开下载的原图。v5turbo 的 `fp32` 和 `fp16` 需要共享转换器生成的 native 文件。加载时检查来源清单和融合图 SHA-256。22 层 DiT 合为四组，合并 QKV 投影。混合精度将主要线性层改为 FP16，保留 FP32 图接口。TensorRT 还可自行选择内部精度。
- TensorRT 用于融合 DiT，其他图按需由 CUDA 和 CPU 执行。语言前端留在 CPU 上，标准 v5turbo 在小显存设备上也用 CPU 执行声码器。KV 缓存、DiT 中间值和部分残差在 GPU 传递。标准图在扩散末步、GPT 在生成期间定期回收空闲显存块。
- `lowMemory=true` 时按阶段释放会话，预加载仅初始化 GPT。推理会变慢。更长的音频建议手动分行。桌面 CLI 和 HTTP 默认启用常驻。

## 自动选择后端

命令行、HTTP 和动态库共用 `backend=auto`。加载 v5turbo 时，只有同时满足以下条件才尝试 TensorRT。

- NVML 能识别 0 号卡为 GeForce RTX 3060 或后续世代的 60、70、80、90 档，包含笔记本和 Ti 等变体。未设置 `CUDA_VISIBLE_DEVICES`，或其值为 `0`。
- 可用显存至少为 4608 MiB 加上 `GSV_VRAM_RESERVE_MIB`，默认共 4992 MiB。该值是加载前的筛选门槛，实际峰值与文本长度、参考音频、运行库和其他程序有关。
- ORT 提供 CUDA 和 TensorRT 两个执行提供程序，且本地有对应融合图清单。自动模式下 `standard` 优先选融合 FP32，仅显式选择 `fp16` 才使用混合精度。模型文件仍需通过校验。

其余情况使用 CPU，包括 v2ProPlus。自动模式遇到 ORT 异常或显存保护触发时记录错误，释放会话并以 CPU 重试一次。手动指定后端时直接返回错误。若要强制执行原始图，可指定 `cpu` 或 `cuda` 和 `standard`。

通过 `/status` 或 `gsv_status` 查看 `requested` 里的请求设置和 `model` 里的实际后端、精度。相同模型设置沿用已选后端。显存释放或安装运行库后，可先卸载再重新加载以触发检测。

## 内存与恢复

Linux 用 /proc 和 cgroup v2 检查可用内存。Windows 使用系统可用物理内存和进程工作集。NVML 提供 GPU 0 的整卡占用，包含其他应用。v2 接口将驱动预留量单列为 gpuReservedMiB，旧接口回退时可能包含在已用值中。进程内存为 RSS。缺少监测接口时显示不可用。CUDA_VISIBLE_DEVICES 已设置且值不为 0 时不使用 NVML 0 号卡进行拦截。

| 环境变量 | 默认 MiB | 作用 |
| --- | ---: | --- |
| GSV_MAX_RSS_MIB | 0 | 进程 RSS 预算，0 表示停用 |
| GSV_RAM_RESERVE_MIB | 512 | 给系统保留的可用内存 |
| GSV_VRAM_RESERVE_MIB | 384 | 给 CUDA 设备保留的可用显存 |

检查点根据图文件大小、GPT 首轮注意力和扩散长度估算需求。这些限制无法完全防止操作系统终止、驱动故障、第三方分配失败或进程崩溃。对宿主存活要求严格时建议在独立进程运行本机 HTTP 服务。动态库不替宿主安装全局信号处理器。

## 变长推理与显存

- CUDA 和 TensorRT 使用两块交替写入的 GPT KV 缓冲区，按 128 列扩容。缓冲区随本段生成结束释放，推理会话保持常驻。TensorRT 的动态配置覆盖 1 至 1000 帧。磁盘引擎按配置版本和图哈希隔离，更新后首次编译可能耗时较长。
- WebGPU 和 Vulkan 通过同一插件绑定设备内存，保留 GPT KV、条件张量、DiT 隐藏状态和缓存残差。每步仍需在 CPU 读取采样分数、漂移决策和最终速度场。
- 已移除预览版 CUDA Graph。RTX 5070 Laptop 8 GB、融合 FP32、16 步、三块音频的对照中，双尺寸回放消除了重复建会话的开销，但关闭 DiT 时三次热请求中位数为 3.243 秒，普通 TensorRT 为 3.206 秒。回放还增加了约 1.5 GiB 整卡显存占用。另一次将捕获范围扩大到 GPT 单步解码的测试中，短、中、长三种输入也都没有提速。

## 历史版本的 Linux 单机复测

以下为旧版短文本数据。当前版本已移除 CUDA Graph。

RTX 5070 Laptop 8 GB，固定英文参考与种子 5213，合成“你好，今天天气很好。”，输出 2.54 秒。使用相同参考重复生成，关闭语义复用、CFG 和 DiT 缓存。v5turbo 16 步，按同一宿主 8 次合成中的后 7 次取中位数。TensorRT 已有磁盘引擎缓存。显存为最后一次请求后的整卡读数，包含桌面占用，不能用作峰值或最低配置。

| 后端 | 显式加载 | 加载后首条 | 热请求中位数 | 实时倍速 | 整卡 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA 标准图 | 1.50 s | 3.61 s | 968.3 ms | 2.62× | 4443 |
| CUDA 混合 FP16 | 2.55 s | 3.49 s | 523.3 ms | 4.85× | 4921 |
| TensorRT 混合 FP16 | 3.47 s | 3.02 s | 298.6 ms | 8.51× | 4317 |
| TensorRT 混合 FP16 + CUDA Graph | 3.45 s | 3.01 s | 295.8 ms | 8.59× | 4331 |

复测版本为 [10cdc5a](https://github.com/nekokiana/GPT-SoVITS-CPP/commit/10cdc5a)，各组的设备分配也有差异。回放本身在这组数据中收益很小，变长时重建会话可能更慢。不能将整体差异归因于单一优化。该测试不评价音质。

```sh
python3 tests/residency.py lib/libgsv.so models ref.wav \
  "Hello everyone. It is a beautiful day to go for a walk in the park." \
  --backend tensorrt --profile fp16 --check-dit --steps 16 --runs 8
```

去掉 `--check-dit` 可跳过缓存边界测试。换用 `--backend cuda` 测 CUDA，省略 `--profile fp16` 使用原图。指定 `--version v2ProPlus --backend cuda` 测 v2PP。使用英文测试录音时应将命令中的英文替换成录音实际原文。端到端 HTTP 测试见 [live.py](../tests/live.py)，它专用本机测试实例，使用固定英文原文和 voice 别名，会执行取消、切换和卸载。

在 [82714e0](https://github.com/nekokiana/GPT-SoVITS-CPP/commit/82714e0) 上另做了 100 次连续合成，固定上述 16 步、TensorRT、混合 FP16 和 CUDA Graph。首条后 99 次均命中参考特征缓存。会话数和累计创建次数均保持 19，热请求中位数 288.8 ms，P95 为 296.8 ms。热请求完成后采样的 RSS 为 4624–4625 MiB，GPU 0 整卡占用 4331 MiB。此项仅覆盖固定长度，其他文本或并发进程可能增加用量。
