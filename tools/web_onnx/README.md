# Python 权重导出

使用原版 GPT-SoVITS 的 Python 环境。转换只在准备模型时执行，推理无需 Python。请使用可信的源码、词典和权重。先准备[原版源码](https://github.com/RVC-Boss/GPT-SoVITS/tree/6d51ffceafbf240145619af4c92408a6e54b7924)及其运行依赖，在本仓库根目录执行下列命令。

```sh
export GSV_UPSTREAM=/path/to/GPT-SoVITS
python -m pip install -r tools/web_onnx/requirements.txt
```

Windows PowerShell 可用 `$env:GSV_UPSTREAM = "C:/src/GPT-SoVITS"`。依赖清单是上游环境的增量。验证使用 Python 3.12、PyTorch 2.16、NumPy 1.26.4、Transformers 4.51.3、ONNX 1.19.1、ONNX Runtime 1.32。Python 需 3.11+、支持 weights_only 和 safe_globals 的近期 PyTorch，使用 CPU 导出。若上游还没有 ONNX Runtime，请安装 onnxruntime 或保留已有的 onnxruntime-gpu。

## 准备模型

在上游 GPT_SoVITS/pretrained_models 下放置以下文件，或以 `--models` 指向同样结构的目录。只导出一版时可省略另一版专用文件。

```text
s1v3.ckpt
chinese-hubert-base/{config.json,pytorch_model.bin}
chinese-roberta-wwm-ext-large/{config.json,pytorch_model.bin,tokenizer.json}
sv/pretrained_eres2netv2w24s4ep4.ckpt
v2Pro/s2Gv2ProPlus.pth
gsv-v5-pretrained/{s2Gv5turbo.pth,vocoder.pth}
```

首次完整生成 gpt 目录还需要上游 GPT_SoVITS/text 词典、解压的 text/G2PWModel、Open JTalk UTF-8 词典、OpenCC 词典。英语词性数据使用上游 runtime/nltk_data 或 NLTK 数据路径中的 averaged_perceptron_tagger_eng。详见 [frontend.py](frontend.py) 和[第三方许可](NOTICE.md)。

## 完整导出

```sh
python -m tools.web_onnx.export --out models --checks build/checks
python -m tools.web_onnx.check --models models --checks build/checks
python -m tools.web_onnx.parity --onnx models --long
```

上面的 parity 用原版预训练权重做组合对照。check 用导出时保存的输入和预期输出逐图比较。验证数据供本地测试，无需随模型分发。

## 指定 CKPT、PT 或 PTH

```sh
python -m tools.web_onnx.export --out custom --target gpt v2ProPlus --gpt voice.ckpt --sovits voice.pt
python -m tools.web_onnx.export --out custom --target v5turbo --sovits turbo.pth
```

两版共用一个 GPT。需要不同 GPT 时请分目录导出。已有完整模型副本时，可用 `--only` 仅替换相关网络，避免重建共用词典和 BERT。

```sh
python -m tools.web_onnx.export --out custom --target gpt --only gpt --gpt voice.ckpt
python -m tools.web_onnx.export --out custom --target v2ProPlus --only acoustic --sovits voice.pt
python -m tools.web_onnx.export --out custom --target v5turbo --only acoustic dit --sovits turbo.pth
```

- 输入要求是架构匹配的原版推理权重。接受带 config 和 weight 的字典，或从原版权重补读配置的纯 state_dict。任意 TorchScript、完整 Python 对象、其他版本的权重不适用。请按实际版本指定 target，同构模型可能无法仅凭键名辨别。
- 支持原版 06 和 08 文件头。v5turbo 的 LoRA 合并需要原版基模和 peft，合并路径尚未用真实 LoRA 验证。导出器保持 weights_only=True。
- 每个目录都有 `manifest.json`（图名、文件名、字节数、SHA-256、模型参数）和 `SHA256SUMS`。后者也覆盖清单本身。可在子目录执行 `sha256sum -c SHA256SUMS`。不要在正在提供推理服务的目录中直接刷新权重。
