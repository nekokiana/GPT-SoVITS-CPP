# 模型及语言资源的来源与许可

本项目的导出工具、网页代码和来自 GPT-SoVITS 的部分沿用根目录的 [MIT 许可证](../../LICENSE)。第三方模型、数据和词典保留各自的许可及声明。重新分发模型时请一并保留本文件、`LICENSE` 和导出目录里的 `gpt/NOTICE.txt`。

| 来源 | 浏览器版中的用途与改动 | 许可 |
| --- | --- | --- |
| [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 与 [lj1995/GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS) | 原版 GPT、v2ProPlus、v5turbo 和声码器按推理阶段导出为 ONNX，移至浏览器执行采样与扩散循环 | MIT，Copyright (c) 2024 RVC-Boss |
| [TencentGameMate/chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base) | 音频特征编码，转换为 ONNX | MIT，TencentGameMate |
| [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) | 中文文本特征，分为四个 ONNX 图，另附词表 | Apache-2.0 |
| [3D-Speaker ERes2NetV2](https://modelscope.cn/models/iic/speech_eres2netv2w24s4ep4_sv_zh-cn_16k-common) | v2ProPlus 说话人特征与滤波器，转换为 ONNX 和浮点数组 | Apache-2.0 |
| [GitYCC/g2pW](https://github.com/GitYCC/g2pW) | 中文多音字消歧，保留原 ONNX 图，转换关联读音表 | Apache-2.0 |
| [jieba-fast](https://github.com/deepcs233/jieba_fast) | 提取词频，压缩为 JSON 数据 | MIT，Copyright (c) 2013 Sun Junyi |
| [NLTK averaged_perceptron_tagger_eng](https://github.com/nltk/nltk_data/blob/gh-pages/packages/taggers/averaged_perceptron_tagger_eng.xml) | 英语词性权重和词表合并为压缩 JSON | [MIT](https://github.com/sloria/textblob-aptagger/blob/master/LICENSE)，Copyright 2013 Matthew Honnibal |
| [g2p-en](https://github.com/Kyubyong/g2p)、[WordSegment](https://github.com/grantjenks/python-wordsegment)、[OpenCC](https://github.com/BYVoid/OpenCC) | 英语发音模型转为 ONNX，词频和读音映射转为压缩数据 | Apache-2.0 |
| CMUdict、ToJyutping、Open JTalk、MeCab 词典 | 查音表重组为 JSON 或压缩原有二进制数据 | 各自的版权及许可见 `gpt/NOTICE.txt` |

上表中 MIT 项目的许可条款见 `LICENSE`。Apache License 2.0 全文、语言资源的版权声明和再分发条款随 `gpt/NOTICE.txt` 一同提供。以上链接用于标明原作者与来源。该浏览器移植版由社区维护。
