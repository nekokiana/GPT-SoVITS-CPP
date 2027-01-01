# 移动端嵌入

本项目提供原生库和调用示例。移动端需要调用方应用负责下载、校验和管理模型。可先在电脑使用 gsv-download，复制 gpt 和所选声学目录到应用可读写的本地目录。必须保留清单与文件名，不能直接传 Android assets 的虚拟路径。建议从 v2ProPlus、短句、单条参考、关闭 useG2pw 开始，避免在 UI 线程运行。完整两版磁盘占用约 2.7 GB，运行期间还会有模型展开、算子和音频缓冲的内存开销。尚未测量真机峰值。

## Android

准备 NDK、CMake 和含完整算子的同架构 ONNX Runtime Android 库。可从 AAR 的 jni/arm64-v8a 目录获取 libonnxruntime.so。使用匹配的 NDK、ABI 和 Android API 级别。

```sh
cmake -S . -B build-android \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DGSV_TOOLS=OFF -DGSV_JNI=ON -DCMAKE_BUILD_TYPE=Release \
  -DORT_LIBRARY=/absolute/path/arm64-v8a/libonnxruntime.so
cmake --build build-android --target gsv
```

将 libgsv.so 和 libonnxruntime.so 放入应用的 src/main/jniLibs/arm64-v8a，使用共享 C++ 运行时时还需匹配的 libc++_shared.so。把 [Gsv.java](../mobile/android/Gsv.java) 放入应用的同包名源码路径。R8 需保留 `-keep class io.github.nekokiana.gsv.Gsv { *; }`。JNI 接口接受 UTF-8 和 WAV 字节，类名与 native 方法名需保持一致。

```java
try (Gsv gsv = new Gsv(modelsDir.getAbsolutePath())) {
    byte[] wav = gsv.synthesize("{\"text\":\"你好。\",\"useG2pw\":false}", referenceWav);
}
```

桌面 JDK 可用 `-DGSV_JNI=ON -DGSV_TOOLS=OFF` 构建并运行 [JniSmoke.java](../tests/JniSmoke.java)。已在 Linux JDK 25 及 Android 14 x86_64 模拟器验证这一接口。使用 NDK 构建了 arm64-v8a 和 x86_64 两种架构。模拟器使用 dalvikvm 加载 DEX、JNI 和本地模型，测试包含非法输入和两版非静音 WAV 输出。ARM64 真机、APK 打包和应用生命周期尚未测试。

## iOS

在 macOS 使用 Xcode 和与 iOS 架构一致的 ONNX Runtime 库。可从官方 Microsoft.ML.OnnxRuntime 1.22.0 NuGet 包中解压 `runtimes/ios/native/onnxruntime.xcframework.zip`，选择与目标一致的架构切片。示例使用真机 arm64，模拟器需单独构建匹配切片。

```sh
cmake -G Xcode -S . -B build-ios \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DGSV_TOOLS=OFF -DGSV_STATIC=ON \
  -DORT_LIBRARY=/absolute/path/onnxruntime.framework/onnxruntime
cmake --build build-ios --config Release --target gsv
```

将 libgsv.a、对应的 ORT XCFramework、libc++ 和 libz 添加到应用。桥接头文件包含 [gsv.h](../include/gsv.h)，添加 [GSV.swift](../mobile/apple/GSV.swift)。示例将结果复制到 Swift Data 后释放原生缓冲。Swift 桥接已通过 Xcode 16.4 编译，在 iPhone 16 Pro 模拟器运行 [Simulator.swift](../tests/Simulator.swift) 验证了错误传递及 32 kHz、48 kHz 非静音输出。尚未进行真机测试。

```swift
let tts = try GSV(models: modelsURL)
let audio = try await tts.synthesize(options: #"{"text":"你好。","useG2pw":false}"#, recordings: [referenceWAV])
```

## dev 常驻接口

在后台线程创建一个对象并长期持有。以下示例复用参考音频，省去每次传递 WAV 的开销。参考音频用 3–10 秒的完整 WAV。每个模型别名登记一次，目录包含本地 GPT 和对应声学模型。语速、步数和采样参数均使用[同一组 JSON 字段](../README.md#推理参数)。

```java
try (Gsv tts = new Gsv(modelsDir.getAbsolutePath())) {
    tts.registerModel("voice", voiceDir.getAbsolutePath());
    tts.setReference(referenceWav);
    tts.load("{\"modelId\":\"voice\",\"version\":\"v5turbo\",\"prompt\":\"这里填录音原话。\"}");
    byte[] wav = tts.synthesize("{\"text\":\"你好。\",\"steps\":16}");
    String state = tts.status();
    tts.unload();
}
```

```swift
let engine = try GSV(models: modelsURL)
try await engine.registerModel(id: "voice", models: voiceURL)
try await engine.setReference([referenceWAV])
try await engine.load(options: #"{"modelId":"voice","version":"v5turbo","prompt":"这里填录音原话。"}"#)
let wav = try await engine.synthesize(options: #"{"text":"你好。","steps":16}"#)
let state = try await engine.status()
try await engine.unload()
```

Java 对象用同步方法保护生命周期，Swift 使用 actor。收到系统内存压力通知后，可在当前调用结束时主动卸载。卸载和执行错误会清除预设录音。内存紧张时可在加载参数加入 `"lowMemory":true` 逐阶段回收会话。移动端不依赖 CUDA 或 TensorRT。请配套使用同一提交的桥接代码和原生库。
