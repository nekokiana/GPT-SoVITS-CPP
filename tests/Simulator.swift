import Foundation

@main struct SimulatorTest {
    static func main() async throws {
        let args = CommandLine.arguments
        let engine = try GSV(models: URL(fileURLWithPath: args[1], isDirectory: true))
        try await engine.registerModel(id: "voice", models: URL(fileURLWithPath: args[1], isDirectory: true))
        let status = try await engine.status()
        precondition(status.contains("voice"))
        if args.count == 2 {
            do {
                _ = try await engine.synthesize(options: "{}", recordings: [Data([1])])
                fatalError("Invalid input accepted")
            } catch GSV.Failure.engine(let message) {
                precondition(message.contains("Empty text"), message)
                print("Swift → C ABI validation passed")
            }
            return
        }
        let ref = try Data(contentsOf: URL(fileURLWithPath: args[2]))
        for (version, rate) in [("v2ProPlus", 32000), ("v5turbo", 48000)] {
            let json = """
            {"version":"\(version)","text":"你好，今天天气很好。","seed":5213,
             "prompt":"Hello everyone. It is a beautiful day to go for a walk in the park.",
             "promptLang":"en","steps":4}
            """
            try await engine.setReference([ref])
            try await engine.load(options: """
            {"modelId":"voice","version":"\(version)","lowMemory":\(version == "v5turbo")}
            """)
            let wav = try await engine.synthesize(options: json)
            try await engine.unload()
            let empty = try await engine.status()
            precondition(empty.contains(#""sessions":0"#))
            precondition(wav.count > 32000 && wav.prefix(4) == Data("RIFF".utf8))
            let hz = wav.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 24, as: UInt32.self) }
            precondition(hz == UInt32(rate) && wav.dropFirst(44).contains { $0 != 0 })
            print("\(version) \(hz) Hz, \(wav.count) bytes")
        }
    }
}
