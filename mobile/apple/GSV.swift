import Foundation

// Add #include "gsv.h" to the app's bridging header. Call this actor off the UI thread.
actor GSV {
    enum Failure: Error { case engine(String), emptyResult }
    private let handle: OpaquePointer

    init(models: URL) throws {
        guard let ptr = models.path.withCString({ gsv_create($0) }) else {
            throw Failure.engine(String(cString: gsv_error()))
        }
        handle = ptr
    }

    deinit { gsv_destroy(handle) }

    private func check(_ rc: Int32) throws {
        if rc != 0 { throw Failure.engine(String(cString: gsv_error())) }
    }

    func registerModel(id: String, models: URL) throws {
        try check(id.withCString { name in
            models.path.withCString { gsv_register_model(handle, name, $0) }
        })
    }

    func load(options: String) throws {
        try check(options.withCString { gsv_load(handle, $0) })
    }

    func unload() throws { try check(gsv_unload(handle)) }

    func status() throws -> String {
        guard let s = gsv_status(handle) else { throw Failure.engine(String(cString: gsv_error())) }
        return String(cString: s)
    }

    func setReference(_ recordings: [Data]) throws {
        let storage = recordings.map { $0 as NSData }
        try withExtendedLifetime(storage) {
            let clips = storage.map { gsv_bytes(data: $0.bytes, size: $0.length) }
            try check(clips.withUnsafeBufferPointer {
                gsv_set_reference(handle, $0.isEmpty ? nil : $0.baseAddress, $0.count)
            })
        }
    }

    func synthesize(options: String, recordings: [Data] = []) throws -> Data {
        let storage = recordings.map { $0 as NSData }
        return try withExtendedLifetime(storage) {
            let clips = storage.map { gsv_bytes(data: $0.bytes, size: $0.length) }
            var output = gsv_result()
            let status = clips.withUnsafeBufferPointer { buffer in
                options.withCString { gsv_synthesize(handle, $0, buffer.isEmpty ? nil : buffer.baseAddress, buffer.count, &output) }
            }
            guard status == 0 else { throw Failure.engine(String(cString: gsv_error())) }
            defer { gsv_release(&output) }
            guard let bytes = output.wav.data else { throw Failure.emptyResult }
            return Data(bytes: bytes, count: output.wav.size)
        }
    }
}
